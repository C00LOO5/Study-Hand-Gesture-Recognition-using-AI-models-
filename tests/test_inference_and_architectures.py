"""Tests for landmark extraction, Keras architecture equivalence, and inference."""

from types import SimpleNamespace

import numpy as np
import pytest
import tensorflow as tf

from gesture_recognition.architectures import ARCHITECTURE_BUILDERS, build_model
from gesture_recognition.config import load_gestures_config, load_models_config, resolve_model_path
from gesture_recognition.inference import GesturePredictor, extract_xy_landmarks


def test_extract_xy_landmarks_shape_and_guard() -> None:
    valid_hand = SimpleNamespace(
        landmark=[SimpleNamespace(x=0.1 * i, y=0.05 * i) for i in range(21)]
    )
    arr = extract_xy_landmarks(valid_hand)
    assert arr is not None
    assert arr.shape == (1, 21, 2)
    assert arr.dtype == np.float32

    invalid_hand = SimpleNamespace(landmark=[SimpleNamespace(x=0.1, y=0.2) for _ in range(10)])
    assert extract_xy_landmarks(invalid_hand) is None


def test_architecture_registry_and_parameter_equivalence() -> None:
    expected_models = {"cnn_2", "cnn_lstm_2", "cnn_transformer_2", "lstm_2", "3d_cnn", "vit"}
    assert set(ARCHITECTURE_BUILDERS.keys()) == expected_models

    for name in expected_models:
        model = build_model(name, num_classes=34)
        expected_input = (1, 21, 2, 1, 1) if name == "3d_cnn" else (1, 21, 2)
        out = model(np.zeros(expected_input, dtype=np.float32))
        assert tuple(out.shape) == (1, 34)

    prod_cfg = load_models_config()["production_models"]
    for key, spec in prod_cfg.items():
        loaded = tf.keras.models.load_model(
            str(resolve_model_path(spec["filename"], include_legacy=False))
        )
        rebuilt = build_model(key, num_classes=34)
        assert loaded.input_shape == rebuilt.input_shape
        assert loaded.output_shape == rebuilt.output_shape
        assert loaded.count_params() == rebuilt.count_params()


def test_predictor_probabilities_labels_and_no_double_scaling() -> None:
    valid_labels = set(load_gestures_config()["classes"])
    predictor = GesturePredictor(use_historical_scaler=True)
    x_raw = np.full((1, 21, 2), 0.5, dtype=np.float32)

    probs_map = predictor.predict_proba(x_raw, already_normalized=False)
    assert len(probs_map) == 4
    for probs in probs_map.values():
        assert probs.shape == (1, 34)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    preds = predictor.predict_all(x_raw, already_normalized=False)
    assert len(preds) == 4
    assert all(label in valid_labels for label in preds.values())

    # Passing already-normalized coordinates with already_normalized=True must match.
    x_norm = predictor.prepare_inputs(x_raw, already_normalized=False)
    probs_from_norm = predictor.predict_proba(x_norm, already_normalized=True)
    for name in probs_map:
        assert np.allclose(probs_map[name], probs_from_norm[name], atol=1e-6)

    with pytest.raises(ValueError, match="Expected landmarks shape"):
        predictor.prepare_inputs(np.zeros((1, 42), dtype=np.float32))


def test_run_webcam_demo_handles_missing_one_two_hands_and_clean_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify webcam demo loop with mocked OpenCV/MediaPipe (no physical camera required)."""
    import sys
    from gesture_recognition.inference import run_webcam_demo

    valid_hand = SimpleNamespace(
        landmark=[SimpleNamespace(x=0.4 + 0.01 * i, y=0.5 + 0.01 * i) for i in range(21)]
    )
    bad_hand = SimpleNamespace(landmark=[SimpleNamespace(x=0.1, y=0.2) for _ in range(5)])

    # Simulate 3 frames: missing hand, 1 valid hand + 1 malformed hand, 2 valid hands, then 'q'
    frame_results = [
        SimpleNamespace(multi_hand_landmarks=None),
        SimpleNamespace(multi_hand_landmarks=[bad_hand, valid_hand]),
        SimpleNamespace(multi_hand_landmarks=[valid_hand, valid_hand]),
    ]
    state = {"idx": 0, "released": False, "closed": False, "destroyed": False, "texts": []}

    class FakeCap:
        def isOpened(self) -> bool:
            return state["idx"] < len(frame_results)

        def read(self):
            state["idx"] += 1
            return True, np.zeros((120, 160, 3), dtype=np.uint8)

        def release(self) -> None:
            state["released"] = True

    class FakeHands:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def process(self, rgb):
            return frame_results[state["idx"] - 1]

        def close(self) -> None:
            state["closed"] = True

    fake_cv2 = SimpleNamespace(
        COLOR_BGR2RGB=1,
        FONT_HERSHEY_SIMPLEX=0,
        VideoCapture=lambda idx: FakeCap(),
        cvtColor=lambda img, code: img,
        putText=lambda img, text, *args: state["texts"].append(text),
        imshow=lambda win, img: None,
        waitKey=lambda ms: ord("q") if state["idx"] >= len(frame_results) else 0,
        destroyAllWindows=lambda: state.__setitem__("destroyed", True),
    )
    fake_mp = SimpleNamespace(
        solutions=SimpleNamespace(
            hands=SimpleNamespace(Hands=FakeHands, HAND_CONNECTIONS=[]),
            drawing_utils=SimpleNamespace(draw_landmarks=lambda *args: None),
        )
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)

    run_webcam_demo(camera_index=0, model_keys=["cnn_transformer_2"], use_historical_scaler=True)

    assert state["released"] is True
    assert state["closed"] is True
    assert state["destroyed"] is True
    # Frame 1: 0 hands; Frame 2: 1 valid (bad skipped); Frame 3: 2 valid -> 3 predictions drawn
    assert len(state["texts"]) == 3
    valid_labels = set(load_gestures_config()["classes"])
    for txt in state["texts"]:
        assert txt.startswith("Hybrid CNN-Transformer: ")
        assert txt.split(": ", 1)[1] in valid_labels


def test_run_webcam_demo_raises_clear_error_when_camera_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify webcam demo raises RuntimeError and cleans up if camera cannot be opened."""
    import sys
    from gesture_recognition.inference import run_webcam_demo

    state = {"released": False, "closed": False, "destroyed": False}

    class ClosedCap:
        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            state["released"] = True

    class FakeHands:
        def __init__(self, **kwargs):
            pass

        def close(self) -> None:
            state["closed"] = True

    fake_cv2 = SimpleNamespace(
        VideoCapture=lambda idx: ClosedCap(),
        destroyAllWindows=lambda: state.__setitem__("destroyed", True),
    )
    fake_mp = SimpleNamespace(
        solutions=SimpleNamespace(
            hands=SimpleNamespace(Hands=FakeHands, HAND_CONNECTIONS=[]),
            drawing_utils=SimpleNamespace(draw_landmarks=lambda *args: None),
        )
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)

    with pytest.raises(RuntimeError, match="Unable to open webcam at camera index 0"):
        run_webcam_demo(camera_index=0, model_keys=["cnn_transformer_2"])

    assert state["released"] is True
    assert state["closed"] is True
    assert state["destroyed"] is True
