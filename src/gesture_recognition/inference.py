"""Real-time and batch inference over the 4 saved Keras DL models."""

from __future__ import annotations

from typing import Any, Sequence

import joblib
import numpy as np

from gesture_recognition.config import load_models_config, resolve_model_path
from gesture_recognition.preprocessing import (
    build_historical_dl_scaler,
    normalize_dl_landmarks,
)


def extract_xy_landmarks(hand_landmarks: Any) -> np.ndarray | None:
    """Convert MediaPipe hand landmarks into (1, 21, 2) float32 array."""
    coords = [coord for lm in hand_landmarks.landmark for coord in (lm.x, lm.y)]
    if len(coords) != 42:
        return None
    return np.array(coords, dtype=np.float32).reshape(1, 21, 2)


class GesturePredictor:
    """Loads saved Keras models, label encoder, and coordinate StandardScaler."""

    def __init__(
        self,
        model_keys: Sequence[str] | None = None,
        use_historical_scaler: bool = True,
    ) -> None:
        import tensorflow as tf

        models_cfg = load_models_config()
        prod_cfg = models_cfg["production_models"]
        selected_keys = list(model_keys) if model_keys is not None else list(prod_cfg.keys())

        self.models: dict[str, tuple[str, Any, tuple[int, int, int]]] = {}
        for key in selected_keys:
            if key not in prod_cfg:
                raise ValueError(f"Unknown production model key '{key}'.")
            spec = prod_cfg[key]
            model_path = resolve_model_path(spec["filename"], include_legacy=False)
            model = tf.keras.models.load_model(str(model_path))
            color = tuple(spec.get("color_bgr", [0, 255, 0]))
            self.models[key] = (spec["display_name"], model, color)

        encoder_file = models_cfg["preprocessors"]["label_encoder"]
        self.label_encoder = joblib.load(
            resolve_model_path(encoder_file, include_legacy=False)
        )
        self.use_historical_scaler = use_historical_scaler
        self.dl_scaler = build_historical_dl_scaler() if use_historical_scaler else None

    def prepare_inputs(self, x_dl: np.ndarray, already_normalized: bool = False) -> np.ndarray:
        """Validate (N, 21, 2) shape and apply coordinate StandardScaler at most once."""
        arr = np.asarray(x_dl, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[1:] != (21, 2):
            raise ValueError(f"Expected landmarks shape (N, 21, 2), got {arr.shape}.")
        if already_normalized or self.dl_scaler is None:
            return arr
        scaled, _ = normalize_dl_landmarks(arr, scaler=self.dl_scaler, fit=False)
        return scaled

    def predict_proba(
        self, x_dl: np.ndarray, already_normalized: bool = False
    ) -> dict[str, np.ndarray]:
        """Run inference and return {display_name: probability_matrix}.

        Uses direct model invocation for small/single-frame batches (<= 512) to avoid
        Keras `.predict()` dataset-wrapper overhead during real-time webcam inference.
        """
        inputs = self.prepare_inputs(x_dl, already_normalized=already_normalized)
        results: dict[str, np.ndarray] = {}
        for display_name, model, _ in self.models.values():
            if len(inputs) <= 512:
                out = model(inputs, training=False)
                results[display_name] = np.asarray(out, dtype=np.float32)
            else:
                results[display_name] = np.asarray(
                    model.predict(inputs, verbose=0), dtype=np.float32
                )
        return results

    def predict_all(self, x_dl: np.ndarray, already_normalized: bool = False) -> dict[str, str]:
        """Run single-sample inference across loaded models and return {display_name: label}."""
        probs_map = self.predict_proba(x_dl, already_normalized=already_normalized)
        predictions: dict[str, str] = {}
        for display_name, probs in probs_map.items():
            pred_idx = int(np.argmax(probs, axis=1)[0])
            predictions[display_name] = str(self.label_encoder.inverse_transform([pred_idx])[0])
        return predictions


def run_webcam_demo(
    camera_index: int = 0,
    model_keys: Sequence[str] | None = None,
    use_historical_scaler: bool = True,
) -> None:
    """Run live OpenCV + MediaPipe webcam gesture recognition using models/."""
    import cv2
    import mediapipe as mp

    predictor = GesturePredictor(
        model_keys=model_keys, use_historical_scaler=use_historical_scaler
    )
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    cap = cv2.VideoCapture(camera_index)
    color_map = {name: color for name, _, color in predictor.models.values()}

    try:
        if not cap.isOpened():
            raise RuntimeError(
                f"Unable to open webcam at camera index {camera_index}. "
                "Verify that a camera is connected and accessible."
            )
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                    )
                    x_dl = extract_xy_landmarks(hand_landmarks)
                    if x_dl is None:
                        continue

                    preds = predictor.predict_all(x_dl)
                    for idx, (display_name, label) in enumerate(preds.items()):
                        cv2.putText(
                            frame,
                            f"{display_name}: {label}",
                            (10, 30 + idx * 35),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            color_map[display_name],
                            2,
                        )

            cv2.imshow("Hand Gesture Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        hands.close()
        cv2.destroyAllWindows()
