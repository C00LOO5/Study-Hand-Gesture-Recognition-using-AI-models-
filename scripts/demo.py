"""Real-time webcam gesture recognition demo using models/ and configs/dl_scaler.json."""

from __future__ import annotations

import argparse

from gesture_recognition.inference import run_webcam_demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional subset of model keys (lstm_2, vit, cnn_lstm_2, cnn_transformer_2).",
    )
    parser.add_argument(
        "--raw-landmarks",
        action="store_true",
        help="Disable StandardScaler landmark normalization (use raw coordinates).",
    )
    args = parser.parse_args()
    run_webcam_demo(
        camera_index=args.camera,
        model_keys=args.models,
        use_historical_scaler=not args.raw_landmarks,
    )


if __name__ == "__main__":
    main()
