"""CLI to train one of the registered DL gesture recognition architectures."""

from __future__ import annotations

import argparse
from pathlib import Path

from gesture_recognition.architectures import ARCHITECTURE_BUILDERS
from gesture_recognition.training import train_dl_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=sorted(ARCHITECTURE_BUILDERS.keys()),
        default="cnn_transformer_2",
        help="Model architecture to train.",
    )
    parser.add_argument("--dataset", type=Path, default=None, help="Optional explicit DL JSON path.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Train a smoke run on data/sample/sample_dl.json instead of DATA_DIR.",
    )
    args = parser.parse_args()

    model_path, history_path = train_dl_model(
        model_name=args.model,
        dataset_path=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        use_sample=args.sample,
    )
    print(f"Saved model to '{model_path}' and history to '{history_path}'.")


if __name__ == "__main__":
    main()
