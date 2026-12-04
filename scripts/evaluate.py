"""CLI to evaluate saved DL models (and optional legacy ML weights)."""

from __future__ import annotations

import argparse

from gesture_recognition.evaluation import evaluate_dl_models, evaluate_legacy_ml_models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Evaluate on synthetic data/sample/ instead of full DATA_DIR test sets.",
    )
    parser.add_argument(
        "--normalize-mode",
        choices=("historical", "fit_eval", "raw"),
        default="historical",
        help="Coordinate scaling mode: training stats (configs/dl_scaler.json), test-fit, or raw.",
    )
    parser.add_argument(
        "--split-ratio",
        type=float,
        default=1.0,
        help="Evaluation subset ratio (1.0 for full test set; 0.2 reproduces notebook Cells 10-15).",
    )
    parser.add_argument(
        "--include-legacy-ml",
        action="store_true",
        help="Also evaluate SVM, KNN, and XGBoost from DATA_DIR.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Display confusion matrices for top misclassified classes.",
    )
    parser.add_argument(
        "--save-summary",
        action="store_true",
        help="Write evaluation metrics to results/runs/.",
    )
    args = parser.parse_args()

    print("Evaluating saved DL models...")
    evaluate_dl_models(
        use_sample=args.sample,
        normalize_mode=args.normalize_mode,
        split_ratio=args.split_ratio,
        plot=args.plot,
        save_summary=args.save_summary,
    )

    if args.include_legacy_ml:
        print("\nEvaluating legacy ML models from DATA_DIR...")
        evaluate_legacy_ml_models(use_sample=args.sample)


if __name__ == "__main__":
    main()
