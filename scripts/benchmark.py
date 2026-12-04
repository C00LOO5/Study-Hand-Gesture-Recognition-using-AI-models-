"""CLI to benchmark inference latency, FPS, and model footprint into results/runs/."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from gesture_recognition.config import get_runs_results_dir, load_models_config, resolve_model_path
from gesture_recognition.evaluation import evaluate_dl_models, evaluate_legacy_ml_models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Benchmark against synthetic data/sample/ instead of full DATA_DIR test sets.",
    )
    parser.add_argument(
        "--normalize-mode",
        choices=("historical", "fit_eval", "raw"),
        default="historical",
        help="Coordinate scaling mode: training stats (configs/dl_scaler.json), test-fit, or raw.",
    )
    parser.add_argument(
        "--include-legacy-ml",
        action="store_true",
        help="Include legacy ML models from DATA_DIR in the benchmark.",
    )
    args = parser.parse_args()

    models_cfg = load_models_config()
    rows = evaluate_dl_models(
        use_sample=args.sample,
        normalize_mode=args.normalize_mode,
        plot=False,
        print_report=False,
    )
    for row in rows:
        filename = models_cfg["production_models"][row["key"]]["filename"]
        size_mb = resolve_model_path(filename, include_legacy=False).stat().st_size / (1024 * 1024)
        row["size_mb"] = round(size_mb, 3)
        row["fps"] = round(1000.0 / max(row["ms_per_sample"], 1e-6), 2)

    if args.include_legacy_ml:
        ml_rows = evaluate_legacy_ml_models(use_sample=args.sample)
        for row in ml_rows:
            filename = models_cfg["legacy_ml_models"][row["key"]]["filename"]
            size_mb = resolve_model_path(filename, include_legacy=True).stat().st_size / (1024 * 1024)
            row["size_mb"] = round(size_mb, 3)
            row["fps"] = round(1000.0 / max(row["ms_per_sample"], 1e-6), 2)
        rows.extend(ml_rows)

    out_dir = get_runs_results_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "sample" if args.sample else "full"
    with (out_dir / f"benchmark_{suffix}_{args.normalize_mode}.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    out_csv = out_dir / f"benchmark_{suffix}_{args.normalize_mode}.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Benchmark saved to '{out_csv}'.")


if __name__ == "__main__":
    main()
