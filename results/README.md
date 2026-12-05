# Results Directory

This directory separates **original capstone evaluation records** (`results/historical/`) from **newly generated evaluation and benchmark runs** (`results/runs/`).

## Directory Layout

- **`results/historical/`** *(Read-only capstone records)*
  - `results.txt` — Original evaluation summary from `notebooks/original_training_eval.ipynb` Cells 10–15 (20% stratified split of `test.json`, `30,205` samples across 34 classes).
  - `report.txt` — Classification reports on `test.json` (`151,022` samples) for earlier baseline models (`cnn_model.keras`, `lstm_model.keras`, `custom_model.keras`, `enhanced_model.keras`).
  - `metrics_summary.json`, `metrics_summary.csv` — Structured summary tables matching `results.txt`.
  - `plots/` — Training curves, confusion matrices, and earlier baseline comparison charts.

- **`results/runs/`** *(Outputs from CLI runs)*
  - Output target for `scripts/evaluate.py --save-summary` and `scripts/benchmark.py` (e.g., `eval_*.json`, `benchmark_*.csv`).

## Evaluation & Scaler Technical Notes

- **Original Notebook Evaluation (`results.txt`):** Evaluates a 20% stratified split (`random_state=42`, `30,205` samples) of `test.json` (`151,022` total records) after fitting a per-coordinate `(2,)` `StandardScaler` on `test.json`.
- **Saved Model Coordinate Standardization (`configs/dl_scaler.json`):** During training in `notebooks/original_training_eval.ipynb` (Cells 1, 3, 5, 7, 9, 13), `StandardScaler` was fitted in `float64` across `hagrid_dl_dataset.json` (`743,220` records × `21` landmarks = `15,607,620` `(x, y)` pairs) before the `80/20` train/validation split, without saving a `.pkl` scaler artifact. `configs/dl_scaler.json` preserves those exact `mean`, `scale`, and `var` statistics so `scripts/evaluate.py`, `scripts/benchmark.py`, and `scripts/demo.py` reproduce training-time preprocessing.
- **Tabular ML Scaler (`models/scaler.pkl`):** Expects `46` tabular features (`42` landmark coordinates + `4` bounding-box fields) and is reserved strictly for legacy ML model evaluation (`--include-legacy-ml`).
- **Train-Only Scaling for New Training Runs:** `scripts/train.py` fits a fresh `StandardScaler` exclusively on `X_train` and writes per-run scaler JSONs instead of reusing `configs/dl_scaler.json`.
- **Dataset Scope:** Extracted HaGRID JSON files (`hagrid_dl_dataset.json` and `test.json`) have `0` overlapping `image_id`s; upstream subject/user identifiers were not retained in the extracted landmark JSONs.
