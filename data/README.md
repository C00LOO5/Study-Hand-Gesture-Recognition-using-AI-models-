# Data Directory Layout & Dataset Provenance

Full HaGRID-derived landmark datasets and legacy model weights are stored **externally** outside Git and resolved at runtime via the `DATA_DIR` environment variable in `.env`.

## Committed Synthetic Sample Fixtures (`data/sample/`)

All committed fixtures under `data/sample/` are **deterministic synthetic fixtures** (generated with NumPy `default_rng(42)`—**not** redistributed HaGRID samples) for offline unit tests, schema validation, and smoke runs:

- `data/sample/sample_dl.json` — 170 synthetic DL records (5 per class across all 34 classes; `synthetic: true`, `(21, 2)` landmark coordinates + `label` + `bbox`).
- `data/sample/sample_ml.csv` — 170 synthetic ML rows (42 landmark coordinates + 4 bbox fields + `label`).
- `data/sample/sample_invalid_dl.json` — Synthetic negative/invalid cases (empty landmarks, wrong landmark length `10 != 21`, unknown label) for validation tests.

> **Important:** Synthetic fixtures are strictly for structural and pipeline smoke testing—they must **never** be used to claim real-world classification accuracy.

## External Dataset Provenance & Acquisition (`DATA_DIR`)

Real training and evaluation rely on landmark annotations derived from **HaGRID (HAnd Gesture Recognition Image Dataset)** by Kapitanov et al. (Sber / AI-Forever; 34-class release, CC BY 4.0):

- Upstream HaGRID repository: https://github.com/hukenovs/hagrid
- To rebuild landmark files from raw HaGRID annotation JSONs:
  ```bash
  python scripts/prepare_data.py extract-hagrid --input-dir <raw_hagrid_json_dir>
  ```
- Configure `.env` (copied from `.env.example`) so `DATA_DIR` points to your local external archive (`E:\PJT II`):

```text
DATA_DIR/ (e.g. E:\PJT II)
├── Project Files/
│   ├── hagrid_dl_dataset.json   (743,220 records, ~1.77 GB)
│   ├── hagrid_ml_dataset.csv    (~609 MB)
│   ├── test.json                (151,022 records, ~361 MB)
│   ├── test.csv                 (~124 MB)
│   └── gesture_data.csv
├── data/
│   ├── *_landmarks.csv          (custom MediaPipe gesture CSVs)
│   └── preprocessed_data_old.csv
└── models/
    ├── knn_model.pkl            (~213 MB)
    ├── svm_model.pkl            (~160 MB)
    ├── xgb_model.pkl            (~14 MB)
    ├── cnn_model.keras
    ├── lstm_model.keras
    ├── custom_model.keras
    └── enhanced_model.keras
```
