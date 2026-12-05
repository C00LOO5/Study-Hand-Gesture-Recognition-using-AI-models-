# Data Directory Layout & Dataset Provenance

Full HaGRID-derived landmark datasets and legacy model weights are stored **externally** outside Git and resolved at runtime via the `DATA_DIR` environment variable in `.env`.

## Committed Synthetic Sample Fixtures (`data/sample/`)

All committed fixtures under `data/sample/` are **deterministic synthetic fixtures** (generated with NumPy `default_rng(42)`—**not** redistributed HaGRID samples) for offline unit tests, schema validation, and smoke runs:

- `data/sample/sample_dl.json` — 170 synthetic DL records (5 per class across all 34 classes; `synthetic: true`, `(21, 2)` landmark coordinates + `label` + `bbox`).
- `data/sample/sample_ml.csv` — 170 synthetic ML rows (42 landmark coordinates + 4 bbox fields + `label`).
- `data/sample/sample_invalid_dl.json` — Synthetic negative/invalid cases (empty landmarks, wrong landmark length `10 != 21`, unknown label) for validation tests.

> **Important:** Synthetic fixtures are strictly for structural and pipeline smoke testing—they must **never** be used to claim real-world classification accuracy.

## External Dataset Provenance & Licensing (`DATA_DIR`)

Real training and evaluation rely on landmark annotations derived from **HaGRID / HaGRIDv2 (HAnd Gesture Recognition Image Dataset)** by Kapitanov et al. (WACV 2024) and Nuzhdin et al. (2024, [arXiv:2412.01508](https://arxiv.org/abs/2412.01508)):

- Upstream HaGRID repository: https://github.com/hukenovs/hagrid
- **Dataset vs. Code & Weight Licensing:** The 34-class HaGRIDv2 dataset is distributed upstream under a variant of the Creative Commons Attribution-ShareAlike 4.0 International License ([HaGRIDv2 license](https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf)). Derived weights in `models/` and statistics in `configs/dl_scaler.json` are governed by [`models/LICENSE`](../models/LICENSE), whereas original repository source code, documentation, and synthetic fixtures in `data/sample/` are released under the root [MIT License](../LICENSE).
- To rebuild landmark files from raw HaGRID annotation JSONs:
  ```bash
  python scripts/prepare_data.py extract-hagrid --input-dir <raw_hagrid_json_dir>
  ```
- Copy `.env.example` to `.env` (`cp .env.example .env` on macOS/Linux/Git Bash or `copy .env.example .env` on Windows) and set `DATA_DIR` to your local external dataset folder (e.g., `/path/to/hagrid-archive` or `D:\path\to\hagrid-archive`):

```text
<DATA_DIR>/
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
