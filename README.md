# Detecting Hand Gestures for Gaming Using Deep Learning

A collaborative **2025 Bachelor's Capstone Project** at **Vellore Institute of Technology (VIT), Chennai**, investigating real-time 34-class hand gesture recognition from 21-point 2D **MediaPipe** hand landmarks on the **HaGRID** dataset using deep learning models and a custom **CNN-Transformer**.

---

## Overview & Motivation

Gesture-based interaction provides a natural, controller-free control mechanism for interactive applications and gaming. Processing full RGB video streams frame by frame introduces high computational overhead and sensitivity to background clutter. Instead, this project extracts **21 2D hand landmarks** `(21, 2)` per frame using **MediaPipe Hands** and compares recurrent, convolutional, and attention-based classifiers across **34 HaGRID gesture classes** (`33` gestures + `no_gesture`) to balance classification accuracy and real-time responsiveness.

---

## Pipeline & Model Architectures

```mermaid
flowchart LR
    A["Webcam Frame / HaGRID JSON"] --> B["MediaPipe Hand Landmarks (21 x 2)"]
    B --> C["Per-Coordinate Standardization (configs/dl_scaler.json)"]
    C --> D1["LSTM (lstm_2)"]
    C --> D2["Vision Transformer (vit)"]
    C --> D3["CNN-LSTM Hybrid (cnn_lstm_2)"]
    C --> D4["Custom CNN-Transformer (cnn_transformer_2)"]
    D1 --> E["34-Class Gesture Prediction"]
    D2 --> E
    D3 --> E
    D4 --> E
```

### Deep Learning Models
- **Custom CNN-Transformer (`cnn_transformer_2`, Best Performer):** Two 1D convolutional layers (`Conv1D(64, kernel_size=3)` → `MaxPooling1D(2)` → `Conv1D(128, kernel_size=3)`) extract local landmark features, followed by a Transformer encoder (`MultiHeadAttention` with `4` heads and `key_dim=64`, feed-forward `Dense(128)`, `dropout=0.1`, residual connections, and `LayerNormalization`), `GlobalAveragePooling1D`, `Dense(128, L2=0.01)`, `Dropout(0.3)`, and a 34-way softmax head.
- **LSTM (`lstm_2`):** Stacked recurrent layers (`LSTM(128, return_sequences=True, L2=0.01)` → `LSTM(64)`) followed by `Dense(128, L2=0.01)`, `Dropout(0.3)`, and a 34-way softmax head.
- **CNN-LSTM Hybrid (`cnn_lstm_2`):** `Conv1D(64, L2=0.01)` → `MaxPooling1D(2)` → `Dropout(0.3)` → `Conv1D(128, L2=0.01)` followed by stacked `LSTM(64, return_sequences=True)` → `LSTM(64)`, `Dense(128, L2=0.01)`, `Dropout(0.3)`, and a 34-way softmax head.
- **Vision Transformer (`vit`):** Treats the `21` landmarks as sequence tokens with a `Dense(128)` projection and learned `Embedding(21, 128)` positional encoding, followed by `6` Transformer encoder blocks (`MultiHeadAttention` with `4` heads and `key_dim=128`, `Dense(128, relu)`, residual connections, and `LayerNormalization`), `GlobalAveragePooling1D`, and a 34-way softmax head.
- **Additional Notebook Baselines:** `cnn_2` (1D CNN) and `3d_cnn` (3D CNN) are preserved in [`notebooks/original_training_eval.ipynb`](notebooks/original_training_eval.ipynb) and [`src/gesture_recognition/architectures.py`](src/gesture_recognition/architectures.py).

### Preprocessing & Training Setup
- **Landmark Representation:** Single-hand `(21, 2)` `(x, y)` landmark coordinates from MediaPipe Hands / HaGRID JSON annotations (`configs/gestures.json` and `models/label_encoder.pkl`).
- **Standardization:** Per-coordinate `(x, y)` `StandardScaler` normalization (`configs/dl_scaler.json` stores the training-set scaler statistics used by the saved `.keras` models; `models/scaler.pkl` is a 46-feature scaler reserved for tabular ML baselines).
- **Training Configuration:** `Adam` optimizer, `categorical_crossentropy` loss, `epochs=50`, `batch_size=32`, an `80/20` stratified split (`random_state=42`), and `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)`.

---

## Original Experimental Results

The table below reports the capstone evaluation recorded in [`results/historical/results.txt`](results/historical/results.txt) and [`notebooks/original_training_eval.ipynb`](notebooks/original_training_eval.ipynb) (Cells 10–15) on a 20% stratified split of `test.json` (`n = 30,205` samples out of `151,022` test records across 34 classes, using per-coordinate `StandardScaler` normalization):

| Model | Accuracy | Precision | Recall | F1-Score | Eval Time (s) |
|---|---:|---:|---:|---:|---:|
| **Custom CNN-Transformer (`cnn_transformer_2`)** | **96.34%** | **96.60%** | **96.34%** | **96.24%** | 3.60 |
| LSTM (`lstm_2`) | 96.20% | 96.75% | 96.20% | 95.97% | 2.56 |
| CNN-LSTM (`cnn_lstm_2`) | 95.66% | 95.99% | 95.66% | 95.51% | 2.70 |
| Vision Transformer (`vit`) | 93.20% | 93.43% | 93.20% | 92.96% | 8.22 |
| 3D-CNN (`3d_cnn`, notebook baseline, weights not included) | 92.38% | 92.84% | 92.38% | 92.12% | 2.29 |

`Eval Time (s)` measures total dataset-level batch prediction time (`batch_size=32` over `n = 30,205` samples) from the original evaluation run, not per-frame latency or live webcam FPS. The `3D-CNN` row was evaluated in the original notebook as a baseline; its trained weights are not shipped in `models/`. The saved `.keras` weights in `models/` were trained on `743,220` records from `hagrid_dl_dataset.json` and classify single-hand `(21, 2)` landmark coordinates. Detailed preprocessing, scaler, and evaluation notes are documented in [`results/README.md`](results/README.md).

### Original Training & Confusion Plots (`cnn_transformer_2`)

![CNN-Transformer Training Curves](results/historical/plots/training_curves/CNN_T.png)

![CNN-Transformer Top-5 Misclassified Confusion Matrix](results/historical/plots/confusion_matrices/CNNT.png)

---

## Installation

The project targets **Python 3.10–3.12** (tested with Python 3.12, TensorFlow 2.18.1, and MediaPipe 0.10.21) and uses [`uv`](https://docs.astral.sh/uv/) for dependency management:

```bash
# 1. Clone the repository
git clone https://github.com/C00LOO5/Study-Hand-Gesture-Recognition-using-AI-models-.git
cd Study-Hand-Gesture-Recognition-using-AI-models-

# 2. Install dependencies and the gesture-recognition package
uv sync

# 3. Optional: configure external DATA_DIR for full HaGRID landmark files
#    macOS / Linux / Git Bash: cp .env.example .env
#    Windows Command Prompt:   copy .env.example .env
cp .env.example .env
```

---

## Usage

### Real-Time Webcam Demonstration
The webcam demo captures video via OpenCV, extracts single-hand landmarks with MediaPipe (`max_num_hands=1`), standardizes coordinates with `configs/dl_scaler.json`, and overlays live predictions from the saved models. Press `q` to quit.

```bash
# Run with all 4 saved models
uv run python scripts/demo.py

# Run with the Custom CNN-Transformer model only
uv run python scripts/demo.py --models cnn_transformer_2

# Select a specific camera index or subset of models
uv run python scripts/demo.py --camera 0 --models cnn_transformer_2 lstm_2
```

### Evaluation, Benchmarking & Training
```bash
# Evaluate saved models on external DATA_DIR/test.json (20% stratified split)
uv run python scripts/evaluate.py --normalize-mode historical --split-ratio 0.2 --save-summary

# Quick offline smoke evaluation and test check using sample fixtures in data/sample/
uv run python scripts/evaluate.py --sample
uv run python scripts/benchmark.py --sample
uv run pytest -v

# Train an architecture from scratch (fits a fresh train-only StandardScaler)
uv run python scripts/train.py --model cnn_transformer_2 --epochs 50

# Extract landmarks from raw HaGRID annotation JSONs into DATA_DIR
uv run python scripts/prepare_data.py extract-hagrid --input-dir <raw_hagrid_json_dir>
```

---

## Repository Structure

```text
hand-gesture-recognition/
├── configs/
│   ├── dl_scaler.json            # Per-coordinate StandardScaler statistics for saved DL models
│   ├── gestures.json             # Ordered 34 HaGRID gesture class names
│   ├── models.yaml               # Model registry and display settings
│   └── training.yaml             # Dataset filenames, split ratios, and model hyperparameters
├── data/
│   ├── README.md                 # External DATA_DIR layout & dataset provenance
│   └── sample/                   # Small synthetic sample fixtures for offline smoke checks
├── docs/
│   └── papers/references.bib     # Project bibliography
├── models/
│   ├── LICENSE                   # HaGRIDv2-derived model weights & scaler license notice
│   ├── cnn_lstm_2_model.keras    # Saved CNN-LSTM weights
│   ├── cnn_transformer_2_model.keras  # Saved Custom CNN-Transformer weights
│   ├── lstm_2_model.keras        # Saved LSTM weights
│   ├── vit_model.keras           # Saved Vision Transformer weights
│   ├── label_encoder.pkl         # 34-class scikit-learn LabelEncoder
│   └── scaler.pkl                # 46-feature StandardScaler for tabular ML evaluation
├── notebooks/
│   └── original_training_eval.ipynb   # Original Kaggle training & evaluation notebook
├── results/
│   ├── README.md                 # Evaluation & scaler documentation
│   ├── historical/               # Capstone metrics (results.txt, report.txt, metrics_summary.*) & plots
│   └── runs/                     # Output directory for evaluate.py and benchmark.py
├── scripts/                      # CLI entrypoints: demo.py, evaluate.py, benchmark.py, train.py, prepare_data.py
├── src/gesture_recognition/      # Core package: config, preprocessing, architectures, training, evaluation, inference
├── tests/                        # Unit and integration tests
├── pyproject.toml & uv.lock      # Locked dependency configuration
└── .env.example                  # Environment variable template (DATA_DIR, MODELS_DIR)
```

---

## Contributors, Dataset Attribution & Licensing

- **Authors:** **Kartheek Nitin Pawar** (`C00LOO5`) and **Anshuman Pati** — B.Tech. Capstone Project (2025), School of Computer Science and Engineering, **Vellore Institute of Technology (VIT), Chennai**.
- **Faculty Guide:** **Dr. Elakiya E**, Assistant Professor, School of Computer Science and Engineering, VIT Chennai.
- **Bibliography:** The original 2025 capstone literature references are preserved in [`docs/papers/references.bib`](docs/papers/references.bib).
- **Dataset Attribution:** Hand landmarks and 34-class gesture labels originate from **HaGRID / HaGRIDv2** (Kapitanov et al., WACV 2024; Nuzhdin et al., 2024, [arXiv:2412.01508](https://arxiv.org/abs/2412.01508); [`hukenovs/hagrid`](https://github.com/hukenovs/hagrid)).
- **Code & Documentation License:** Released under the [MIT License](LICENSE) (`Copyright (c) 2025 Kartheek Nitin Pawar`).
- **Model Weights & Scaler License:** Pretrained weights in `models/` and `configs/dl_scaler.json` are excluded from the MIT License and governed by [`models/LICENSE`](models/LICENSE) under HaGRIDv2's [`Public license with attribution and conditions reserved`](https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf) (CC BY-SA 4.0-based ShareAlike terms).
