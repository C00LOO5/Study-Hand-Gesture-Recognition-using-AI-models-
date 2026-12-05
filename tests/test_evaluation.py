"""Tests for evaluation metrics, sample artifact alignment, and smoke evaluation/training."""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import classification_report

from gesture_recognition.config import load_dl_scaler_config, resolve_dataset_path, resolve_model_path
from gesture_recognition.evaluation import compute_classification_metrics, evaluate_dl_models
from gesture_recognition.preprocessing import load_dl_dataset, load_ml_dataset
from gesture_recognition.training import train_dl_model


def test_compute_classification_metrics() -> None:
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 0])

    metrics = compute_classification_metrics(y_true, y_pred, top_n=2)
    assert abs(metrics["accuracy"] - (4 / 6)) < 1e-6
    assert metrics["confusion_matrix"].shape == (3, 3)
    assert len(metrics["top_misclassified"]) == 2
    assert metrics["top_misclassified"]["total_misclassified"].sum() == 2


def test_compute_classification_metrics_zero_division_matches_report() -> None:
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 0, 0, 0, 0])

    metrics = compute_classification_metrics(y_true, y_pred, top_n=3)
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    assert abs(metrics["accuracy"] - report["accuracy"]) < 1e-9
    assert abs(metrics["precision"] - report["weighted avg"]["precision"]) < 1e-9
    assert abs(metrics["recall"] - report["weighted avg"]["recall"]) < 1e-9
    assert abs(metrics["f1_score"] - report["weighted avg"]["f1-score"]) < 1e-9


def test_sample_datasets_match_production_encoder_and_46_feature_scaler() -> None:
    encoder = joblib.load(resolve_model_path("label_encoder.pkl", include_legacy=False))
    scaler = joblib.load(resolve_model_path("scaler.pkl", include_legacy=False))

    _, dl_labels = load_dl_dataset(resolve_dataset_path("sample_dl.json", use_sample=True))
    encoded_dl = encoder.transform(dl_labels)
    assert len(set(encoded_dl)) == 34

    x_ml, ml_labels = load_ml_dataset(resolve_dataset_path("sample_ml.csv", use_sample=True))
    assert scaler.n_features_in_ == 46
    scaled = scaler.transform(x_ml)
    assert scaled.shape == (170, 46)
    assert len(set(encoder.transform(ml_labels))) == 34


def test_evaluate_dl_models_on_synthetic_sample() -> None:
    rows = evaluate_dl_models(
        use_sample=True,
        normalize_mode="historical",
        plot=False,
        save_summary=False,
        print_report=False,
    )
    assert len(rows) == 4
    assert all(r["num_samples"] == 170 and r["synthetic_fixture"] is True for r in rows)


def test_training_smoke_uses_train_only_scaler_not_historical(tmp_path: Path) -> None:
    model_out, history_out = train_dl_model(
        model_name="cnn_transformer_2",
        models_dir=tmp_path,
        outputs_dir=tmp_path,
        epochs=2,
        batch_size=16,
        use_sample=True,
    )
    assert model_out.is_file()
    assert history_out.is_file()
    scaler_out = tmp_path / "cnn_transformer_2_scaler.json"
    assert scaler_out.is_file()

    saved_scaler = json.loads(scaler_out.read_text(encoding="utf-8"))
    hist_scaler = load_dl_scaler_config()
    assert saved_scaler["n_samples_seen"] == int(170 * 0.8 * 21)
    assert saved_scaler["mean"] != hist_scaler["mean"]
