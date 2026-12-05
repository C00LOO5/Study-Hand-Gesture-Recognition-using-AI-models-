"""Evaluation metrics, confusion matrices, and model benchmarking."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from gesture_recognition.config import (
    get_runs_results_dir,
    load_models_config,
    load_training_config,
    resolve_dataset_path,
    resolve_model_path,
)
from gesture_recognition.preprocessing import (
    apply_historical_dl_scaler,
    load_dl_dataset,
    load_ml_dataset,
    normalize_dl_landmarks,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    top_n: int = 5,
) -> dict[str, Any]:
    """Compute weighted classification metrics, confusion matrix, and top misclassifications."""
    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    recall = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    support = np.sum(cm, axis=1)
    misclassified = support - np.diagonal(cm)
    misclassification_rate = np.divide(
        misclassified,
        support,
        out=np.zeros_like(misclassified, dtype=float),
        where=support > 0,
    )
    top_indices = np.argsort(misclassified)[::-1][:top_n]
    top_df = pd.DataFrame(
        {
            "class_index": top_indices,
            "misclassification_rate": misclassification_rate[top_indices],
            "total_misclassified": misclassified[top_indices],
        }
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": cm,
        "top_misclassified": top_df,
    }


def plot_top_misclassified_cm(
    cm: np.ndarray,
    top_indices: np.ndarray,
    class_names: list[str] | np.ndarray,
    model_name: str,
    save_path: Path | None = None,
    show: bool = True,
) -> None:
    """Plot a confusion matrix heatmap for the top misclassified classes."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm_filtered = cm[top_indices, :][:, top_indices]
    labels = [class_names[i] for i in top_indices]

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm_filtered,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {model_name} (Top {len(top_indices)} Misclassified)")
    plt.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
    if show:
        plt.show()
    else:
        plt.close()


def _prepare_eval_inputs(
    x_dl: np.ndarray,
    y_true: np.ndarray,
    normalize_mode: str,
    split_ratio: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply exactly one scaling strategy and optional stratified test split."""
    if normalize_mode == "historical":
        x_prepared = apply_historical_dl_scaler(x_dl, already_scaled=False)
    elif normalize_mode == "fit_eval":
        x_prepared, _ = normalize_dl_landmarks(x_dl, fit=True)
    elif normalize_mode == "raw":
        x_prepared = x_dl.astype(np.float32)
    else:
        raise ValueError(
            f"Unsupported normalize_mode '{normalize_mode}'. "
            "Expected 'historical', 'fit_eval', or 'raw'."
        )

    if 0.0 < split_ratio < 1.0:
        _, x_eval, _, y_eval = train_test_split(
            x_prepared,
            y_true,
            test_size=split_ratio,
            random_state=random_state,
            stratify=y_true,
        )
        return x_eval, y_eval
    return x_prepared, y_true


def evaluate_dl_models(
    use_sample: bool = False,
    normalize_mode: str = "historical",
    split_ratio: float = 1.0,
    plot: bool = False,
    save_summary: bool = False,
    print_report: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate saved DL models from models/ and write runs to results/runs/."""
    import tensorflow as tf

    models_cfg = load_models_config()
    train_cfg = load_training_config()
    ds_name = (
        train_cfg["dataset"]["sample_dl_file"]
        if use_sample
        else train_cfg["dataset"]["dl_test_file"]
    )
    x_dl, raw_labels = load_dl_dataset(resolve_dataset_path(ds_name, use_sample=use_sample))

    encoder_name = models_cfg["preprocessors"]["label_encoder"]
    label_encoder = joblib.load(resolve_model_path(encoder_name, include_legacy=False))
    y_true = label_encoder.transform(raw_labels)

    x_eval, y_eval = _prepare_eval_inputs(
        x_dl,
        y_true,
        normalize_mode=normalize_mode,
        split_ratio=split_ratio,
        random_state=train_cfg["split"]["random_state"],
    )

    eval_cfg = train_cfg["evaluation"]
    batch_size = eval_cfg["batch_size"]
    top_n = eval_cfg["top_n_misclassified"]
    if use_sample:
        print(
            "Note: Evaluating on synthetic sample fixtures (data/sample/) to verify "
            "pipeline functionality rather than trained-model accuracy."
        )
    rows: list[dict[str, Any]] = []

    for key, spec in models_cfg["production_models"].items():
        model = tf.keras.models.load_model(
            str(resolve_model_path(spec["filename"], include_legacy=False))
        )
        start = time.time()
        y_pred = np.argmax(model.predict(x_eval, batch_size=batch_size, verbose=0), axis=1)
        elapsed = time.time() - start

        metrics = compute_classification_metrics(y_eval, y_pred, top_n=top_n)
        name = spec["display_name"]
        print(
            f"{name} [{normalize_mode}, n={len(x_eval)}] - "
            f"Accuracy: {metrics['accuracy'] * 100:.2f}%, "
            f"Precision: {metrics['precision'] * 100:.2f}%, "
            f"Recall: {metrics['recall'] * 100:.2f}%, "
            f"F1: {metrics['f1_score'] * 100:.2f}%, Time: {elapsed:.2f}s"
        )
        if print_report:
            print(
                classification_report(
                    y_eval,
                    y_pred,
                    labels=list(range(len(label_encoder.classes_))),
                    target_names=label_encoder.classes_,
                    zero_division=0,
                )
            )

        if plot:
            plot_top_misclassified_cm(
                metrics["confusion_matrix"],
                metrics["top_misclassified"]["class_index"].to_numpy(),
                label_encoder.classes_,
                name,
            )

        rows.append(
            {
                "key": key,
                "model": name,
                "normalize_mode": normalize_mode,
                "num_samples": int(len(x_eval)),
                "synthetic_fixture": bool(use_sample),
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1_score"],
                "eval_time_sec": elapsed,
                "ms_per_sample": (elapsed / max(len(x_eval), 1)) * 1000.0,
            }
        )

    if save_summary:
        out_dir = get_runs_results_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = "sample" if use_sample else "full"
        with (out_dir / f"eval_{suffix}_{normalize_mode}.json").open("w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        pd.DataFrame(rows).to_csv(out_dir / f"eval_{suffix}_{normalize_mode}.csv", index=False)

    return rows


def evaluate_legacy_ml_models(use_sample: bool = False) -> list[dict[str, Any]]:
    """Evaluate external legacy ML models (SVM, KNN, XGBoost) using 46-feature scaler.pkl."""
    models_cfg = load_models_config()
    train_cfg = load_training_config()
    ds_name = (
        train_cfg["dataset"]["sample_ml_file"]
        if use_sample
        else train_cfg["dataset"]["ml_test_file"]
    )
    x_df, raw_labels = load_ml_dataset(resolve_dataset_path(ds_name, use_sample=use_sample))

    label_encoder = joblib.load(
        resolve_model_path(models_cfg["preprocessors"]["label_encoder"], include_legacy=False)
    )
    scaler = joblib.load(
        resolve_model_path(models_cfg["preprocessors"]["scaler"], include_legacy=False)
    )
    x_scaled = scaler.transform(x_df)
    y_true = label_encoder.transform(raw_labels)

    if use_sample:
        print(
            "Note: Evaluating on synthetic sample fixtures (data/sample/) to verify "
            "pipeline functionality rather than trained-model accuracy."
        )
    rows: list[dict[str, Any]] = []
    for key, spec in models_cfg["legacy_ml_models"].items():
        model = joblib.load(resolve_model_path(spec["filename"], include_legacy=True))
        start = time.time()
        y_pred = model.predict(x_scaled)
        elapsed = time.time() - start

        metrics = compute_classification_metrics(y_true, y_pred)
        name = spec["display_name"]
        print(
            f"{name} - Accuracy: {metrics['accuracy'] * 100:.2f}%, "
            f"Precision: {metrics['precision'] * 100:.2f}%, "
            f"Recall: {metrics['recall'] * 100:.2f}%, "
            f"F1: {metrics['f1_score'] * 100:.2f}%, Time: {elapsed:.2f}s"
        )
        rows.append(
            {
                "key": key,
                "model": name,
                "num_samples": int(len(x_df)),
                "synthetic_fixture": bool(use_sample),
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1_score"],
                "eval_time_sec": elapsed,
                "ms_per_sample": (elapsed / max(len(x_df), 1)) * 1000.0,
            }
        )
    return rows
