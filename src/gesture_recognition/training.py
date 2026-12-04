"""Training pipeline for DL gesture recognition architectures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.model_selection import train_test_split

from gesture_recognition.architectures import build_model
from gesture_recognition.config import (
    get_models_dir,
    get_outputs_dir,
    load_models_config,
    load_training_config,
    resolve_dataset_path,
    resolve_model_path,
)
from gesture_recognition.preprocessing import load_dl_dataset, normalize_dl_landmarks


def _resolve_output_filename(model_name: str, models_cfg: dict[str, Any]) -> str:
    for group in ("production_models", "experimental_dl_models"):
        entry = models_cfg.get(group, {}).get(model_name)
        if entry and "filename" in entry:
            return entry["filename"]
    return f"{model_name}_model.keras"


def train_dl_model(
    model_name: str,
    dataset_path: Path | None = None,
    models_dir: Path | None = None,
    outputs_dir: Path | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    use_sample: bool = False,
) -> tuple[Path, Path]:
    """Train a registered DL model using train-only StandardScaler fit and save artifacts."""
    import tensorflow as tf

    train_cfg = load_training_config()
    models_cfg = load_models_config()

    ds_cfg = train_cfg["dataset"]
    default_ds = ds_cfg["sample_dl_file"] if use_sample else ds_cfg["dl_train_file"]
    resolved_dataset = dataset_path or resolve_dataset_path(default_ds, use_sample=use_sample)

    x_dl, labels = load_dl_dataset(resolved_dataset)
    encoder_name = models_cfg["preprocessors"]["label_encoder"]
    label_encoder = joblib.load(resolve_model_path(encoder_name, include_legacy=True))

    y_encoded = label_encoder.transform(labels)
    y_categorical = tf.keras.utils.to_categorical(
        y_encoded, num_classes=len(label_encoder.classes_)
    )

    # Fit StandardScaler exclusively on X_train (do not reuse configs/dl_scaler.json).
    split_cfg = train_cfg["split"]
    x_train_raw, x_val_raw, y_train, y_val = train_test_split(
        x_dl,
        y_categorical,
        test_size=split_cfg["test_size"],
        random_state=split_cfg["random_state"],
        stratify=y_categorical if split_cfg.get("stratify", True) else None,
    )
    x_train, train_scaler = normalize_dl_landmarks(x_train_raw, fit=True)
    x_val, _ = normalize_dl_landmarks(x_val_raw, scaler=train_scaler, fit=False)

    if model_name == "3d_cnn":
        x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], x_train.shape[2], 1, 1))
        x_val = x_val.reshape((x_val.shape[0], x_val.shape[1], x_val.shape[2], 1, 1))

    model = build_model(
        model_name=model_name,
        num_classes=len(label_encoder.classes_),
        input_shape=x_train.shape[1:],
        cfg=train_cfg.get("architectures"),
    )

    tr_cfg = train_cfg["training"]
    es_cfg = tr_cfg["early_stopping"]
    model.compile(
        optimizer=tr_cfg["optimizer"],
        loss=tr_cfg["loss"],
        metrics=tr_cfg["metrics"],
    )
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor=es_cfg["monitor"],
        patience=es_cfg["patience"],
        restore_best_weights=es_cfg["restore_best_weights"],
    )

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs or tr_cfg["epochs"],
        batch_size=batch_size or tr_cfg["batch_size"],
        callbacks=[early_stopping],
    )

    target_models_dir = models_dir or get_models_dir()
    target_outputs_dir = outputs_dir or get_outputs_dir()
    target_models_dir.mkdir(parents=True, exist_ok=True)
    target_outputs_dir.mkdir(parents=True, exist_ok=True)

    model_out = target_models_dir / _resolve_output_filename(model_name, models_cfg)
    history_out = target_outputs_dir / f"{model_name}_training_history.json"
    scaler_out = target_outputs_dir / f"{model_name}_scaler.json"

    model.save(str(model_out))
    with history_out.open("w", encoding="utf-8") as f:
        json.dump(history.history, f, indent=2)
    with scaler_out.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "mean": [float(v) for v in train_scaler.mean_],
                "scale": [float(v) for v in train_scaler.scale_],
                "var": [float(v) for v in train_scaler.var_],
                "n_samples_seen": int(train_scaler.n_samples_seen_),
            },
            f,
            indent=2,
        )

    return model_out, history_out
