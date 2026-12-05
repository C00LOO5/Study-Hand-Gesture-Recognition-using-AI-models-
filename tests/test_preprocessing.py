"""Tests for dataset loading, validation, historical DL scaling, and preprocessing math."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gesture_recognition.config import load_gestures_config, resolve_dataset_path
from gesture_recognition.preprocessing import (
    apply_historical_dl_scaler,
    build_historical_dl_scaler,
    combine_landmark_csvs,
    compute_pairwise_distances,
    extract_hagrid_json_dir,
    load_dl_dataset,
    load_ml_dataset,
    normalize_dl_landmarks,
    preprocess_custom_landmarks,
    validate_dl_records,
)


def test_synthetic_dl_and_ml_shapes_and_validation() -> None:
    valid_labels = set(load_gestures_config()["classes"])
    x_dl, y_dl = load_dl_dataset(
        resolve_dataset_path("sample_dl.json", use_sample=True),
        validate=True,
        valid_labels=valid_labels,
    )
    assert x_dl.shape == (170, 21, 2)
    assert len(y_dl) == 170
    assert set(y_dl) == valid_labels

    x_ml, y_ml = load_ml_dataset(resolve_dataset_path("sample_ml.csv", use_sample=True))
    assert x_ml.shape == (170, 46)
    assert len(y_ml) == 170


def test_invalid_dl_records_are_rejected() -> None:
    invalid_path = resolve_dataset_path("sample_invalid_dl.json", use_sample=True)
    records = json.loads(invalid_path.read_text(encoding="utf-8"))
    valid_labels = set(load_gestures_config()["classes"])

    for record in records:
        with pytest.raises(ValueError):
            validate_dl_records([record], valid_labels=valid_labels)

    with pytest.raises(ValueError):
        load_dl_dataset(invalid_path, validate=True, valid_labels=valid_labels)


def test_normalize_dl_landmarks_and_historical_scaler_guard() -> None:
    rng = np.random.default_rng(0)
    raw = rng.normal(loc=0.5, scale=0.17, size=(20, 21, 2)).astype(np.float32)
    norm, scaler = normalize_dl_landmarks(raw, fit=True)
    assert norm.shape == raw.shape
    flat = norm.reshape(-1, 2)
    assert np.allclose(flat.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(flat.std(axis=0), 1.0, atol=1e-5)

    norm2, _ = normalize_dl_landmarks(raw, scaler=scaler, fit=False)
    assert np.allclose(norm, norm2, atol=1e-6)

    hist_scaler = build_historical_dl_scaler()
    expected = ((raw.astype(np.float64) - hist_scaler.mean_) / hist_scaler.scale_).astype(
        np.float32
    )
    scaled = apply_historical_dl_scaler(raw, already_scaled=False)
    assert np.allclose(scaled, expected, atol=1e-6)

    with pytest.raises(ValueError, match="double-scale"):
        apply_historical_dl_scaler(scaled, already_scaled=True)


def test_extract_hagrid_json_dir_roundtrip(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    sample_ann = {
        "img_1": {
            "hand_landmarks": [[[0.1 * i, 0.2 * i] for i in range(21)]],
            "labels": ["palm"],
            "bboxes": [[0.1, 0.2, 0.3, 0.4]],
        },
        "img_invalid": {
            "hand_landmarks": [[]],
            "labels": ["fist"],
            "bboxes": [[0.0, 0.0, 0.1, 0.1]],
        },
    }
    (raw_dir / "palm.json").write_text(json.dumps(sample_ann), encoding="utf-8")

    out_csv = tmp_path / "out.csv"
    out_json = tmp_path / "out.json"
    ml_count, dl_count = extract_hagrid_json_dir(raw_dir, out_csv, out_json)
    assert ml_count == 1
    assert dl_count == 1

    df = pd.read_csv(out_csv)
    assert df.shape == (1, 47)
    assert df["label"].iloc[0] == "palm"


def test_extract_hagrid_json_dir_skips_empty_lists_and_missing_fields(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_edge"
    raw_dir.mkdir()
    sample_ann = {
        "img_empty_landmarks": {"hand_landmarks": [], "labels": ["no_gesture"], "bboxes": []},
        "img_missing_landmarks": {"labels": ["no_gesture"]},
        "img_short_landmarks": {"hand_landmarks": [[[0.1, 0.2]] * 5], "labels": [], "bboxes": []},
        "img_valid_minimal": {
            "hand_landmarks": [[[0.01 * i, 0.02 * i] for i in range(21)]],
            "labels": [],
            "bboxes": [],
        },
    }
    (raw_dir / "mixed.json").write_text(json.dumps(sample_ann), encoding="utf-8")

    out_csv = tmp_path / "out_edge.csv"
    out_json = tmp_path / "out_edge.json"
    ml_count, dl_count = extract_hagrid_json_dir(raw_dir, out_csv, out_json)
    assert ml_count == 1
    assert dl_count == 1

    records = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(records) == 1
    assert records[0]["image_id"] == "img_valid_minimal"
    assert records[0]["label"] == "unknown"
    assert records[0]["bbox"] == {"x_min": None, "y_min": None, "width": None, "height": None}


def test_combine_and_preprocess_custom_landmarks(tmp_path: Path) -> None:
    cols = [f"x_{i}" for i in range(21)] + [f"y_{i}" for i in range(21)] + [f"z_{i}" for i in range(21)]
    rng = np.random.default_rng(7)

    df_a = pd.DataFrame(rng.uniform(size=(4, 63)), columns=cols)
    df_a["gesture_label"] = "fist"
    df_b = pd.DataFrame(rng.uniform(size=(4, 63)), columns=cols)
    df_b["gesture_label"] = "palm"

    csv_a = tmp_path / "a.csv"
    csv_b = tmp_path / "b.csv"
    combined = tmp_path / "combined.csv"
    preproc = tmp_path / "preproc.csv"
    df_a.to_csv(csv_a, index=False)
    df_b.to_csv(csv_b, index=False)

    n_combined = combine_landmark_csvs([csv_a, csv_b], combined)
    assert n_combined == 8

    dists, dist_cols = compute_pairwise_distances(df_a[cols])
    assert dists.shape == (4, 210)
    assert len(dist_cols) == 210

    n_preproc = preprocess_custom_landmarks(combined, preproc)
    assert n_preproc == 8
    out_df = pd.read_csv(preproc)
    assert out_df.shape == (8, 63 + 210 + 1)
    assert out_df.drop(columns=["gesture_label"]).min().min() >= -1e-9
    assert out_df.drop(columns=["gesture_label"]).max().max() <= 1.0 + 1e-9
