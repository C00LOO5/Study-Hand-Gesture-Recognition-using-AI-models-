"""Dataset loading, landmark extraction, normalization, and feature engineering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from gesture_recognition.config import load_dl_scaler_config


def validate_dl_records(
    records: list[dict[str, Any]],
    valid_labels: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Validate structured DL JSON records and raise ValueError on malformed entries."""
    if not isinstance(records, list) or not records:
        raise ValueError("DL dataset must be a non-empty JSON list.")
    for idx, entry in enumerate(records):
        if not isinstance(entry, dict):
            raise ValueError(f"Record {idx} is not a JSON object.")
        landmarks = entry.get("hand_landmarks")
        if not isinstance(landmarks, list) or len(landmarks) != 21:
            raise ValueError(f"Record {idx} must contain exactly 21 hand landmarks.")
        for lm in landmarks:
            if not isinstance(lm, list) or len(lm) != 2:
                raise ValueError(f"Record {idx} contains non-2D landmark coordinates.")
        label = entry.get("label")
        if not isinstance(label, str) or not label:
            raise ValueError(f"Record {idx} is missing a valid string 'label'.")
        if valid_labels is not None and label not in valid_labels:
            raise ValueError(f"Record {idx} has unknown label '{label}'.")
    return records


def load_dl_dataset(
    json_path: Path,
    validate: bool = False,
    valid_labels: set[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Load HaGRID DL JSON into landmark array of shape (N, 21, 2) and label list."""
    with Path(json_path).open("r", encoding="utf-8") as f:
        records = json.load(f)
    if validate:
        validate_dl_records(records, valid_labels=valid_labels)
    landmarks = np.array([entry["hand_landmarks"] for entry in records], dtype=np.float32)
    labels = [entry["label"] for entry in records]
    return landmarks, labels


def load_ml_dataset(csv_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load HaGRID ML CSV into 46-column feature DataFrame and label Series."""
    df = pd.read_csv(csv_path)
    return df.drop(columns=["label"]), df["label"]


def normalize_dl_landmarks(
    landmarks: np.ndarray,
    scaler: StandardScaler | None = None,
    fit: bool = True,
) -> tuple[np.ndarray, StandardScaler]:
    """Normalize (N, 21, 2) coordinates per axis in float64 via StandardScaler."""
    if landmarks.ndim != 3 or landmarks.shape[1:] != (21, 2):
        raise ValueError(f"Expected landmarks shape (N, 21, 2), got {landmarks.shape}.")
    if scaler is None:
        scaler = StandardScaler()
    # Fit/transform in float64 to match original notebook precision and avoid float32 drift.
    flat = landmarks.reshape(-1, landmarks.shape[-1]).astype(np.float64)
    scaled = scaler.fit_transform(flat) if fit else scaler.transform(flat)
    return scaled.reshape(landmarks.shape).astype(np.float32), scaler


def build_historical_dl_scaler() -> StandardScaler:
    """Build the training-set (2,) StandardScaler from configs/dl_scaler.json."""
    cfg = load_dl_scaler_config()
    scaler = StandardScaler()
    scaler.mean_ = np.array(cfg["mean"], dtype=np.float64)
    scaler.scale_ = np.array(cfg["scale"], dtype=np.float64)
    scaler.var_ = np.array(cfg["var"], dtype=np.float64)
    scaler.n_samples_seen_ = int(cfg["n_samples_seen"])
    scaler.n_features_in_ = 2
    return scaler


def apply_historical_dl_scaler(
    landmarks: np.ndarray,
    already_scaled: bool = False,
) -> np.ndarray:
    """Apply training-set DL coordinate standardization exactly once."""
    if already_scaled:
        raise ValueError("Refusing to double-scale landmarks already marked as scaled.")
    scaler = build_historical_dl_scaler()
    scaled, _ = normalize_dl_landmarks(landmarks, scaler=scaler, fit=False)
    return scaled


def extract_hagrid_json_dir(
    input_dir: Path,
    output_ml_csv: Path,
    output_dl_json: Path,
) -> tuple[int, int]:
    """Convert raw HaGRID annotation JSONs into flat ML CSV and structured DL JSON."""
    json_files = sorted(Path(input_dir).glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in '{input_dir}'.")

    ml_rows = []
    dl_rows = []

    for json_file in json_files:
        with json_file.open("r", encoding="utf-8") as f:
            annotations = json.load(f)

        for image_id, data in annotations.items():
            raw_landmarks = data.get("hand_landmarks")
            hand_landmarks = (
                raw_landmarks[0]
                if isinstance(raw_landmarks, list) and raw_landmarks
                else []
            )
            if not isinstance(hand_landmarks, list) or len(hand_landmarks) != 21:
                continue

            raw_labels = data.get("labels")
            label = (
                raw_labels[0]
                if isinstance(raw_labels, list) and raw_labels
                else "unknown"
            )
            raw_bboxes = data.get("bboxes")
            bbox = (
                raw_bboxes[0]
                if isinstance(raw_bboxes, list) and raw_bboxes
                else None
            )
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                x_min, y_min, width, height = bbox
            else:
                x_min, y_min, width, height = None, None, None, None

            flat_features = [coord for lm in hand_landmarks for coord in lm]
            flat_features.extend([x_min, y_min, width, height, label])
            ml_rows.append(flat_features)

            dl_rows.append(
                {
                    "image_id": image_id,
                    "label": label,
                    "hand_landmarks": hand_landmarks,
                    "bbox": {
                        "x_min": x_min,
                        "y_min": y_min,
                        "width": width,
                        "height": height,
                    },
                }
            )

    column_names = [f"x{i}" if j % 2 == 0 else f"y{i}" for i in range(21) for j in range(2)]
    column_names.extend(["x_min", "y_min", "width", "height", "label"])

    output_ml_csv = Path(output_ml_csv)
    output_dl_json = Path(output_dl_json)
    output_ml_csv.parent.mkdir(parents=True, exist_ok=True)
    output_dl_json.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(ml_rows, columns=column_names).to_csv(output_ml_csv, index=False)
    with output_dl_json.open("w", encoding="utf-8") as f:
        json.dump(dl_rows, f, indent=2)

    return len(ml_rows), len(dl_rows)


def extract_image_folder_landmarks(
    image_folder: Path,
    gesture_label: str,
    output_csv: Path,
) -> int:
    """Extract 21 (x, y, z) MediaPipe landmarks from a folder of gesture images."""
    import cv2
    import mediapipe as mp

    rows = []
    labels = []
    valid_ext = {".png", ".jpg", ".jpeg"}

    with mp.solutions.hands.Hands(
        static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5
    ) as hands:
        for image_path in sorted(Path(image_folder).iterdir()):
            if image_path.suffix.lower() not in valid_ext:
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            results = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            if not results.multi_hand_landmarks:
                continue
            for hand_landmarks in results.multi_hand_landmarks:
                coords = [
                    coord
                    for lm in hand_landmarks.landmark
                    for coord in (lm.x, lm.y, lm.z)
                ]
                rows.append(coords)
                labels.append(gesture_label)

    columns = (
        [f"x_{i}" for i in range(21)]
        + [f"y_{i}" for i in range(21)]
        + [f"z_{i}" for i in range(21)]
    )
    df = pd.DataFrame(rows, columns=columns)
    df["gesture_label"] = labels
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return len(df)


def combine_landmark_csvs(csv_paths: Iterable[Path], output_csv: Path) -> int:
    """Concatenate non-empty landmark CSVs into a single file and return row count."""
    output_resolved = Path(output_csv).resolve()
    frames = []
    for path in sorted(Path(p) for p in csv_paths):
        if path.resolve() == output_resolved:
            continue
        df = pd.read_csv(path)
        if not df.empty and df.dropna(how="all").shape[0] > 0:
            frames.append(df)

    if not frames:
        raise ValueError("No valid non-empty CSV files found to combine.")

    combined = pd.concat(frames, ignore_index=True)
    output_resolved.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_resolved, index=False)
    return len(combined)


def compute_pairwise_distances(features: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Compute pairwise 3D Euclidean distances across all 21 hand landmarks."""
    distances = []
    columns = []
    for i in range(21):
        for j in range(i + 1, 21):
            dist = np.sqrt(
                (features[f"x_{i}"] - features[f"x_{j}"]) ** 2
                + (features[f"y_{i}"] - features[f"y_{j}"]) ** 2
                + (features[f"z_{i}"] - features[f"z_{j}"]) ** 2
            )
            distances.append(dist)
            columns.append(f"dist_{i}_{j}")
    return np.column_stack(distances), columns


def preprocess_custom_landmarks(input_csv: Path, output_csv: Path) -> int:
    """Add pairwise 3D distances and MinMax-scale custom MediaPipe landmark CSVs."""
    df = pd.read_csv(input_csv).dropna()
    labels = df["gesture_label"].reset_index(drop=True)
    features = df.drop(columns=["gesture_label"]).reset_index(drop=True)

    distance_values, distance_cols = compute_pairwise_distances(features)
    distance_df = pd.DataFrame(distance_values, columns=distance_cols)

    scaler = MinMaxScaler()
    combined_df = pd.concat([features, distance_df], axis=1)
    scaled = scaler.fit_transform(combined_df)

    out_df = pd.DataFrame(scaled, columns=list(combined_df.columns))
    out_df["gesture_label"] = labels

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    return len(out_df)
