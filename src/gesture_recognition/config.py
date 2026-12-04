"""Configuration loader for YAML/JSON configs and DATA_DIR environment resolution."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# src/gesture_recognition/config.py -> repo root is 2 levels up
REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(dotenv_path: Path) -> None:
    """Load key=value pairs from .env without overriding existing environment vars."""
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(REPO_ROOT / ".env")


def get_repo_root() -> Path:
    """Return the repository root path."""
    return REPO_ROOT


def get_configs_dir() -> Path:
    """Return the repository configs/ directory."""
    return REPO_ROOT / "configs"


def get_sample_data_dir() -> Path:
    """Return the repository data/sample/ directory for offline tests and smoke runs."""
    return REPO_ROOT / "data" / "sample"


def get_results_dir() -> Path:
    """Return the repository results/ directory."""
    return REPO_ROOT / "results"


def get_historical_results_dir() -> Path:
    """Return the read-only results/historical/ capstone results directory."""
    return get_results_dir() / "historical"


def get_runs_results_dir() -> Path:
    """Return the results/runs/ directory for newly generated run outputs."""
    return get_results_dir() / "runs"


def get_data_dir() -> Path:
    """Return the external dataset/archive directory configured via DATA_DIR."""
    return Path(os.environ.get("DATA_DIR", str(REPO_ROOT / "data"))).expanduser()


def get_models_dir() -> Path:
    """Return the saved model directory (defaults to ./models)."""
    raw = os.environ.get("MODELS_DIR", str(REPO_ROOT / "models"))
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def get_outputs_dir() -> Path:
    """Return the external training/evaluation artifact directory under DATA_DIR."""
    return Path(
        os.environ.get("OUTPUTS_DIR", str(get_data_dir() / "outputs"))
    ).expanduser()


@lru_cache(maxsize=8)
def load_yaml_config(filename: str) -> dict[str, Any]:
    """Load a YAML configuration file from configs/."""
    path = get_configs_dir() / filename
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=8)
def load_json_config(filename: str) -> dict[str, Any]:
    """Load a JSON configuration file from configs/."""
    path = get_configs_dir() / filename
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_models_config() -> dict[str, Any]:
    """Return parsed configs/models.yaml."""
    return load_yaml_config("models.yaml")


def load_training_config() -> dict[str, Any]:
    """Return parsed configs/training.yaml."""
    return load_yaml_config("training.yaml")


def load_gestures_config() -> dict[str, Any]:
    """Return parsed configs/gestures.json."""
    return load_json_config("gestures.json")


def load_dl_scaler_config() -> dict[str, Any]:
    """Return parsed configs/dl_scaler.json for the saved DL models."""
    return load_json_config("dl_scaler.json")


def resolve_dataset_path(filename: str, use_sample: bool = False) -> Path:
    """Locate a dataset file in data/sample/ (if use_sample) or external DATA_DIR."""
    if use_sample:
        sample_path = get_sample_data_dir() / filename
        if sample_path.is_file():
            return sample_path
        raise FileNotFoundError(f"Sample dataset '{filename}' not found at {sample_path}")

    data_dir = get_data_dir()
    candidates = [
        data_dir / filename,
        data_dir / "Project Files" / filename,
        data_dir / "datasets" / filename,
        data_dir / "data" / filename,
        data_dir / "pjtii-dataset" / filename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Dataset '{filename}' not found. Configure DATA_DIR in .env (see .env.example). "
        f"Searched: {searched}"
    )


def resolve_model_path(filename: str, include_legacy: bool = True) -> Path:
    """Locate a model or preprocessor file in MODELS_DIR or external DATA_DIR."""
    candidates = [get_models_dir() / filename]
    if include_legacy:
        data_dir = get_data_dir()
        candidates.extend(
            [
                data_dir / "models" / filename,
                data_dir / "final_models" / filename,
            ]
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Model artifact '{filename}' not found. Searched: {searched}")
