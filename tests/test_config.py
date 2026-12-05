"""Tests for configuration loading, historical artifacts, and notebook preservation."""

import hashlib
import shutil
import subprocess
from pathlib import Path

from gesture_recognition.config import (
    get_historical_results_dir,
    get_models_dir,
    get_repo_root,
    get_runs_results_dir,
    load_dl_scaler_config,
    load_gestures_config,
    load_models_config,
    load_training_config,
    resolve_dataset_path,
    resolve_model_path,
)


def test_configs_load_expected_keys() -> None:
    gestures = load_gestures_config()
    assert gestures["num_classes"] == 34
    assert len(gestures["classes"]) == 34

    models_cfg = load_models_config()
    assert set(models_cfg["production_models"].keys()) == {
        "lstm_2",
        "vit",
        "cnn_lstm_2",
        "cnn_transformer_2",
    }

    training_cfg = load_training_config()
    assert training_cfg["training"]["epochs"] == 50
    assert training_cfg["training"]["batch_size"] == 32
    assert training_cfg["split"]["test_size"] == 0.2

    dl_scaler_cfg = load_dl_scaler_config()
    assert dl_scaler_cfg["n_samples_seen"] == 15607620
    assert len(dl_scaler_cfg["mean"]) == 2
    assert len(dl_scaler_cfg["scale"]) == 2
    assert dl_scaler_cfg["provenance"]["dataset_filename"] == "hagrid_dl_dataset.json"


def test_synthetic_samples_and_production_models_resolve() -> None:
    sample_dl = resolve_dataset_path("sample_dl.json", use_sample=True)
    sample_ml = resolve_dataset_path("sample_ml.csv", use_sample=True)
    sample_bad = resolve_dataset_path("sample_invalid_dl.json", use_sample=True)
    assert sample_dl.is_file()
    assert sample_ml.is_file()
    assert sample_bad.is_file()

    assert get_models_dir().is_dir()
    for key, spec in load_models_config()["production_models"].items():
        path = resolve_model_path(spec["filename"], include_legacy=False)
        assert path.is_file(), f"Missing production model for {key}: {path}"

    assert Path(resolve_model_path("label_encoder.pkl", include_legacy=False)).is_file()
    assert Path(resolve_model_path("scaler.pkl", include_legacy=False)).is_file()
    assert get_historical_results_dir().is_dir()
    assert get_runs_results_dir().is_dir()


ORIGINAL_NOTEBOOK_COMMIT = "20f11b4a01bc0d0e24eff2d6aa3966307affa0ee"
ORIGINAL_NOTEBOOK_BLOB_SHA1 = "45969a3ac3d199c5eec0e61b1829b0db9c7ccd7c"


def test_original_notebook_preserved_verbatim_from_head() -> None:
    repo = get_repo_root()
    nb_path = repo / "notebooks" / "original_training_eval.ipynb"
    assert nb_path.is_file()

    # Git stores blobs with LF line endings, whereas Windows checkouts may use CRLF.
    normalized = nb_path.read_bytes().replace(b"\r\n", b"\n")
    blob_header = f"blob {len(normalized)}\0".encode("ascii")
    disk_sha1 = hashlib.sha1(blob_header + normalized).hexdigest()
    assert disk_sha1 == ORIGINAL_NOTEBOOK_BLOB_SHA1

    if (repo / ".git").exists() and shutil.which("git"):
        historical_hash = subprocess.check_output(
            [
                "git",
                "-C",
                str(repo),
                "rev-parse",
                f"{ORIGINAL_NOTEBOOK_COMMIT}:training_eval.ipynb",
            ],
            text=True,
        ).strip()
        assert historical_hash == ORIGINAL_NOTEBOOK_BLOB_SHA1
