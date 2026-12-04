"""Hand gesture recognition package for training, evaluation, and real-time inference."""

from gesture_recognition.config import (
    get_configs_dir,
    get_data_dir,
    get_historical_results_dir,
    get_models_dir,
    get_outputs_dir,
    get_repo_root,
    get_results_dir,
    get_runs_results_dir,
    get_sample_data_dir,
    load_dl_scaler_config,
    load_gestures_config,
    load_models_config,
    load_training_config,
    resolve_dataset_path,
    resolve_model_path,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "get_configs_dir",
    "get_data_dir",
    "get_historical_results_dir",
    "get_models_dir",
    "get_outputs_dir",
    "get_repo_root",
    "get_results_dir",
    "get_runs_results_dir",
    "get_sample_data_dir",
    "load_dl_scaler_config",
    "load_gestures_config",
    "load_models_config",
    "load_training_config",
    "resolve_dataset_path",
    "resolve_model_path",
]
