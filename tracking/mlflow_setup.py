"""MLflow server configuration and logging context.

Extracted from train.py. Reads mlflow_config.py if present; that file holds
credentials and must not be committed.
"""

import os
from urllib.parse import urlparse

def load_mlflow_server_config(args_train):
    if not args_train.get("use_mlflow", False):
        return

    try:
        import mlflow_config as mlflow_server_config
    except ImportError:
        mlflow_server_config = None

    tracking_uri = getattr(mlflow_server_config, "MLFLOW_TRACKING_URI", None)
    if tracking_uri is None:
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")

    # use_mlflow=True without a usable target must fail here, loudly. MLflow itself
    # would silently treat any schemeless string ("...", "//path") as a local
    # directory and create it in the working directory.
    parsed = urlparse(tracking_uri) if tracking_uri else None
    if not tracking_uri or not parsed.scheme:
        raise RuntimeError(
            f"use_mlflow=True, but MLFLOW_TRACKING_URI is not set or invalid "
            f"(got: {tracking_uri!r}). Expected e.g. 'http://server:5000' or "
            f"'file:///drive_mount/HL_loss_dev/mlruns'. Set it in mlflow_config.py or "
            f"as environment variable, or set use_mlflow=False.")
    if parsed.scheme == "file" and not os.path.isdir(parsed.path):
        raise RuntimeError(
            f"use_mlflow=True, but the MLflow tracking directory does not exist: "
            f"{parsed.path}. Create it or fix MLFLOW_TRACKING_URI.")
    args_train["mlflow_tracking_uri"] = tracking_uri

    config_experiment = getattr(mlflow_server_config, "MLFLOW_EXPERIMENT_NAME", None)
    if config_experiment:
        args_train["mlflow_experiment"] = config_experiment

    config_run_name = getattr(mlflow_server_config, "MLFLOW_RUN_NAME", None)
    if config_run_name and not args_train.get("mlflow_run_name"):
        args_train["mlflow_run_name"] = config_run_name

    print(f"Using MLflow tracking URI from mlflow_config.py: {args_train.get('mlflow_tracking_uri')}")


def get_mlflow_logging_context(args_train):
    return {
        "use_mlflow": args_train.get("use_mlflow", False),
        "tracking_uri": args_train.get("mlflow_tracking_uri"),
        "experiment_name": args_train.get("mlflow_experiment"),
        "run_name": args_train.get("mlflow_run_name"),
    }