"""Run artifacts: metadata, manifests and the JSON files written next to a model.

Extracted from train.py, where ~260 lines of bookkeeping sat between the training
logic. Nothing here influences the model.
"""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
import shutil
import socket
import subprocess

import numpy as np
import torch

from config_hyperparameter import hyperparameter_config

SENSITIVE_KEY_PARTS = (
    "password",
    "secret",
    "token",
    "key",
    "credential",
    "access_key",
    "private",
)


def to_serializable(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): to_serializable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_serializable(val) for val in value]
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            pass
    return str(value)


def is_sensitive_key(key):
    key_str = str(key).lower()
    return any(part in key_str for part in SENSITIVE_KEY_PARTS)


def sanitize_for_logging(value, parent_key=None):
    if parent_key is not None and is_sensitive_key(parent_key):
        return "***REDACTED***"
    if isinstance(value, dict):
        return {
            str(key): sanitize_for_logging(val, parent_key=key)
            for key, val in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [sanitize_for_logging(item, parent_key=parent_key) for item in value]
    return to_serializable(value)


def write_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as file:
        json.dump(sanitize_for_logging(payload), file, indent=4, sort_keys=True)

def summarize_numeric_row(row):
    summary = {}
    for key, value in row.items():
        if key in ["epoch", "iteration", "mode"]:
            continue
        scalar = None
        if hasattr(value, "detach"):
            value = value.detach().cpu()
        if hasattr(value, "item"):
            try:
                scalar = value.item()
            except (TypeError, ValueError):
                scalar = None
        if scalar is None:
            try:
                arr = np.array(value)
                if arr.size == 1:
                    scalar = arr.reshape(-1)[0]
            except Exception:
                scalar = None
        if scalar is None:
            continue
        if isinstance(scalar, np.generic):
            scalar = scalar.item()
        if isinstance(scalar, (float, np.floating)) and (np.isnan(scalar) or np.isinf(scalar)):
            continue
        if isinstance(scalar, (int, float, np.integer, np.floating)):
            summary[key] = float(scalar)
    return summary


def get_git_metadata(project_root):
    metadata = {
        "commit": None,
        "branch": None,
        "is_dirty": None,
    }
    try:
        metadata["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            text=True,
        ).strip()
        metadata["branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=project_root,
            text=True,
        ).strip()
        metadata["is_dirty"] = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=project_root,
                text=True,
            ).strip()
        )
    except Exception:
        pass
    return metadata


def get_environment_metadata(project_root):
    environment = {
        "timestamp_utc": time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "cwd": os.getcwd(),
        "project_root": str(project_root),
        "git": get_git_metadata(project_root),
    }
    if torch.cuda.is_available():
        environment["cuda_device_name"] = torch.cuda.get_device_name(0)
    return environment


def get_model_config(args):
    model_config = {
        "model": args["model"],
        "response": args["response"],
        "nclasses": args["nclasses"],
        "input_dims": args["input_dims"],
        "seqlength": args["seqlength"],
        "hidden_dims": args["hidden_dims"],
        "dropout": args["dropout"],
    }
    if args["model"] == "rnn":
        model_config["num_layers"] = args["num_layers"]
    elif args["model"] == "tempcnn":
        model_config["kernel_size"] = args["kernel_size"]
    elif args["model"] == "transformer":
        model_config["n_layers"] = args["n_layers"]
        model_config["n_heads"] = args["n_heads"]
        model_config["pooling"] = args["pooling"]
        model_config["doy_start"] = args.get("doy_start", 0)
        model_config["pe_mode"] = args.get("pe_mode", "thermal_hybrid")
        model_config["pe_combine"] = args.get("pe_combine", "add")

    if args["response"] == "regression_hlgauss":
        model_config["n_bins"] = args["n_bins"]
        model_config["n_pad"] = args["n_pad"]
        model_config["v_min"] = args.get("v_min", 0.0)
        model_config["v_max"] = args.get("v_max", 1.0)
        model_config["decoder"] = args.get("decoder", "median")
        model_config["sigma_scale"] = args.get("sigma_scale", 1.0)

    return model_config


def get_preprocess_signature(preprocess_params):
    return {
        "time_range": preprocess_params.get("time_range"),
        "feature_order": preprocess_params.get("feature_order"),
        "interpolation": preprocess_params.get("Interpolation"),
        "interpolate_mode": preprocess_params.get("INTERPOLATE"),
        "int_day": preprocess_params.get("INT_DAY"),
        "thermal_time": preprocess_params.get("thermal_time"),
        "start_doy_month": preprocess_params.get("start_doy_month"),
        "split_method": preprocess_params.get("split_method"),
        "split_ratio": preprocess_params.get("split_ratio"),
        "column_name": preprocess_params.get("column_name"),
    }


def get_source_artifact_paths(args_train):
    project_root = Path(__file__).resolve().parents[1]
    default_entry_script_path = str((project_root / "class_main_2_train.py").resolve())
    source_paths = [
        args_train.get("entry_script_path", default_entry_script_path),
        str(Path(__file__).resolve()),
        str((project_root / "pytorch" / "utils" / "trainer.py").resolve()),
        str((project_root / "pytorch" / "utils" / "mlflow_logger.py").resolve()),
        str((project_root / "config_hyperparameter.py").resolve()),
        str((project_root / "requirements.txt").resolve()),
    ]

    unique_paths = []
    seen = set()
    for path in source_paths:
        if path and path not in seen and os.path.exists(path):
            unique_paths.append(path)
            seen.add(path)
    return unique_paths


def build_artifact_manifest(store, entries):
    manifest_entries = []
    for entry in entries:
        local_path = entry.get("path")
        if not local_path or not os.path.exists(local_path):
            continue
        file_hash = hashlib.sha256()
        with open(local_path, "rb") as file_obj:
            for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
                file_hash.update(chunk)
        manifest_entries.append(
            {
                "category": entry.get("category"),
                "artifact_path": entry.get("artifact_path"),
                "basename": os.path.basename(local_path),
                "local_path": local_path,
                "size_bytes": os.path.getsize(local_path),
                "sha256": file_hash.hexdigest(),
            }
        )
    manifest = {
        "schema_version": 1,
        "generated_at_utc": time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        "artifact_count": len(manifest_entries),
        "artifacts": manifest_entries,
    }
    manifest_path = os.path.join(store, "artifact_manifest.json")
    write_json(manifest_path, manifest)
    return manifest_path


def prepare_run_artifacts(args_train, preprocess_params, model_config,
                          preprocess_signature, mlflow_logging, trial=None):
    project_root = Path(__file__).resolve().parents[1]
    store = os.path.join(args_train['store'], args_train['model'])
    os.makedirs(store, exist_ok=True)

    hyperparameter_keys = set(hyperparameter_config(args_train['model']).keys())
    resolved_hyperparameters = {
        key: args_train.get(key)
        for key in sorted(hyperparameter_keys)
        if key in args_train
    }
    training_parameters = {
        key: args_train.get(key)
        for key in sorted(args_train.keys())
        if key not in hyperparameter_keys and key != "preprocess_params"
    }

    preprocess_source_path = f'{Path(args_train["data_root"]).parent.parent}/preprocess_settings.json'
    preprocess_settings_path = os.path.join(store, "preprocess_settings.json")
    if os.path.exists(preprocess_source_path):
        try:
            shutil.copy(preprocess_source_path, preprocess_settings_path)
        except Exception:
            print("Couldnt Copy preprocess_settings.json")
            write_json(preprocess_settings_path, preprocess_params)
    elif not os.path.exists(preprocess_settings_path):
        write_json(preprocess_settings_path, preprocess_params)

    preprocess_runtime_path = os.path.join(store, "preprocess_runtime_params.json")
    hyperparameters_path = os.path.join(store, "hyperparameters.json")
    training_parameters_path = os.path.join(store, "training_parameters.json")
    resolved_hyperparameters_path = os.path.join(store, "resolved_hyperparameters.json")
    run_context_path = os.path.join(store, "run_context.json")

    optuna_context = None
    if trial is not None:
        optuna_context = {
            "trial_number": trial.number,
            "params": trial.params,
            "distributions": {key: str(value) for key, value in trial.distributions.items()},
        }

    write_json(preprocess_runtime_path, preprocess_params)
    write_json(
        hyperparameters_path,
        {key: value for key, value in args_train.items() if key != "preprocess_params"},
    )
    write_json(training_parameters_path, training_parameters)
    write_json(resolved_hyperparameters_path, resolved_hyperparameters)
    write_json(
        run_context_path,
        {
            "training_parameters": training_parameters,
            "resolved_hyperparameters": resolved_hyperparameters,
            "preprocess_params": preprocess_params,
            "optuna_trial": optuna_context,
            "environment": get_environment_metadata(project_root),
        },
    )

    optuna_trial_path = None
    if optuna_context is not None:
        optuna_trial_path = os.path.join(store, f"optuna_trial_{trial.number:03d}.json")
        write_json(optuna_trial_path, optuna_context)

    return {
        "store": store,
        "preprocess_settings_path": preprocess_settings_path,
        "preprocess_runtime_path": preprocess_runtime_path,
        "hyperparameters_path": hyperparameters_path,
        "training_parameters_path": training_parameters_path,
        "resolved_hyperparameters_path": resolved_hyperparameters_path,
        "run_context_path": run_context_path,
        "optuna_trial_path": optuna_trial_path,
        "resolved_hyperparameters": resolved_hyperparameters,
        "training_parameters": training_parameters,
        "source_paths": get_source_artifact_paths(args_train),
        "model_config": model_config,
        "preprocess_signature": preprocess_signature,
        "mlflow_logging": mlflow_logging,
    }