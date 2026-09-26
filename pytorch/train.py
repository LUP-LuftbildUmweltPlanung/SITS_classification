# -*- coding: utf-8 -*-
"""
Created on Tue Aug 22 20:30:26 2023

@author: benjaminstoeckigt
"""


import sys
sys.path.append("./models")

import numpy as np
import torch
import random
import time
from pathlib import Path
import glob

from pytorch.utils.describe_model import describe_model
from pytorch.models.TransformerEncoder import TransformerEncoder
from pytorch.models.multi_scale_resnet import MSResNet
from pytorch.models.TempCNN import TempCNN
from pytorch.models.rnn import RNN
from pytorch.utils.Dataset import Dataset
from pytorch.utils.trainer import Trainer, get_underlying_dataset, resolve_base_indices
from torch.utils.data.sampler import RandomSampler, SequentialSampler
from pytorch.utils.logger import Logger
from pytorch.utils.mlflow_logger import MLflowLogger
from pytorch.utils.scheduled_optimizer import ScheduledOptim
from pytorch.utils.hw_monitor import HWMonitor, squeeze_hw_info
import torch.optim as optim
import os
from config_hyperparameter import hyperparameter_config, hyperparameter_tune
import optuna
from optuna.trial import TrialState
from torch.nn.utils.rnn import pad_sequence
from pytorch.utils.augmentation import apply_augmentation, year_shifting, apply_band_gain
from pytorch.utils.hl_gauss import HLGauss
from tracking.mlflow_setup import load_mlflow_server_config, get_mlflow_logging_context
from tracking.artifacts import (write_json, summarize_numeric_row,
                                build_artifact_manifest, prepare_run_artifacts,
                                get_model_config, get_preprocess_signature)

def sanitize_response_normalization(args):
    if args.get('response') in ('classification', 'regression_hlgauss') and args.get('norm_factor_response') is not None:
        print(f"Ignoring norm_factor_response for {args['response']} targets.")
        args['norm_factor_response'] = None
    return args

def restrict_to_aois(dataset, meta_csv, keep_aois):
    """Subset a Dataset to samples from a list of AOIs (city-count ablation).

    dataset.ids are CSV paths; the file stem is the global_idx in meta.csv.
    """
    import pandas as pd
    meta = pd.read_csv(meta_csv).set_index("global_idx")
    keep = []
    for i, path in enumerate(dataset.ids):
        try:
            gid = int(os.path.splitext(os.path.basename(str(path)))[0])
        except ValueError:
            continue
        if gid in meta.index and meta.loc[gid, "aoi"] in keep_aois:
            keep.append(i)
    if not keep:
        raise ValueError(f"no samples left after restricting to AOIs: {keep_aois}")
    print(f"AOI restriction: {len(keep)} of {len(dataset.ids)} samples "
          f"from {len(keep_aois)} AOIs")
    return torch.utils.data.Subset(dataset, keep)


def split_has_samples(root_path, include_thermal=False, include_std=False):
    csv_files = glob.glob(os.path.join(root_path, "csv", "*.csv"))
    if len(csv_files) > 0:
        return True

    cache_root = os.path.join(root_path, "npy")
    required_files = ["y.npy", "ndims.npy", "sequencelengths.npy", "ids.npy", "X.pkl", "doy.pkl"]
    if include_thermal:
        required_files.append("thermal_time.pkl")
    if include_std:
        required_files.append("std.npy")
    return all(os.path.exists(os.path.join(cache_root, filename)) for filename in required_files)

def random_train_valid_split(train_dataset, partition, split_ratio):
    total_size = len(train_dataset)
    if total_size < 2:
        raise ValueError(f"Need at least 2 training samples for random train/val split, got {total_size}.")

    selected_size = int(partition * total_size / 100.0)
    selected_size = max(2, min(total_size, selected_size))
    print("selected_size=" + str(selected_size))

    remaining_size = total_size - selected_size
    if remaining_size > 0:
        selected_dataset, _ = torch.utils.data.random_split(train_dataset, [selected_size, remaining_size])
    else:
        selected_dataset = train_dataset

    print(
        f"Selected {partition}% of the dataset: {len(selected_dataset)} samples "
        f"from a total of {total_size} samples."
    )

    train_size = int(split_ratio * len(selected_dataset))
    train_size = max(1, min(len(selected_dataset) - 1, train_size))
    valid_size = len(selected_dataset) - train_size
    train_subset, valid_subset = torch.utils.data.random_split(selected_dataset, [train_size, valid_size])
    return train_subset, valid_subset




def train_init(args_train, preprocess_params):

    args_train["preprocess_params"] = preprocess_params
    args_train["time_range"] = preprocess_params["time_range"] # relevant for relative yearls doy seperation for augmentations
    args_train["workers"] = min(10, os.cpu_count() or 1)  # number of CPU workers to load the next batch
    args_train["project_name"] = preprocess_params["project_name"]
    args_train.setdefault("use_mlflow", False)
    args_train.setdefault("mlflow_tracking_uri", None)
    args_train.setdefault("mlflow_experiment", preprocess_params["project_name"])
    args_train.setdefault("mlflow_run_name", None)
    args_train.setdefault("mlflow_nested_runs", False)
    load_mlflow_server_config(args_train)
    if args_train.get("tune") and args_train.get("final_training"):
        print(
            "WARNING: 'tune=True' requires validation metrics, "
            "but 'final_training=True' disables validation. "
            "Setting 'final_training=False' for hyperparameter tuning."
        )
        args_train["final_training"] = False

    args_train["data_root"] = f'{preprocess_params["process_folder"]}/results/_SITSrefdata/{preprocess_params["project_name"]}/sepfiles/train/' # folder with CSV or cached NPY folder
    args_train["data_root_val"] = f'{preprocess_params["process_folder"]}/results/_SITSrefdata/{preprocess_params["project_name"]}/sepfiles/val/'  # folder with CSV or cached NPY folder
    args_train["store"] = f'{preprocess_params["process_folder"]}/results/_SITSModels/{preprocess_params["project_name"]}/'  # Store Model Data Path

    args_train["thermal_time"] = preprocess_params["thermal_time"]
    args_train["use_std"] = bool(preprocess_params.get("column_name_hlstd"))
    # create hw_monitor output dir if it doesn't exist
    Path(args_train['store'] + '/' + args_train['model'] + '/hw_monitor').mkdir(parents=True, exist_ok=True)
    args_train["sdb1"] = None
    args_train["split_method"] = preprocess_params["split_method"]
    args_train["split_ratio"] = preprocess_params["split_ratio"]

    hw_train_logs_file = args_train['store'] + '/' + args_train['model'] + '/hw_monitor/hw_monitor_train.csv'
    # Instantiate monitor with a 1-second delay between updates
    hwmon = HWMonitor(1,hw_train_logs_file,args_train["sdb1"])
    hwmon.start()
    hwmon.start_averaging()

    if args_train['tune'] == True:
        print("hyperparameter tuning ...")
        os.makedirs(args_train['store'] + args_train['model'] + '/optuna', exist_ok=True)
        storage_path = args_train['store'] + args_train['model'] + '/optuna/storage'
        print(storage_path)
        storage = optuna.storages.JournalStorage(optuna.storages.JournalFileStorage(storage_path))
        if args_train['response'] == 'classification':
            direction = "maximize"
        else:
            direction = "minimize"
        study_logger = MLflowLogger(
            enabled=args_train.get("use_mlflow", False),
            tracking_uri=args_train.get("mlflow_tracking_uri"),
            experiment_name=args_train.get("mlflow_experiment"),
            run_name=args_train.get("mlflow_run_name") or f"study_{args_train['study_name']}_{time.strftime('%Y%m%d_%H%M%S')}",
            tags={
                "project_name": args_train.get("project_name"),
                "model": args_train.get("model"),
                "response": args_train.get("response"),
                "split_method": args_train.get("split_method"),
                "study_name": args_train.get("study_name"),
                "run_type": "optuna_study",
            },
        )
        study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(),pruner=optuna.pruners.MedianPruner(), storage=storage,
                                    study_name=args_train['study_name'])
        try:
            study_logger.start_run(run_name=f"study_{args_train['study_name']}_{time.strftime('%Y%m%d_%H%M%S')}")
            study_logger.log_params({key: value for key, value in args_train.items() if key != "preprocess_params"})
            study_logger.log_params({"optuna_storage": storage_path})
            args_train["mlflow_nested_runs"] = args_train.get("use_mlflow", False)
            study.optimize(lambda trial: train(trial, args_train), n_trials=50)

            completed_trials = study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])
            state_counts = {}
            for trial_item in study.trials:
                state_key = trial_item.state.name.lower()
                state_counts[state_key] = state_counts.get(state_key, 0) + 1

            if not completed_trials:
                raise RuntimeError(
                    "No Optuna trials completed successfully. "
                    "Check trial errors above and verify the objective returns a numeric value."
                )

            print(f"Best value: {study.best_value} (params: {study.best_params})")
            study_logger.log_metrics({"best_value": study.best_value}, step=study.best_trial.number)
            study_logger.log_params({"best_trial_number": study.best_trial.number})
            study_logger.log_params({f"best_{key}": value for key, value in study.best_params.items()})
            best_trial_run_id = study.best_trial.user_attrs.get("mlflow_run_id")
            if best_trial_run_id:
                study_logger.log_params({"best_trial_run_id": best_trial_run_id})
                study_logger.log_params({"best_trial_model_uri": f"runs:/{best_trial_run_id}/best_model"})
            study_summary_path = os.path.join(args_train['store'], args_train['model'], 'optuna', 'study_summary.json')
            write_json(
                study_summary_path,
                {
                    "study_name": study.study_name,
                    "direction": direction,
                    "best_value": study.best_value,
                    "best_trial_number": study.best_trial.number,
                    "best_params": study.best_params,
                    "best_trial_run_id": best_trial_run_id,
                    "best_trial_model_uri": f"runs:/{best_trial_run_id}/best_model" if best_trial_run_id else None,
                    "n_trials": len(study.trials),
                    "state_counts": state_counts,
                },
            )
            study_logger.log_artifact(study_summary_path, artifact_path="optuna")
            if os.path.exists(storage_path):
                study_logger.log_artifact(storage_path, artifact_path="optuna")
            try:
                study_trials_path = os.path.join(args_train['store'], args_train['model'], 'optuna', 'study_trials.csv')
                study.trials_dataframe().to_csv(study_trials_path, index=False)
                study_logger.log_artifact(study_trials_path, artifact_path="optuna")
            except Exception as exc:
                print(f"Could not export Optuna trials dataframe: {exc}")
            study_logger.end_run(status="FINISHED")
        except Exception:
            study_logger.end_run(status="FAILED")
            raise
        finally:
            args_train["mlflow_nested_runs"] = False
    else:
        train(None, args_train,)

    hwmon.stop_averaging()
    avgs = hwmon.get_averages()
    squeezed = squeeze_hw_info(avgs)
    mean_data = {key: round(value, 1) for key, value in squeezed.items() if "mean" in key}
    print(f"Mean Values Hardware Monitoring (Training Model):\n{mean_data}\n##############################")

    hwmon.stop()

def train(trial,args_train):

    if args_train['seed'] is not None:
        print("setting random seed for cuda, numpy and random to " + str(args_train['seed']))
        os.environ['PYTHONHASHSEED'] = str(args_train['seed'])
        random.seed(args_train['seed'])
        torch.manual_seed(args_train['seed'])
        torch.cuda.manual_seed(args_train['seed'])
        np.random.seed(args_train['seed'])
        #torch.random.manual_seed(args_train['seed'])

    hw_init_logs_file = args_train['store'] + '/' + args_train['model'] + '/hw_monitor/hw_monitor_init.csv'
    # Instantiate monitor with a 0.drive_name1-second delay between updates
    hwmon_i = HWMonitor(0.1, hw_init_logs_file, args_train["sdb1"])
    hwmon_i.start()
    hwmon_i.start_averaging()

    # add the splitting part here
    if args_train["tune"] == True:
        new_args_tune = hyperparameter_tune(trial, args_train['model'])
        args_train.update(new_args_tune)
        sanitize_response_normalization(args_train)
    else:
        new_args = hyperparameter_config(args_train['model'])
        args_train.update(new_args)
        sanitize_response_normalization(args_train)
    if args_train['response'] == 'classification' and args_train.get('selection_metric') not in ('mean_f1', 'accuracy'):
        print(f"selection_metric={args_train.get('selection_metric')!r} is a regression metric - using 'mean_f1'")
        args_train['selection_metric'] = 'mean_f1'
        
    time.sleep(1)
    hwmon_i.stop_averaging()
    avgs = hwmon_i.get_averages()
    squeezed = squeeze_hw_info(avgs)
    mean_data = {key: round(value, 1) for key, value in squeezed.items() if "mean" in key}
    print(f"##################\nMean Values Hardware Monitoring (Preparing Data):\n{mean_data}\n##################")
    hwmon_i.stop()

    # load dataset
    train_dataset = prepare_dataset(args_train)
    #X, y, doy, thermal, std = train_dataset[0]
    if args_train.get("train_aois"):
        # data_root = .../_SITSrefdata/{project}/sepfiles/train/
        # meta.csv sits two levels up, same as preprocess_settings.json
        meta_csv = os.path.join(
            Path(args_train["data_root"]).parent.parent, "meta.csv")
        if not os.path.exists(meta_csv):
            raise FileNotFoundError(
                f"train_aois is set but {meta_csv} does not exist")
        train_dataset = restrict_to_aois(train_dataset, meta_csv, set(args_train["train_aois"]))

    # validation dataset is not used for final model training"
    if not args_train["final_training"] and args_train["split_method"] == "user_defined":
        if split_has_samples(args_train["data_root_val"],include_thermal=args_train['thermal_time'] is not None,include_std=bool(args_train.get("use_std"))):
            valid_dataset = prepare_dataset(args_train, split="val")
            args_train["validation_source"] = "user_defined"
        else:
            print(
                "WARNING: split_method='user_defined' but no validation samples were found in "
                f"{args_train['data_root_val']}. Falling back to random train/val split from training data."
            )
            train_dataset, valid_dataset = random_train_valid_split(
                train_dataset,
                partition=args_train['partition'],
                split_ratio=args_train['split_ratio'],
            )
            args_train["validation_source"] = "random_fallback_from_train"

    elif not args_train["final_training"] and args_train["split_method"] in ["random", "random_test", "no_split"]:
        train_dataset, valid_dataset = random_train_valid_split(
            train_dataset,
            partition=args_train['partition'],
            split_ratio=args_train['split_ratio'],
        )
        args_train["validation_source"] = "random"
    else:
        valid_dataset = None
        args_train["validation_source"] = "none"

    p = args_train['augmentation']
    plotting = args_train['augmentation_plot']
    time_range = args_train['time_range'][1]

    include_thermal = args_train['thermal_time'] is not None
    include_std = bool(args_train.get("use_std"))
    if args_train['response'] == "regression_hlgauss" and not include_std:
        raise ValueError("response='regression_hlgauss' benoetigt std-Werte (preprocess_params['column_name_hlstd'] setzen).")

    cons_w = float(args_train.get('consistency_weight', 0.0))
    cons_pert = tuple(args_train.get('consistency_perturbations', ("scaling",)))
    cons_sigma = float(args_train.get('consistency_scaling_sigma', 0.03))

    traindataloader = torch.utils.data.DataLoader(
        dataset=train_dataset, sampler=RandomSampler(train_dataset),
        batch_size=args_train['batchsize'], num_workers=args_train['workers'],
        pin_memory=torch.cuda.is_available(), persistent_workers=args_train['workers'] > 0,
        collate_fn=lambda batch: collate_fn(batch, p, plotting, time_range,
                                            include_thermal, include_std,
                                            cons_w > 0, cons_pert, cons_sigma))

    if args_train["final_training"] == True:
        validdataloader = None
    else:
        validdataloader = torch.utils.data.DataLoader(dataset=valid_dataset, sampler=SequentialSampler(valid_dataset),
                                                      batch_size=args_train['batchsize'], num_workers=args_train['workers'],
                                                      pin_memory=torch.cuda.is_available(), persistent_workers=args_train['workers'] > 0,
                                                      collate_fn=lambda batch: collate_fn_notransform(batch, include_thermal, include_std, p=0,plotting=None))

    print(f"Training Sample Size: {len(traindataloader.dataset)}")
    if validdataloader is not None:
        print(f"Validation Sample Size: {len(validdataloader.dataset)}")
    args_train["train_sample_size"] = len(traindataloader.dataset)
    args_train["valid_sample_size"] = len(validdataloader.dataset) if validdataloader is not None else 0
    args_train["has_validation_data"] = validdataloader is not None

    base_dataset = get_underlying_dataset(traindataloader)
    args_train['seqlength'] = int(base_dataset.sequencelength)
    # OPTUNA: this is the build_model_custom(trial)
    #model = getModel(args)
    #args_train['nclasses'] = traindataloader.dataset.dataset.dataset.nclasses
    #args_train['input_dims'] = traindataloader.dataset.dataset.dataset.ndims
    args_train['nclasses'] = base_dataset.nclasses
    if args_train['response'] == "regression_hlgauss":
        args_train['nclasses'] = args_train['n_bins'] + 2 * args_train['n_pad']
    args_train['input_dims'] = base_dataset.ndims
    args_train["best_model_selection_metric"] = (
        f"valid_{args_train['selection_metric']}" if validdataloader is not None
        else "final_epoch_model")
    # resolve doy_start before the model config is written
    if args_train['model'] == "transformer":
        from datetime import datetime as _dt
        tr = args_train.get('time_range')
        args_train['doy_start'] = 0
        if isinstance(tr, (list, tuple)) and len(tr) > 1:
            try:
                args_train['doy_start'] = _dt.strptime(str(tr[1]), "%m-%d").timetuple().tm_yday
            except ValueError:
                print(f"WARNING: time_range[1]={tr[1]!r} not parseable as 'MM-DD', doy_start=0")
        pe_mode = args_train.get('pe_mode', 'thermal_hybrid')
        has_raster = bool(args_train.get('thermal_time'))
        if pe_mode in ('thermal', 'thermal_hybrid') and not has_raster:
            raise ValueError(f"pe_mode='{pe_mode}' requires a thermal_time raster path")
        if pe_mode == 'calendar' and has_raster:
            print("WARNING: pe_mode='calendar' - thermal raster is extracted but unused")

    run_artifacts = prepare_run_artifacts(
        args_train, args_train.get("preprocess_params", {}),
        model_config=get_model_config(args_train),
        preprocess_signature=get_preprocess_signature(args_train.get("preprocess_params", {})),
        mlflow_logging=get_mlflow_logging_context(args_train),
        trial=trial)
    #print(f"Exemplary Sequence Length: {base_dataset.sequencelength}")
    print(f"Maximum DOY Sequence Length: {args_train['seqlength']}")
    print(f"Input Dims: {args_train['input_dims']}")
    print(f"Output units: {args_train['nclasses']} "
          f"({'bins' if args_train['response'] == 'regression_hlgauss' else 'classes/outputs'})")
    if p > 0:
        print(f"Data augmentation (strength scales with p={p}): "
              f"band gain N(0, {0.03 * p:.3f}), "
              f"day shift N(0, {7.0 * p:.1f} d), "
              f"observation drop |N(0, {0.10 * p:.2f})| - applied to every sample")
    else:
        print("Data augmentation: off (p=0)")

    print(f"Positional encoding: pe_mode='{args_train.get('pe_mode')}', "
          f"pe_combine='{args_train.get('pe_combine', 'add')}'"
          + (f"\n-> GDD path: {args_train['thermal_time']}" if include_thermal else ""))

    model = getModel(args_train)

    store = run_artifacts["store"]

    metric_columns = (["accuracy", "mean_f1", "kappa"]
                      if args_train['response'] == "classification"
                      else ["rmse", "rmse_w", "r2", "r2_w"])
    logger = Logger(columns=metric_columns, modes=["train", "valid"], rootpath=store)
    if trial is not None:
        run_name = f"{args_train.get('study_name', args_train.get('project_name', args_train['model']))}_trial_{trial.number:03d}"
    else:
        run_name = args_train.get("mlflow_run_name") or f"{args_train.get('project_name', args_train['model'])}_{args_train['model']}_{time.strftime('%Y%m%d_%H%M%S')}"
    mlflow_logger = MLflowLogger(
        enabled=args_train.get("use_mlflow", False),
        tracking_uri=args_train.get("mlflow_tracking_uri"),
        experiment_name=args_train.get("mlflow_experiment"),
        run_name=run_name,
        tags={
            "project_name": args_train.get("project_name"),
            "model": args_train.get("model"),
            "response": args_train.get("response"),
            "split_method": args_train.get("split_method"),
            "study_name": args_train.get("study_name"),
            "run_type": "optuna_trial" if trial is not None else "training",
            "trial_number": trial.number if trial is not None else None,
        },
        nested=args_train.get("mlflow_nested_runs", False),
    )
    mlflow_logger.start_run(run_name=run_name)
    if trial is not None and mlflow_logger.run_id is not None:
        try:
            trial.set_user_attr("mlflow_run_id", mlflow_logger.run_id)
        except Exception:
            pass
    mlflow_logger.log_params({key: value for key, value in args_train.items() if key != "preprocess_params"})
    mlflow_logger.log_params({
        "model_store": store,
        "train_sample_size": len(traindataloader.dataset),
        "valid_sample_size": len(validdataloader.dataset) if validdataloader is not None else 0,
        "has_validation_data": validdataloader is not None,
        "input_dims": args_train['input_dims'],
        "nclasses": args_train['nclasses'],
        "seqlength": args_train['seqlength'],
        "best_model_selection_metric": args_train["best_model_selection_metric"],
    })
    mlflow_logger.log_params({f"hp_{key}": value for key, value in run_artifacts["resolved_hyperparameters"].items()})
    if trial is not None:
        mlflow_logger.log_params({f"optuna_param_{key}": value for key, value in trial.params.items()})
        mlflow_logger.log_params({f"optuna_distribution_{key}": str(value) for key, value in trial.distributions.items()})

    mlflow_logger.log_artifact(run_artifacts["preprocess_settings_path"], artifact_path="config")
    mlflow_logger.log_artifact(run_artifacts["preprocess_runtime_path"], artifact_path="config")
    mlflow_logger.log_artifact(run_artifacts["hyperparameters_path"], artifact_path="config")
    mlflow_logger.log_artifact(run_artifacts["training_parameters_path"], artifact_path="config")
    mlflow_logger.log_artifact(run_artifacts["resolved_hyperparameters_path"], artifact_path="config")
    mlflow_logger.log_artifact(run_artifacts["run_context_path"], artifact_path="config")
    if run_artifacts["optuna_trial_path"] is not None:
        mlflow_logger.log_artifact(run_artifacts["optuna_trial_path"], artifact_path="optuna")
    for source_path in run_artifacts["source_paths"]:
        mlflow_logger.log_artifact(source_path, artifact_path="source")

    if args_train['model'] in ["transformer"]:

        describe_model(model, traindataloader, store, verbose=False)
        decay, no_decay = [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            # 1-D tensors are biases, norm weights and learned queries - no decay there
            if param.ndim <= 1 or name.endswith(".bias") or "layer_norm" in name or "pool_query" in name:
                no_decay.append(param)
            else:
                decay.append(param)

        optimizer = ScheduledOptim(
            torch.optim.Adam(
                [{"params": decay, "weight_decay": args_train["weight_decay"]},
                 {"params": no_decay, "weight_decay": 0.0}],
                betas=(0.9, 0.98), eps=1e-09, lr=0),
            model.d_model, args_train["warmup"],
            peak_lr=args_train["learning_rate"])

    elif args_train['model'] in ["rnn", "msresnet","tempcnn"]:
        optimizer = optim.Adam(
            filter(lambda x: x.requires_grad, model.parameters()),
            betas=(0.9, 0.999), eps=1e-08, weight_decay=args_train['weight_decay'], lr=args_train['learning_rate'])
    else:
        raise ValueError(args_train['model'] + "no valid model. either 'rnn', 'msresnet', 'transformer', 'tempcnn'")
    hl_gauss = None
    if args_train['response'] == "regression_hlgauss":
        hl_gauss = HLGauss(
            n_bins=args_train['n_bins'],
            n_pad=args_train['n_pad'],
            v_min=args_train.get('v_min', 0.0),
            v_max=args_train.get('v_max', 1.0),
            sigma_min=args_train['sigma_min'],
            sigma_scale=args_train.get('sigma_scale', 1.0),
            weighting=args_train.get('weighting', 'default'),
            decoder=args_train.get('decoder', 'median'),
        )
        # stratum weights from the actual training labels (Subset-aware)
        train_idx = resolve_base_indices(traindataloader.dataset)
        y_ref = base_dataset.y if train_idx is None else base_dataset.y[np.asarray(train_idx)]
        hl_gauss.set_reference(y_ref)
        print(f"HL-Gauss loss: {hl_gauss.total_bins} bins over "
              f"[{hl_gauss.v_min}, {hl_gauss.v_max}], "
              f"sigma_min={args_train['sigma_min']}, sigma_scale={hl_gauss.sigma_scale}, "
              f"weighting={hl_gauss.weighting}, "
              f"decoder={hl_gauss.decoder}"
              + (f", stratum weights={hl_gauss.ref_weights.cpu().numpy().round(3).tolist()}"
                 if hl_gauss.ref_weights is not None else ""))
    config = dict(
        epochs=args_train['epochs'],
        learning_rate=args_train['learning_rate'],
        store=store,
        checkpoint_every_n_epochs=args_train['checkpoint_every_n_epochs'],
        valid_every_n_epochs=args_train['valid_every_n_epochs'],
        logger=logger,
        optimizer=optimizer,
        response=args_train['response'],
        norm_factor_response=args_train['norm_factor_response'],
        use_class_weights=args_train['use_class_weights'],
        label_smoothing=args_train.get('label_smoothing', 0.0),
        class_weight_mode=args_train.get('class_weight_mode', 'inverse'),
        selection_metric=args_train.get('selection_metric'),
        consistency_weight=cons_w,
        hl_gauss=hl_gauss,
        checkpoint_metadata={
            "model_config": run_artifacts["model_config"],
            "preprocess_signature": run_artifacts["preprocess_signature"],
            "mlflow_logging": run_artifacts["mlflow_logging"],
            },
    )

    trainer = Trainer(trial,model,traindataloader,validdataloader, mlflow_logger=mlflow_logger, **config)

    try:
        logger = trainer.fit()
        log_df = logger.get_data()
        final_log_path = os.path.join(store, "log.csv")
        log_df.to_csv(final_log_path)
        mlflow_logger.log_artifact(final_log_path, artifact_path="logs")
        final_model_path = os.path.join(store, "final_model.pth")
        trainer.snapshot(final_model_path)
        mlflow_logger.log_artifact(final_model_path, artifact_path="models")
        mlflow_logger.log_pytorch_model(trainer.model, artifact_path="final_model")

        best_model_summary = {
            "selection_strategy": "validation_metric" if trainer.best_model_path is not None else "final_epoch_no_validation",
            "selection_metric": trainer.best_metric_name,
            "selection_mode": trainer.best_metric_mode,
            "best_epoch": trainer.best_epoch,
            "best_metric_value": trainer.best_metric_value,
            "best_stats": trainer.best_stats,
        }
        if trainer.best_model_path is not None and os.path.exists(trainer.best_model_path):
            mlflow_logger.log_artifact(trainer.best_model_path, artifact_path="models")
            trainer.model.load(trainer.best_model_path)
            mlflow_logger.log_pytorch_model(trainer.model, artifact_path="best_model")
            if trainer.best_metric_value is not None and trainer.best_metric_name is not None:
                mlflow_logger.log_metrics(
                    {
                        f"best_valid_{trainer.best_metric_name}": trainer.best_metric_value,
                        "best_epoch": trainer.best_epoch,
                    }
                )
        else:
            best_model_summary["selection_metric"] = None
            best_model_summary["selection_mode"] = None
            best_model_summary["best_epoch"] = trainer.epoch
            best_model_summary["best_metric_value"] = None

        best_model_summary_path = os.path.join(store, "best_model_summary.json")
        write_json(best_model_summary_path, best_model_summary)
        mlflow_logger.log_artifact(best_model_summary_path, artifact_path="models")

        train_rows = log_df[log_df['mode'] == 'train']
        valid_rows = log_df[log_df['mode'] == 'valid']
        if not train_rows.empty:
            final_train_row = train_rows.sort_values("epoch").iloc[-1]
            final_train_metrics = summarize_numeric_row(final_train_row)
            if final_train_metrics:
                mlflow_logger.log_metrics(
                    final_train_metrics,
                    step=int(final_train_row.get("epoch", 0)),
                    prefix="final_train",
                )
        if not valid_rows.empty:
            final_valid_row = valid_rows.sort_values("epoch").iloc[-1]
            final_valid_metrics = summarize_numeric_row(final_valid_row)
            if final_valid_metrics:
                mlflow_logger.log_metrics(
                    final_valid_metrics,
                    step=int(final_valid_row.get("epoch", 0)),
                    prefix="final_valid",
                )

            monitored_metric = trainer.best_metric_name
            best_valid_row = None
            if monitored_metric and monitored_metric in valid_rows.columns:
                metric_series = valid_rows[monitored_metric].dropna()
                if not metric_series.empty:
                    best_index = metric_series.idxmax() if trainer.best_metric_mode == "max" else metric_series.idxmin()
                    best_valid_row = valid_rows.loc[best_index]
            if best_valid_row is not None:
                best_valid_metrics = summarize_numeric_row(best_valid_row)
                if best_valid_metrics:
                    mlflow_logger.log_metrics(
                        best_valid_metrics,
                        step=int(best_valid_row.get("epoch", 0)),
                        prefix="best_valid",
                    )

        metrics_summary = {
            "final_train": summarize_numeric_row(train_rows.sort_values("epoch").iloc[-1]) if not train_rows.empty else None,
            "final_valid": summarize_numeric_row(valid_rows.sort_values("epoch").iloc[-1]) if not valid_rows.empty else None,
            "best_model_summary": best_model_summary,
        }
        metrics_summary_path = os.path.join(store, "metrics_summary.json")
        write_json(metrics_summary_path, metrics_summary)
        mlflow_logger.log_artifact(metrics_summary_path, artifact_path="logs")

        if trial is not None:
            trial_artifact_path = f"optuna/trials/trial_{trial.number:03d}"
            mlflow_logger.log_artifact(final_log_path, artifact_path=f"{trial_artifact_path}/logs")
            mlflow_logger.log_artifact(final_model_path, artifact_path=f"{trial_artifact_path}/models")
            mlflow_logger.log_artifact(best_model_summary_path, artifact_path=f"{trial_artifact_path}/models")
            mlflow_logger.log_artifact(metrics_summary_path, artifact_path=f"{trial_artifact_path}/logs")
            if trainer.best_model_path is not None and os.path.exists(trainer.best_model_path):
                mlflow_logger.log_artifact(trainer.best_model_path, artifact_path=f"{trial_artifact_path}/models")

        manifest_entries = [
            {"path": run_artifacts["preprocess_settings_path"], "artifact_path": "config", "category": "config"},
            {"path": run_artifacts["preprocess_runtime_path"], "artifact_path": "config", "category": "config"},
            {"path": run_artifacts["hyperparameters_path"], "artifact_path": "config", "category": "config"},
            {"path": run_artifacts["training_parameters_path"], "artifact_path": "config", "category": "config"},
            {"path": run_artifacts["resolved_hyperparameters_path"], "artifact_path": "config", "category": "config"},
            {"path": run_artifacts["run_context_path"], "artifact_path": "config", "category": "config"},
            {"path": final_log_path, "artifact_path": "logs", "category": "metrics"},
            {"path": final_model_path, "artifact_path": "models", "category": "model"},
            {"path": best_model_summary_path, "artifact_path": "models", "category": "model"},
            {"path": metrics_summary_path, "artifact_path": "logs", "category": "metrics"},
        ]
        if run_artifacts["optuna_trial_path"] is not None:
            manifest_entries.append(
                {"path": run_artifacts["optuna_trial_path"], "artifact_path": "optuna", "category": "optuna"}
            )
        if trainer.best_model_path is not None and os.path.exists(trainer.best_model_path):
            manifest_entries.append(
                {"path": trainer.best_model_path, "artifact_path": "models", "category": "model"}
            )
        for source_path in run_artifacts["source_paths"]:
            manifest_entries.append(
                {"path": source_path, "artifact_path": "source", "category": "source"}
            )
        artifact_manifest_path = build_artifact_manifest(store, manifest_entries)
        mlflow_logger.log_artifact(artifact_manifest_path, artifact_path="meta")

        mlflow_logger.end_run(status="FINISHED")
    except Exception:
        mlflow_logger.end_run(status="FAILED")
        raise

    all_metrics = logger.get_data()
    metric_name = args_train['selection_metric']
    metric_mode = 'max' if metric_name in ('r2', 'r2_w', 'accuracy', 'mean_f1') else 'min'

    objective_value = None
    objective_source = None
    preferred_modes = ['valid', 'train'] if not args_train["final_training"] else ['train']
    if trial is not None and 'train' not in preferred_modes:
        preferred_modes.append('train')

    for mode in preferred_modes:
        mode_metrics = all_metrics[all_metrics['mode'] == mode]
        if mode_metrics.empty or metric_name not in mode_metrics.columns:
            continue
        metric_series = mode_metrics[metric_name].dropna()
        if metric_series.empty:
            continue
        if metric_mode == 'max':
            objective_value = float(metric_series.max())
        else:
            objective_value = float(metric_series.min())
        objective_source = mode
        break

    if trial is not None:
        if objective_value is None:
            raise ValueError(
                f"Could not derive Optuna objective metric '{metric_name}' from logged metrics."
            )
        try:
            trial.set_user_attr("objective_metric", metric_name)
            trial.set_user_attr("objective_mode", metric_mode)
            trial.set_user_attr("objective_source", objective_source)
            trial.set_user_attr("objective_value", float(objective_value))
        except Exception:
            pass
        if objective_source != 'valid':
            print(
                f"Optuna objective fallback: using {objective_source} '{metric_name}' "
                "because validation metrics were unavailable."
            )
        return objective_value

    if not args_train["final_training"] and objective_value is not None:
        return objective_value

def getModel(args):

    if args['model'] == "rnn":
        model = RNN(input_dim=args['input_dims'], nclasses=args['nclasses'], hidden_dims=args["hidden_dims"],
                              num_rnn_layers=args["num_layers"], dropout=args["dropout"], bidirectional=True, response = args['response'])
    elif args['model'] == "msresnet":
        model = MSResNet(input_channel=args['input_dims'], layers=[1, 1, 1, 1], num_classes=args['nclasses'], hidden_dims=args["hidden_dims"], response = args['response'])

    elif args['model'] == "tempcnn":
        model = TempCNN(input_dim=args['input_dims'], nclasses=args['nclasses'], sequence_length=args['seqlength'], hidden_dims = args["hidden_dims"], dropout=args["dropout"], kernel_size = args['kernel_size'], response = args['response'])

    elif args['model'] == "transformer":
        doy_start = args['doy_start']
        len_max_seq = args['seqlength']
        d_inner = args["hidden_dims"]*4
        model = TransformerEncoder(in_channels=args['input_dims'], len_max_seq=len_max_seq,
            d_word_vec=args["hidden_dims"], d_model=args["hidden_dims"], d_inner=d_inner,
            n_layers=args["n_layers"], n_head=args['n_heads'],
            d_k=args["hidden_dims"]//args['n_heads'], d_v=args["hidden_dims"]//args['n_heads'],
            dropout=args["dropout"], nclasses=args['nclasses'], response=args['response'],
            pooling=args["pooling"], doy_start=doy_start, pe_mode=args["pe_mode"], pe_combine=args.get("pe_combine", "add"))
    else:
        raise ValueError(f"unknown model: {args['model']!r} (rnn, msresnet, tempcnn, transformer)")

    if torch.cuda.is_available():
        model = model.cuda()

    pytorch_total_params = sum(p.numel() for p in model.parameters())
    print("initialized {} model ({} parameters)".format(args['model'], pytorch_total_params))

    return model

def prepare_dataset(args, split=None):
    assert args['response'] in ["regression_sigmoid", "regression", "regression_relu", "classification", "regression_hlgauss"]

    if args['response'].startswith("regression"):
        args['classes_lst'] = [0]
    #ImbalancedDatasetSampler

    if split is None:
        ref_dataset = Dataset(root=args['data_root'], classes=args['classes_lst'], seed=args['seed'], response=args['response'],
                              norm=args['norm_factor_features'], norm_response=args['norm_factor_response'], thermal=args["thermal_time"], std=args.get("use_std"), pe_mode=args.get("pe_mode", "thermal_hybrid"))
    else:
        ref_dataset = Dataset(root=args['data_root_val'], classes=args['classes_lst'], seed=args['seed'], response=args['response'],
                              norm=args['norm_factor_features'], norm_response=args['norm_factor_response'], thermal=args["thermal_time"], std=args.get("use_std"), pe_mode=args.get("pe_mode", "thermal_hybrid"))

    return ref_dataset

def _split_views(X_list, doy_list, thermal_list, include_thermal):
    """Split each sample into two disjoint views that both span the full period.

    Every timestep is randomly assigned to view A or view B. No timestep appears
    in both views, but both cover the same temporal range.
    """
    Xa, Xb, doya, doyb, tha, thb = [], [], [], [], [], []

    for i, (X, doy) in enumerate(zip(X_list, doy_list)):
        T = X.size(0)
        if T < 2:
            # degenerate: single observation goes into both views
            idx_a = idx_b = torch.arange(T)
        else:
            sel = torch.rand(T) < 0.5
            if bool(sel.all()) or bool((~sel).all()):
                # fall back to strict alternation if the coin flip degenerated
                sel = torch.arange(T) % 2 == 0
            idx_a = torch.nonzero(sel, as_tuple=True)[0]
            idx_b = torch.nonzero(~sel, as_tuple=True)[0]

        Xa.append(X[idx_a]);     Xb.append(X[idx_b])
        doya.append(doy[idx_a]); doyb.append(doy[idx_b])
        if include_thermal:
            th = thermal_list[i]
            tha.append(th[idx_a]); thb.append(th[idx_b])
        else:
            tha.append(None); thb.append(None)

    return [Xa, doya, tha], [Xb, doyb, thb]


def _perturb_view(view, perturbations, time_range, sigma):
    """Apply per-view perturbations in place.

    """
    X_list, doy_list, th_list = view

    for i in range(len(X_list)):
        if "scaling" in perturbations:
            # per-band gain per view and sample, mimicking calibration offsets
            X_list[i] = apply_band_gain(X_list[i], sigma=sigma)

        if "shift" in perturbations:
            if th_list[i] is None:
                doy_list[i] = year_shifting(doy_list[i], time_range, shift_range=16)
            else:
                doy_list[i], th_list[i] = year_shifting(
                    doy_list[i], time_range, shift_range=16, thermal=th_list[i])

    return view


def _pad_view(view, include_thermal):
    """Pad one view and build its mask."""
    X_list, doy_list, th_list = view
    X_pad = pad_sequence(X_list, batch_first=True, padding_value=0)
    doy_pad = pad_sequence(doy_list, batch_first=True, padding_value=0)
    th_pad = pad_sequence(th_list, batch_first=True, padding_value=0) if include_thermal else None

    lengths = torch.tensor([x.size(0) for x in X_list], dtype=torch.long)
    mask = torch.arange(X_pad.size(1))[None, :] < lengths[:, None]
    return X_pad, doy_pad, th_pad, mask


def collate_fn(batch, p, plotting, time_range, include_thermal, include_std,
               consistency=False, perturbations=("sampling",), scaling_sigma=0.03):

    X_batch, y_batch, doy_batch, thermal_batch, std_batch = zip(*batch)
    thermal_batch_augmented = []
    X_batch_augmented = []
    doy_batch_augmented = []
    # separate stream for the consistency views: same perturbations, but without
    # dropping observations - the disjoint split already halves the series, and
    # dropping on top would leave ~35 % of the original timesteps
    X_batch_views, doy_batch_views, thermal_batch_views = [], [], []

    for X, doy, thermal in zip(X_batch, doy_batch, thermal_batch):
        X_aug, doy_aug, thermal_aug = apply_augmentation(X, doy, thermal, p, plotting, time_range)
        if include_thermal:
            thermal_batch_augmented.append(thermal_aug)
        X_batch_augmented.append(X_aug)
        doy_batch_augmented.append(doy_aug)

        if consistency:
            X_v, doy_v, th_v = apply_augmentation(X, doy, thermal, p, None, time_range,
                                                  drop_observations=False)
            X_batch_views.append(X_v)
            doy_batch_views.append(doy_v)
            if include_thermal:
                thermal_batch_views.append(th_v)

    X_padded = pad_sequence(X_batch_augmented, batch_first=True, padding_value=0)
    doy_padded = pad_sequence(doy_batch_augmented, batch_first=True, padding_value=0)
    y_padded = torch.stack(y_batch)

    thermal_padded = pad_sequence(thermal_batch_augmented, batch_first=True, padding_value=0) if include_thermal else None
    std_stacked = torch.stack(std_batch) if include_std else None

    # padding mask: length of real timeseries still known before fusion
    lengths = torch.tensor([x.size(0) for x in X_batch_augmented], dtype=torch.long)
    if int(lengths.min()) < 1:
        raise ValueError("Sample mit 0 Zeitschritten im Batch - pruefe remove_data_entries.")
    mask = torch.arange(X_padded.size(1))[None, :] < lengths[:, None]   # B x T, True = echt

    views = None
    if consistency:
        view_a, view_b = _split_views(X_batch_views, doy_batch_views,
                                      thermal_batch_views, include_thermal)
        view_a = _perturb_view(view_a, perturbations, time_range, scaling_sigma)
        view_b = _perturb_view(view_b, perturbations, time_range, scaling_sigma)
        views = (_pad_view(view_a, include_thermal),
                 _pad_view(view_b, include_thermal))

    return X_padded, y_padded, doy_padded, thermal_padded, std_stacked, mask, views

def collate_fn_notransform(batch, include_thermal, include_std, p, plotting):

    X_batch, y_batch, doy_batch, thermal_batch, std_batch = zip(*batch)

    X_padded = pad_sequence(X_batch, batch_first=True, padding_value=0)
    doy_padded = pad_sequence(doy_batch, batch_first=True, padding_value=0)
    y_padded = torch.stack(y_batch)

    thermal_padded = pad_sequence(thermal_batch, batch_first=True, padding_value=0) if include_thermal else None
    std_stacked = torch.stack(std_batch) if include_std else None

    # padding mask: length of real timeseries still known before fusion
    lengths = torch.tensor([x.size(0) for x in X_batch], dtype=torch.long)
    if int(lengths.min()) < 1:
        raise ValueError("Sample mit 0 Zeitschritten im Validierungsbatch.")
    mask = torch.arange(X_padded.size(1))[None, :] < lengths[:, None]

    return X_padded, y_padded, doy_padded, thermal_padded, std_stacked, mask, None
