"""Legacy model configurations: TempCNN, RNN, MSResNet.

Kept for the baseline comparisons. The transformer is the production model and
lives in config_hyperparameter.py.

NOTE: these paths have not been run since seqlength moved from max_seq_length to
base_dataset.sequencelength. TempCNN uses seqlength for its convolution sizes, so
run a smoke test before relying on them.
"""


def zoo_config(model):
    if model == "tempcnn":
        return {
            "model": "tempcnn",
            "batchsize": 512,
            "kernel_size": 3,
            "hidden_dims": 128,
            "dropout": 0,
            "weight_decay": 0.00012,
            "learning_rate": 0.00018,
            "partition": 100,
            "norm_factor_features": 1e-4,
            "norm_factor_response": 10,   # None for classification; or "log10"
        }
    if model == "rnn":
        return {
            "model": "rnn",
            "batchsize": 512,
            "num_layers": 4,
            "hidden_dims": 32,
            "learning_rate": 0.010489,
            "dropout": 0,
            "weight_decay": 0.000371,
            "bidirectional": True,
            "partition": 100,
            "norm_factor_features": 1e-4,
            "norm_factor_response": 10,
        }
    if model == "msresnet":
        return {
            "model": "msresnet",
            "batchsize": 512,
            "hidden_dims": 32,
            "weight_decay": 0.000059,
            "learning_rate": 0.000657,
            "partition": 100,
            "norm_factor_features": 1e-4,
            "norm_factor_response": 10,
        }
    raise ValueError(f"unknown zoo model: {model}")


def zoo_tune(trial, model):
    if model == "tempcnn":
        return {
            "model": "tempcnn",
            "batchsize": 2 ** trial.suggest_int("batchsize", 7, 9),
            "kernel_size": trial.suggest_int("kernel_size", 3, 7, step=2),
            "hidden_dims": 2 ** trial.suggest_int("hidden_dims", 5, 8),
            "dropout": trial.suggest_float("dropout", 0, 1),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True),
            "partition": trial.suggest_int("partition", 20, 100, step=10),
            "norm_factor_features": 1e-4,
            "norm_factor_response": trial.suggest_categorical(
                "norm_factor_response", ["log10", 1e0, 1e1]),
        }
    if model == "rnn":
        return {
            "model": "rnn",
            "batchsize": 2 ** trial.suggest_int("batchsize", 7, 9),
            "dropout": trial.suggest_float("dropout", 0, 0.9, step=0.3),
            "n_layers": trial.suggest_int("n_layers", 3, 6),
            "hidden_dims": trial.suggest_int("hidden_dims", 64, 512, step=64),
            "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "bidirectional": True,
            "partition": trial.suggest_int("partition", 20, 100, step=20),
            "norm_factor_features": 1e-4,
            "norm_factor_response": trial.suggest_categorical(
                "norm_factor_response", ["log10", 1e0, 1e1]),
        }
    if model == "msresnet":
        return {
            "model": "msresnet",
            "batchsize": 2 ** trial.suggest_int("batchsize", 7, 9),
            "hidden_dims": trial.suggest_int("hidden_dims", 64, 512, step=64),
            "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "partition": trial.suggest_int("partition", 20, 100, step=20),
            "norm_factor_features": 1e-4,
            "norm_factor_response": trial.suggest_categorical(
                "norm_factor_response", ["log10", 1e0, 1e1]),
        }
    raise ValueError(f"unknown zoo model: {model}")