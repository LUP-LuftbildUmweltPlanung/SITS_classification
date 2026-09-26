from config_zoo import zoo_config, zoo_tune

ZOO_MODELS = ("tempcnn", "rnn", "msresnet")


def _transformer_static():
    """Everything the tuner does NOT search.

    Shared by both paths so the study optimises the same configuration that is
    used in production. 
    """
    return {
        "model": "transformer",
        "pooling": "attention",             # "max" | "mean" | "attention". How the time axis collapses to one vector.
        "warmup": 600,                      # steps until the learning rate peaks, then decay with step^-0.5; the peak is set by learning_rate
        "selection_metric": "rmse_w",         # validation metric picks best_model.pth
                                            # regression: "rmse" | "rmse_w" | "r2" | "r2_w"
                                            # classification: "mean_f1" | "accuracy"
        "partition": 100,                   # Percentage of the training set actually used
        "norm_factor_features": 1e-4,       # Reflectance scaling. FORCE delivers int16 (0...10000), the model sees ~0..1
        "norm_factor_response": None,       # forced to None for hlgauss/classification. Target scaling, only relevant for plain regression
        "pe_mode": "thermal_hybrid",               # 'thermal'        abs = cumulative GDD, cyc = GDD with yearly reset
                                            # 'calendar'       abs = day of window, cyc = day of year
                                            # 'thermal_hybrid' abs = day of window, cyc = cumulative GDD
        "pe_combine": "concat",             # 'add' (legacy) | 'concat' gives each time axis d_model/2 dims and keeps them separable
        "use_class_weights": "train",       # None | 'train' | 'valid'; classification only
        "class_weight_mode": "sqrt",        # classification only: 'inverse' (1/count, legacy) | 'sqrt' (1/sqrt(count), softened -
                                            # rare classes stay visible without single noisy samples dominating the gradient)
        "label_smoothing": 0.1,             # classification only. 0 = plain NLL. Caps the loss a single (possibly mislabeled)
                                            # sample can produce - cheap noise robustness
        "augmentation": 1,                  # 0 = off, Scales all three augmentations jointly: band gain N(0, 0.03*p),
                                            # day shift N(0, 7*p days), observation drop |N(0, 0.10*p)
        "valid_every_n_epochs": 2,          # skip validation epochs to save time
        "checkpoint_every_n_epochs": 20,    # crash insurance only 
        # --- HL-Gauss, response="regression_hlgauss" ---
        "n_bins": 50,                       # Bins across [v_min, v_max]. Bin width = (v_max-v_min)/n_bins
        "n_pad": 10,                        # Bins added beyond each end, e.g. [-0.2, 1.2] here
        "sigma_min": 0.02,                  # std below this is raised to it, ~ one bin width, as the literature suggests
        "sigma_scale": 0.5,                 # factor on the reference sigma before sigma_min. The std column is the
                                            # label spread over the 3x3 neighbourhood (+-10 m), the actual displacement
                                            # between reference and S2 grid is ~5 m        
        "v_min": 0.0,                       # Target range. Everything else (clipping thresholds, bin geometry) is
        "v_max": 1.0,                       # expressed relative to this span
        "weighting": "extremes",            # Loss sample weights, derived once from the training labels:
                                            #   "default"  none - loss weighted like the unweighted RMSE used for selection
                                            #   "inverse"  1/sqrt(bin count) over coarse bins - continuous, long-tailed targets (height)
                                            #   "extremes" strata {0}, {1}, (0,1) each carry 1/3 of the loss - targets with
                                            #              point masses at both bounds (cover). Aborts if a stratum is < 1 %
        "decoder": "median",                # bin distribution -> scalar: "median" | "mean" | "mode". Used for the training/
                                            # validation metrics (model selection) AND inference, stored in the checkpoint.
                                            # The consistency loss always uses the mean (only fully differentiable decoder).
        # --- Consistency Loss Implementation ---
        "consistency_weight": 0,
                                            # Multiplier on the consistency term: two disjoint views of the same
                                            # series must give the same prediction (e.g. MSE between them), ramped in
                                            # over warmup. 0 = off.
                                            # The right value depends on the size of that MSE, i.e. on what is compared:
                                            #   regression_hlgauss, regression_sigmoid   10   (values in [0,1])
                                            #   regression, regression_relu              10 / target_range^2  
                                            #   classification                           10 * nclasses        
                                            # Sanity checks in log.csv: loss_cons should settle at a plateau after
                                            # the ramp, not crash by orders of magnitude, and frac_low/frac_high
                                            # must not fall to 0 - both mean the weight is too high and the model
                                            # collapses toward the mean. As a rule of thumb, weight*loss_cons should
                                            # end up around 5-20 % of loss_kl (hlgauss) or loss (other responses).
                                            # TESTED WITH 50, no INREASE IN VALIDATION ACCURACY FOR HOLDOUT Potsdam TRAIN Berlin --> DISABLE for now
        "consistency_perturbations": ["scaling"], # ["shift", "scaling"]
                                            # the disjoint split in collate_fn is always
                                            # applied and is not listed here. "shift" is
                                            # deliberately omitted: enforcing phase
                                            # invariance through the loss would do the
                                            # thermal encodings job 
        "consistency_scaling_sigma": 0.03,  # Standard deviation of the per-band gain
    }


def hyperparameter_config(model):
    if model in ZOO_MODELS:
        return zoo_config(model)
    if model != "transformer":
        raise ValueError(f"unknown model: {model}")
    return {
        **_transformer_static(),
        "batchsize": 512,
        "hidden_dims": 128,
        "n_heads": 4,
        "n_layers": 3,
        "dropout": 0.1,
        "weight_decay": 1.2e-4,
        "learning_rate": None,   # peak of the Noam schedule, reached at step == warmup.
                                   # None falls back to the plain formula
                                   # (d_model^-0.5 * warmup^-0.5 = 3.6e-3 here).
    }


def hyperparameter_tune(trial, model):
    if model in ZOO_MODELS:
        return zoo_tune(trial, model)
    if model != "transformer":
        raise ValueError(f"unknown model: {model}")
    return {
        **_transformer_static(),
        "batchsize": 2 ** trial.suggest_int("batchsize", 7, 9),
        "hidden_dims": 2 ** trial.suggest_int("hidden_dims", 6, 8),
        "n_heads": trial.suggest_categorical("n_heads", [2, 4, 8]),
        "n_layers": trial.suggest_int("n_layers", 2, 5),
        "dropout": trial.suggest_categorical("dropout", [0, 0.1, 0.2]),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 5e-3, log=True),
    }