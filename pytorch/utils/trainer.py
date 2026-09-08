import torch
from pytorch.utils.classmetric import ClassMetric, RegressionMetric, regression_metrics
from pytorch.utils.printer import Printer
import os
import numpy as np
import torch.nn.functional as F
from pytorch.utils.scheduled_optimizer import ScheduledOptim
from tqdm import tqdm
import optuna


import sys
sys.path.append("../models")
sys.path.append("../models/transformer")
sys.path.append("../models/transformer/TransformerEncoder")
sys.path.append("models")
sys.path.append("..")

def get_underlying_dataset(dataloader):
    ds = dataloader.dataset
    while hasattr(ds, "dataset"):
        ds = ds.dataset
    return ds

def resolve_base_indices(ds):
    """Map a possibly nested Subset back to indices into the base dataset."""
    if not isinstance(ds, torch.utils.data.Subset):
        return None
    inner = resolve_base_indices(ds.dataset)
    if inner is None:
        return list(ds.indices)
    return [inner[i] for i in ds.indices]

class Trainer():

    def __init__(self,
                 trial,
                 model,
                 traindataloader,
                 validdataloader,
                 epochs=4,
                 learning_rate=0.1,
                 store="/tmp",
                 valid_every_n_epochs=1,
                 checkpoint_every_n_epochs=5,
                 optimizer=None,
                 logger=None,
                 response = None,
                 norm_factor_response = None,
                 use_class_weights = None,
                 hl_gauss = None,
                 mlflow_logger = None,
                 checkpoint_metadata = None,
                 selection_metric=None,
                 consistency_weight=0.0,
                 label_smoothing=0.0,
                 class_weight_mode="inverse",
                 **kwargs):

        self.consistency_weight = float(consistency_weight)
        self.label_smoothing = float(label_smoothing)
        self.class_weight_mode = class_weight_mode
        self.norm_factor_response = norm_factor_response
        self.response = response
        self.use_class_weights = use_class_weights
        self.selection_metric = selection_metric
        self.hl_gauss = hl_gauss
        # value range for the metric edges (frac_low / frac_high, strata)
        if hl_gauss is not None:
            self.metric_v_min = float(hl_gauss.v_min)
            self.metric_v_max = float(hl_gauss.v_max)
        else:
            self.metric_v_min = 0.0
            self.metric_v_max = 1.0
        if self.hl_gauss is not None and torch.cuda.is_available():
            self.hl_gauss.to("cuda")
        self.mlflow_logger = mlflow_logger
        self.checkpoint_metadata = checkpoint_metadata or {}
        self.epochs = epochs
        self.batch_size = traindataloader.batch_size
        self.traindataloader = traindataloader
        self.validdataloader = validdataloader
        base_dataset = get_underlying_dataset(traindataloader)
        self.nclasses = base_dataset.nclasses
        self.ndims = base_dataset.ndims
        self.sequencelength = base_dataset.sequencelength
        self.store = store
        self.valid_every_n_epochs = valid_every_n_epochs
        self.logger = logger
        self.model = model
        self.checkpoint_every_n_epochs = checkpoint_every_n_epochs
        self.early_stopping_smooth_period = 5
        self.early_stopping_patience = 10
        self.not_improved_epochs=0
        self.trial = trial
        self.best_metric_name = self._get_monitored_metric_name() if self.validdataloader is not None else None
        self.best_metric_mode = "max" if self.best_metric_name in ("accuracy", "mean_f1", "r2", "r2_w") else "min"
        self.best_metric_value = None
        self.best_epoch = None
        self.best_stats = None
        self.best_model_path = self.get_best_model_name() if self.validdataloader is not None else None
        self.valid_ids = None
        if self.validdataloader is not None:
            base = get_underlying_dataset(self.validdataloader)
            idx = resolve_base_indices(self.validdataloader.dataset)
            ids = np.asarray(base.ids)
            self.valid_ids = ids if idx is None else ids[np.asarray(idx)]

        if optimizer is None:
            self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        else:
            self.optimizer = optimizer

        #self.optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

        self.resumed_run = False

        self.epoch = 0
        # plain multiplier on the consistency term, ramped in over warmup - see train_epoch
        self.consistency_weight = float(consistency_weight)

        if self.response == "classification" and self.use_class_weights is not None:
            self.class_weights = self._compute_class_weights()
        else:
            self.class_weights = None


    def _predict_scalar(self, inputs, doy, thermal, mask):
        """Forward pass returning the scalar prediction (for the consistency loss)."""
        logits, _, _, _ = self.model.forward(inputs.transpose(1, 2), doy, thermal, mask)
        if self.response == "regression_hlgauss":
            # deliberately NOT hl_gauss.decode(): the consistency term needs a gradient
            # through the decoder, and the mean is the only fully differentiable one
            return self.hl_gauss.expectation(logits)
        if self.response == "classification":
            # compare predicted distributions, not raw logits: logits are shift-invariant
            # under softmax and their scale grows during training, so MSE on them
            # penalises meaningless differences with a drifting effective weight
            return F.softmax(logits, dim=1)
        return logits.squeeze(1)

    def _compute_class_weights(self):
        base_dataset = get_underlying_dataset(self.traindataloader)

        idx = resolve_base_indices(self.traindataloader.dataset)
        labels = base_dataset.y if idx is None else base_dataset.y[np.asarray(idx)]

        class_counts = np.bincount(labels.astype(int), minlength=self.nclasses).astype(float)

        # classes without samples assigned 0
        weights = np.zeros(self.nclasses)
        present = class_counts > 0
        if self.class_weight_mode == "sqrt":
            weights[present] = 1.0 / np.sqrt(class_counts[present])   # softened: rare classes stay visible
        else:                                                          # without single samples dominating
            weights[present] = 1.0 / class_counts[present]

        # normalize over valid classes
        weights[present] = weights[present] / weights[present].sum() * present.sum()
        print(f"class distribution: {class_counts}")
        print(f"class weights:   {weights.round(3)}")

        weights_tensor = torch.FloatTensor(weights)
        if torch.cuda.is_available():
            weights_tensor = weights_tensor.cuda()

        return weights_tensor

    def _classification_loss(self, logprobabilities, targets, weighted):
        """NLL with label smoothing on log-probs (the model already applies log_softmax,
        so F.cross_entropy(label_smoothing=...) would softmax twice). Matches
        F.cross_entropy(logits, y, weight=w, label_smoothing=eps) to float precision."""
        w = self.class_weights if weighted else None
        eps = self.label_smoothing
        if eps == 0.0:
            return F.nll_loss(logprobabilities, targets, weight=w)
        nll = -logprobabilities.gather(1, targets.unsqueeze(1)).squeeze(1)     # -log p[y]
        if w is None:
            smooth = -logprobabilities.mean(dim=1)                             # -1/K sum_j log p[j]
            return ((1.0 - eps) * nll + eps * smooth).mean()
        smooth = -(logprobabilities * w).mean(dim=1)                           # per-class weighted
        per_sample = (1.0 - eps) * w[targets] * nll + eps * smooth
        return per_sample.sum() / w[targets].sum().clamp_min(1e-12)

    def _get_monitored_metric_name(self):
        allowed = (("mean_f1", "accuracy") if self.response == "classification"
                   else ("rmse", "rmse_w", "r2", "r2_w"))
        if self.selection_metric not in allowed:
            raise ValueError(
                f"selection_metric='{self.selection_metric}' is not valid for "
                f"response='{self.response}'. Allowed: {allowed}")
        return self.selection_metric

    def _is_better_metric(self, metric_value):
        if metric_value is None:
            return False
        if self.best_metric_value is None:
            return True
        if self.best_metric_mode == "max":
            return metric_value > self.best_metric_value
        return metric_value < self.best_metric_value

    def _update_best_model(self, stats):
        if self.validdataloader is None:
            return

        metric_value = stats.get(self.best_metric_name)
        if metric_value is None or not self._is_better_metric(metric_value):
            return

        self.best_metric_value = float(metric_value)
        self.best_epoch = self.epoch
        self.best_stats = {}
        for key, value in stats.items():
            if key in ["targets", "inputs"]:
                continue
            if hasattr(value, "detach") and hasattr(value, "item"):
                self.best_stats[key] = float(value.detach().cpu().item())
            elif isinstance(value, (int, float, np.integer, np.floating)):
                self.best_stats[key] = float(value)
            else:
                self.best_stats[key] = value

        last_valid = getattr(self, "_last_valid", None)
        if last_valid is not None and self.valid_ids is not None:
            y_true, y_pred = last_valid
            if len(self.valid_ids) == len(y_true):
                import pandas as pd
                gid = [os.path.splitext(os.path.basename(str(p)))[0] for p in self.valid_ids]
                pd.DataFrame({"global_idx": gid, "y_true": y_true, "y_pred": y_pred}).to_csv(
                    os.path.join(self.store, "valid_predictions_best.csv"), index=False)
            else:
                print(f"WARNING: valid_ids ({len(self.valid_ids)}) != predictions "
                      f"({len(y_true)}) - skipping per-sample export")

        self.snapshot(self.best_model_path)
        print(
            f"Updated best model at epoch {self.best_epoch} "
            f"with {self.best_metric_name}={self.best_metric_value:.6f}"
        )


    def resume(self, filename):
        snapshot = self.model.load(filename)
        if torch.cuda.is_available():
            self.model = self.model.cuda()
        self.epoch = snapshot["epoch"]
        print("resuming optimizer state")
        self.optimizer.load_state_dict(snapshot["optimizer_state_dict"])
        self.logger.resume(snapshot["logged_data"])

    def snapshot(self, filename):
        self.model.save(
        filename,
        optimizer_state_dict=self.optimizer.state_dict(),
        epoch=self.epoch,
        nclasses=self.nclasses,
        sequencelength=self.sequencelength,
        ndims=self.ndims,
        logged_data=self.logger.get_data(),
        checkpoint_schema_version=2,
        model_config=self.checkpoint_metadata.get("model_config"),
        preprocess_signature=self.checkpoint_metadata.get("preprocess_signature"),
        mlflow_logging=self.checkpoint_metadata.get("mlflow_logging"))

    def fit(self):
        printer = Printer()

        while self.epoch < self.epochs:
            self.new_epoch() # increments self.epoch

            self.logger.set_mode("train")
            stats = self.train_epoch(self.epoch)
            #print(stats)
            self.logger.log(stats, self.epoch)
            if self.mlflow_logger is not None:
                self.mlflow_logger.log_metrics(stats, step=self.epoch, prefix="train")
            printer.print(stats, self.epoch, prefix="\n"+"train: ")

            # early stoppage is only used when validation data is available
            if self.validdataloader is not None:
                if self.epoch % self.valid_every_n_epochs == 0 or self.epoch==1:
                    self.logger.set_mode("valid")
                    stats = self.valid_epoch(self.validdataloader)
                    self.logger.log(stats, self.epoch)
                    if self.mlflow_logger is not None:
                        self.mlflow_logger.log_metrics(stats, step=self.epoch, prefix="valid")
                    self._update_best_model(stats)
                    printer.print(stats, self.epoch, prefix="\n"+"vali: ")
                    print("")
                    print("###"*10)

                    # Add prune mechanism (only during Optuna trials)
                    if self.trial is not None:
                        self.trial.report(stats[self.best_metric_name], self.epoch)
                        if self.trial.should_prune():
                            raise optuna.TrialPruned()

                    if self.check_for_early_stopping():
                        if not self.trial:
                            print()
                            print("Saving model to {}".format(self.get_model_name()))
                            self.snapshot(self.get_model_name())
                            if self.mlflow_logger is not None:
                                self.mlflow_logger.log_artifact(self.get_model_name(), artifact_path="checkpoints")
                            print("Saving log to {}".format(self.get_log_name()))
                            self.logger.get_data().to_csv(self.get_log_name())
                            if self.mlflow_logger is not None:
                                self.mlflow_logger.log_artifact(self.get_log_name(), artifact_path="logs")
                        return self.logger

            if self.epoch % self.checkpoint_every_n_epochs == 0:
                if not self.trial:
                    # print("Saving model to {}".format(self.get_model_name()))
                    self.snapshot(self.get_model_name())
                    if self.mlflow_logger is not None:
                        self.mlflow_logger.log_artifact(self.get_model_name(), artifact_path="checkpoints")
                    # torch.save(self.model, self.get_model_name())
                    print("Saving log to {}".format(self.get_log_name()))
                    self.logger.get_data().to_csv(self.get_log_name())
                    if self.mlflow_logger is not None:
                        self.mlflow_logger.log_artifact(self.get_log_name(), artifact_path="logs")


        return self.logger

    def check_for_early_stopping(self, smooth_period=None):
        """stops if 'early_stopping_patience` loops cannot reach new best value"""
        if self.best_epoch is None:
            return False

        # Anzahl Validierungslaeufe seit dem Bestwert
        log = self.logger.get_data()
        valid_epochs = log.loc[log["mode"] == "valid", "epoch"]
        since_best = int((valid_epochs > self.best_epoch).sum())

        if since_best >= self.early_stopping_patience:
            print()
            print(f"no new best value since {since_best} iterations "
                  f"(best: {self.best_metric_name}={self.best_metric_value:.6f} @ep{self.best_epoch}).")
            return True

        if since_best > 0:
            print(f"no new best value: {since_best} of {self.early_stopping_patience} "
                  f"until stopping (best {self.best_metric_name}="
                  f"{self.best_metric_value:.6f} @ep{self.best_epoch})")
        return False


    def new_epoch(self):
        self.epoch += 1

    def get_model_name(self):
        return os.path.join(self.store, f"model_e{self.epoch}.pth")

    def get_best_model_name(self):
        return os.path.join(self.store, "best_model.pth")

    def get_log_name(self):
        return os.path.join(self.store, "log.csv")



    def train_epoch(self, epoch):
        # sets the model to train mode: dropout is applied
        self.model.train()

        if self.response == "classification":
            # builds a confusion matrix
            metric = ClassMetric(num_classes=self.nclasses)
        else:
            # Create an instance of RegressionMetric
            metric = RegressionMetric()

        # Wrap your data loader with tqdm to get a progress bar
        progress_bar = tqdm(enumerate(self.traindataloader),
                            total=len(self.traindataloader),
                            desc=f"Epoch {epoch}",
                            leave=True)

        y_true_all, y_pred_all = [], []
        for iteration, data in progress_bar:

            self.optimizer.zero_grad()
            inputs, targets, doy, thermal, std, mask, views = data

            if torch.cuda.is_available():
                inputs = inputs.cuda()
                targets = targets.cuda()
                mask = mask.cuda()

            if self.model.__class__.__name__ == "TransformerEncoder":
                logprobabilities, deltas, pts, budget = self.model.forward(
                    inputs.transpose(1, 2), doy, thermal, mask)
            else:
                logprobabilities, deltas, pts, budget = self.model.forward(inputs.transpose(1, 2))

            kl = None
            if self.response == "classification":
                loss = self._classification_loss(
                    logprobabilities, targets, weighted=self.use_class_weights in ["train", "valid"])
            elif self.response == "regression_hlgauss":
                if torch.cuda.is_available():
                    std = std.cuda()
                loss, kl = self.hl_gauss.loss(logprobabilities, targets, std, return_kl=True)
            else:
                loss = F.mse_loss(logprobabilities.squeeze(1), targets)

            cons_value = 0.0
            cons_scale = 0.0

            if (self.consistency_weight > 0 and views is not None
                    and self.model.__class__.__name__ == "TransformerEncoder"):
                (Xa, doya, tha, maska), (Xb, doyb, thb, maskb) = views
                if torch.cuda.is_available():
                    Xa, maska = Xa.cuda(), maska.cuda()
                    Xb, maskb = Xb.cuda(), maskb.cuda()

                pred_a = self._predict_scalar(Xa, doya, tha, maska)
                pred_b = self._predict_scalar(Xb, doyb, thb, maskb)

                cons = F.mse_loss(pred_a, pred_b)
                scale = self.consistency_weight
                warmup = getattr(self.optimizer, "n_warmup_steps", 0)
                current = getattr(self.optimizer, "n_current_steps", 0)
                if warmup:
                    scale *= min(1.0, current / warmup)
                loss = loss + scale * cons
                cons_value = float(cons.detach())
                cons_scale = scale 

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            stats = dict(
                loss=loss,
            )
            if kl is not None:
                stats["loss_kl"] = kl.detach()   # comparable across batches, unlike loss
            if self.consistency_weight > 0:
                # into the dict BEFORE metric.add, otherwise it is a single-batch value
                stats["loss_cons"] = torch.as_tensor(cons_value)
                stats["cons_scale"] = torch.as_tensor(cons_scale)

            stats["grad_norm"] = grad_norm.detach()
            stats["grad_clipped"] = torch.as_tensor(float(grad_norm > 1.0))


            if isinstance(self.optimizer,ScheduledOptim):
                self.optimizer.step_and_update_lr()
            else:
                self.optimizer.step()

            if hasattr(self.optimizer, "get_lr"):
                stats["lr"] = torch.as_tensor(self.optimizer.get_lr())

            #print("Shapes:", targets.shape, prediction.shape)
            if self.response == "classification":
                prediction = self.model.predict(logprobabilities)
                stats = metric.add(stats)
                accuracy_metrics = metric.update_confmat(targets.detach().cpu().numpy(),prediction.detach().cpu().numpy())
                stats["accuracy"] = accuracy_metrics["overall_accuracy"]
                stats["mean_accuracy"] = accuracy_metrics["accuracy"].mean()
                stats["mean_recall"] = accuracy_metrics["recall"].mean()
                stats["mean_precision"] = accuracy_metrics["precision"].mean()
                stats["mean_f1"] = accuracy_metrics["f1"].mean()
                stats["kappa"] = accuracy_metrics["kappa"]
            else:
                stats = metric.add(stats)
                # Calculate the MSE and R2 for this iteration
                targets = targets.detach().cpu().numpy()
                if self.response == "regression_hlgauss":
                    responses = self.hl_gauss.decode(logprobabilities).detach().cpu().numpy()
                else:
                    responses = logprobabilities.squeeze(1).detach().cpu().numpy()

                if self.norm_factor_response == "log10":
                    targets = np.power(10, targets) - 1
                    responses = np.power(10, responses) - 1
                elif self.norm_factor_response is not None and self.norm_factor_response != 0:
                    targets /= self.norm_factor_response
                    responses /= self.norm_factor_response


                rmse_r2_stats = metric.update_mat(targets,responses)

                # Add MSE and R2 to the `stats` dictionary
                stats["r2"] = rmse_r2_stats["r2"]
                stats["rmse"] = rmse_r2_stats["rmse"]
                y_true_all.append(targets.astype(np.float32))
                y_pred_all.append(responses.astype(np.float32))

            # Updating the progress bar with the latest stats (e.g., loss)
            # rmse_w/r2_w only exist after the epoch loop (regression_metrics),
            # so fall back to rmse for the per-iteration progress bar
            shown = self.best_metric_name if self.best_metric_name in stats else "rmse"
            progress_bar.set_postfix(
                loss=stats["loss"].item(), **{shown: stats[shown]}, refresh=True)

        if y_true_all:
            stats.update(regression_metrics(
                np.concatenate(y_true_all), np.concatenate(y_pred_all),
                v_min=self.metric_v_min, v_max=self.metric_v_max))

        return stats

    def valid_epoch(self, dataloader, epoch=None):
        # sets the model to eval mode: no dropout is applied
        self.model.eval()
        if self.response == "classification":
            metric = ClassMetric(num_classes=self.nclasses)
        else:
            # Create an instance of RegressionMetric
            metric = RegressionMetric()

        y_true_all, y_pred_all = [], []
        with torch.no_grad():
            for iteration, data in enumerate(dataloader):

                inputs, targets, doy, thermal, std, mask, views = data

                if torch.cuda.is_available():
                    inputs = inputs.cuda()
                    targets = targets.cuda()
                    mask = mask.cuda()

                if self.model.__class__.__name__ == "TransformerEncoder":
                    logprobabilities, deltas, pts, budget = self.model.forward(
                        inputs.transpose(1, 2), doy, thermal, mask)
                else:
                    logprobabilities, deltas, pts, budget = self.model.forward(inputs.transpose(1, 2))

                kl = None
                if self.response == "classification":
                    loss = self._classification_loss(
                        logprobabilities, targets, weighted=self.use_class_weights == "valid")
                elif self.response == "regression_hlgauss":
                    if torch.cuda.is_available():
                        std = std.cuda()
                    loss, kl = self.hl_gauss.loss(logprobabilities, targets, std, return_kl=True)
                else:
                    loss = F.mse_loss(logprobabilities.squeeze(1),targets)

                stats = dict(loss=loss,)
                if kl is not None:
                    stats["loss_kl"] = kl.detach()

                if self.response == "classification":
                    prediction = self.model.predict(logprobabilities)
                    ## enter numpy world
                    prediction_np = prediction.detach().cpu().numpy()
                    label = targets.detach().cpu().numpy()
                    stats = metric.add(stats)
                    accuracy_metrics = metric.update_confmat(label, prediction_np, ignore_missing=True)
                    stats["accuracy"] = accuracy_metrics["overall_accuracy"]
                    stats["mean_accuracy"] = accuracy_metrics["accuracy"].mean()
                    stats["mean_recall"] = accuracy_metrics["recall"].mean()
                    stats["mean_precision"] = accuracy_metrics["precision"].mean()
                    stats["mean_f1"] = accuracy_metrics["f1"].mean()
                    stats["kappa"] = accuracy_metrics["kappa"]
                else:
                    stats = metric.add(stats)
                    # Calculate the MSE and R2 for this iteration
                    targets_vali = targets.detach().cpu().numpy()
                    if self.response == "regression_hlgauss":
                        responses_vali = self.hl_gauss.decode(logprobabilities).detach().cpu().numpy()
                    else:
                        responses_vali = logprobabilities.squeeze(1).detach().cpu().numpy()

                    if self.norm_factor_response == "log10":
                        targets_vali = np.power(10, targets_vali) - 1
                        responses_vali = np.power(10, responses_vali) - 1
                    elif self.norm_factor_response is not None and self.norm_factor_response != 0:
                        targets_vali /= self.norm_factor_response
                        responses_vali /= self.norm_factor_response

                    rmse_r2_stats = metric.update_mat(targets_vali,responses_vali)
                    # Add MSE and R2 to the `stats` dictionary
                    stats["r2"] = rmse_r2_stats["r2"]
                    stats["rmse"] = rmse_r2_stats["rmse"]

                    y_true_all.append(targets_vali.astype(np.float32))
                    y_pred_all.append(responses_vali.astype(np.float32))

            if y_true_all:
                y_true_pooled = np.concatenate(y_true_all)
                y_pred_pooled = np.concatenate(y_pred_all)
                stats.update(regression_metrics(
                    y_true_pooled, y_pred_pooled,
                    v_min=self.metric_v_min, v_max=self.metric_v_max))
                self._last_valid = (y_true_pooled, y_pred_pooled)

        return stats
