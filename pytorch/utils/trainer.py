import torch
from pytorch.utils.classmetric import ClassMetric, RegressionMetric
from sklearn.metrics import roc_auc_score, auc
from pytorch.utils.printer import Printer

import sys
sys.path.append("../models")
sys.path.append("../models/transformer")
sys.path.append("../models/transformer/TransformerEncoder")
sys.path.append("models")
sys.path.append("..")

import os
import numpy as np
from pytorch.models.ClassificationModel import ClassificationModel
import torch.nn.functional as F
from pytorch.utils.scheduled_optimizer import ScheduledOptim
import copy
from tqdm import tqdm
import optuna


def get_underlying_dataset(dataloader):
    ds = dataloader.dataset
    while hasattr(ds, "dataset"):
        ds = ds.dataset
    return ds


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
                 validation_metric = None,
                 mlflow_logger = None,
                 checkpoint_metadata = None,
                 **kwargs):

        self.norm_factor_response = norm_factor_response
        self.response = response
        self.use_class_weights = use_class_weights
        self.validation_metric = validation_metric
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
        #self.nclasses=traindataloader.dataset.dataset.dataset.nclasses
        #self.sequencelength=traindataloader.dataset.dataset.dataset.sequencelength
        #self.ndims = traindataloader.dataset.dataset.dataset.ndims
        self.store = store
        self.valid_every_n_epochs = valid_every_n_epochs
        self.logger = logger
        self.model = model
        self.checkpoint_every_n_epochs = checkpoint_every_n_epochs
        self.early_stopping_smooth_period = 5
        self.early_stopping_patience = 6
        self.not_improved_epochs=0
        self.trial = trial
        self.best_metric_name = self._get_monitored_metric_name() if self.validdataloader is not None else None
        self.best_metric_mode = "max" if self.response == "classification" else "min"
        self.best_metric_value = None
        self.best_epoch = None
        self.best_stats = None
        self.best_model_path = self.get_best_model_name() if self.validdataloader is not None else None
        #self.early_stopping_metric="kappa"

        if optimizer is None:
            self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        else:
            self.optimizer = optimizer

        #self.optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)


        # only save checkpoint if not previously resumed from it
        self.resumed_run = False

        self.epoch = 0

        if self.response == "classification" and self.use_class_weights is not None:
            self.class_weights = self._compute_class_weights()
        else:
            self.class_weights = None


    def _compute_class_weights(self):
        base_dataset = get_underlying_dataset(self.traindataloader)

        # check for subset
        ds = self.traindataloader.dataset
        if isinstance(ds, torch.utils.data.Subset):
            # only use samples from training (random split)
            labels = base_dataset.y[ds.indices]
        else:
            # use all samples (user_defined split)
            labels = base_dataset.y

        class_counts = np.bincount(labels.astype(int), minlength=self.nclasses).astype(float)

        # classes without samples assigned 0
        weights = np.zeros(self.nclasses)
        present = class_counts > 0
        weights[present] = 1.0 / class_counts[present]

        # normalize over valid classes
        weights[present] = weights[present] / weights[present].sum() * present.sum()
        print(f"class distribution: {class_counts}")
        print(f"class weights:   {weights.round(3)}")

        weights_tensor = torch.FloatTensor(weights)
        if torch.cuda.is_available():
            weights_tensor = weights_tensor.cuda()

        return weights_tensor

    def _get_monitored_metric_name(self):
        if self.response == "classification":
            return "mean_f1" if self.validation_metric == 'f1' else "accuracy"
        return "rmse"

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
                    #print(stats)
                    self.logger.log(stats, self.epoch)
                    if self.mlflow_logger is not None:
                        self.mlflow_logger.log_metrics(stats, step=self.epoch, prefix="valid")
                    self._update_best_model(stats)
                    printer.print(stats, self.epoch, prefix="\n"+"vali: ")
                    print("")
                    print("###"*10)

                    # Add prune mechanism
                    if self.trial:
                        if self.response == 'classification':
                            metric_value = stats['mean_f1'] if self.validation_metric == 'f1' else stats['accuracy']
                            self.trial.report(metric_value, self.epoch)
                        else:
                            self.trial.report(stats['rmse'], self.epoch)

                        #if self.trial.should_prune():
                            #raise optuna.exceptions.TrialPruned()

                if len(self.logger.get_data().loc[self.logger.get_data()["mode"] == "valid"]) > self.early_stopping_smooth_period and self.check_for_early_stopping(smooth_period=self.early_stopping_smooth_period):
                    if not self.trial:
                        print()
                        print(f"Model did not improve in the last {self.early_stopping_smooth_period} epochs. stopping training...")
                        print("Saving model to {}".format(self.get_model_name()))
                        self.snapshot(self.get_model_name())
                        if self.mlflow_logger is not None:
                            self.mlflow_logger.log_artifact(self.get_model_name(), artifact_path="checkpoints")
                        #torch.save(self.model, self.get_model_name())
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

    def check_for_early_stopping(self,smooth_period):
        log = self.logger.get_data()
        log = log.loc[log["mode"] == "valid"]

        if self.response == "classification":
            metric = "mean_f1" if self.validation_metric == 'f1' else "accuracy"
            early_stopping_condition = log[metric].diff()[-smooth_period:].mean() < 0

        else:
            metric = "rmse"
            early_stopping_condition = log[metric].diff()[-smooth_period:].mean() > 0


        if early_stopping_condition:
            self.not_improved_epochs += 1
            print()
            print(f"model did not improve: {self.not_improved_epochs} of {self.early_stopping_patience} until early stopping...")
            return self.not_improved_epochs >= self.early_stopping_patience
        else:
            self.not_improved_epochs = 0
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

        for iteration, data in progress_bar:

            self.optimizer.zero_grad()
            inputs, targets, doy, thermal = data

            if torch.cuda.is_available():
                inputs = inputs.cuda()
                targets = targets.cuda()

            if self.model.__class__.__name__ == "TransformerEncoder" and thermal is not None:
                logprobabilities, deltas, pts, budget = self.model.forward(inputs.transpose(1, 2), doy, thermal)
            elif self.model.__class__.__name__ == "TransformerEncoder":
                logprobabilities, deltas, pts, budget = self.model.forward(inputs.transpose(1, 2), doy)
            else:
                logprobabilities, deltas, pts, budget = self.model.forward(inputs.transpose(1,2))
            #print(inputs.transpose(1,2))
            #print(self.model(inputs.transpose(1,2))[0])
            if self.response == "classification":
                if self.use_class_weights in ["train", "valid"]:
                    loss = F.nll_loss(logprobabilities, targets, weight=self.class_weights)
                else:
                    loss = F.nll_loss(logprobabilities, targets)
            else:
                loss = F.mse_loss(logprobabilities.squeeze(1),targets)
                #loss = F.huber_loss(logprobabilities.squeeze(1), targets, delta=10)
                # Compute weights
                # min_weight = 0.4  # Adjust as needed
                # max_weight = 1.0
                # weights = min_weight + (max_weight - min_weight) * (torch.abs(targets - 0.5) / 0.5)
                # loss = (weights * loss).mean()

            loss.backward()

            stats = dict(
                loss=loss,
            )


            if isinstance(self.optimizer,ScheduledOptim):
                self.optimizer.step_and_update_lr()
            else:
                self.optimizer.step()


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


            # Updating the progress bar with the latest stats (e.g., loss)
            if self.response == "classification":
                if self.validation_metric == 'f1':
                    progress_bar.set_postfix(loss=stats["loss"].item(), mean_f1=stats["mean_f1"], refresh=True)
                else: # acc
                    progress_bar.set_postfix(loss=stats["loss"].item(), acc=stats["accuracy"], refresh=True)
            else:
                progress_bar.set_postfix(loss=stats["loss"].item(), rmse=stats["rmse"], refresh=True)

        return stats

    def valid_epoch(self, dataloader, epoch=None):
        # sets the model to eval mode: no dropout is applied
        self.model.eval()
        if self.response == "classification":
            metric = ClassMetric(num_classes=self.nclasses)
        else:
            # Create an instance of RegressionMetric
            metric = RegressionMetric()


        with torch.no_grad():
            for iteration, data in enumerate(dataloader):

                inputs, targets, doy, thermal = data

                if torch.cuda.is_available():
                    inputs = inputs.cuda()
                    targets = targets.cuda()

                if self.model.__class__.__name__ == "TransformerEncoder" and thermal is not None:
                    logprobabilities, deltas, pts, budget = self.model.forward(inputs.transpose(1, 2), doy, thermal)
                elif self.model.__class__.__name__ == "TransformerEncoder":
                    logprobabilities, deltas, pts, budget = self.model.forward(inputs.transpose(1, 2), doy)
                else:
                    logprobabilities, deltas, pts, budget = self.model.forward(inputs.transpose(1, 2))

                if self.response == "classification":
                    if self.use_class_weights == "valid":
                        loss = F.nll_loss(logprobabilities, targets, weight=self.class_weights)
                    else:
                        loss = F.nll_loss(logprobabilities, targets)
                else:
                    loss = F.mse_loss(logprobabilities.squeeze(1),targets)
                    #loss = F.huber_loss(logprobabilities.squeeze(1),targets,delta=10)
                    # Compute weights
                    # min_weight = 0.4  # Adjust as needed
                    # max_weight = 1.0
                    # weights = min_weight + (max_weight - min_weight) * (torch.abs(targets - 0.5) / 0.5)
                    # loss = (weights * loss).mean()

                stats = dict(
                    loss=loss,
                )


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


            stats["targets"] = targets.cpu().numpy()
            stats["inputs"] = inputs.cpu().numpy()

        return stats
