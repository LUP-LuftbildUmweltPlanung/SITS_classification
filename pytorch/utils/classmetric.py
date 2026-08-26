import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

def confusion_matrix_to_accuraccies(confusion_matrix, ignore_missing=False):

    confusion_matrix = confusion_matrix.astype(float)
    # sum(0) <- predicted sum(1) ground truth
    total = np.sum(confusion_matrix)
    n_classes, _ = confusion_matrix.shape
    overall_accuracy = np.sum(np.diag(confusion_matrix)) / total

    # calculate Cohen Kappa (https://en.wikipedia.org/wiki/Cohen%27s_kappa)
    N = total
    p0 = np.sum(np.diag(confusion_matrix)) / N
    pc = np.sum(np.sum(confusion_matrix, axis=0) * np.sum(confusion_matrix, axis=1)) / N ** 2
    kappa = (p0 - pc) / (1 - pc)

    recall = np.diag(confusion_matrix) / (np.sum(confusion_matrix, axis=1) + 1e-12)
    precision = np.diag(confusion_matrix) / (np.sum(confusion_matrix, axis=0) + 1e-12)
    f1 = (2 * precision * recall) / ((precision + recall) + 1e-12)

    # Per class accuracy
    cl_acc = np.diag(confusion_matrix) / (confusion_matrix.sum(1) + 1e-12)

    # exclude classes with no training samples
    if ignore_missing:
        # mask for classes with sample points (miminimum of 1 sample point in train or valid)
        present_mask = (confusion_matrix.sum(axis=1) + confusion_matrix.sum(axis=0)) > 0
        recall = recall[present_mask]
        precision = precision[present_mask]
        f1 = f1[present_mask]
        cl_acc = cl_acc[present_mask]

    return overall_accuracy, kappa, precision, recall, f1, cl_acc

class ClassMetric(object):
    def __init__(self, num_classes=2, ignore_index=0):
        self.num_classes = num_classes
        _range = -0.5, num_classes - 0.5
        self.range = np.array((_range, _range), dtype=np.int64)
        self.ignore_index = ignore_index
        self.hist = np.zeros((num_classes, num_classes), dtype=np.float64)

        self.store = dict()

    def _update(self, o, t):
        t = t.flatten()
        o = o.flatten()
        # confusion matrix
        n, _, _ = np.histogram2d(t, o, bins=self.num_classes, range=self.range)

        self.hist += n

    def add(self, stats):
        for key, value in stats.items():

            value = value.data.cpu().numpy()

            if key in self.store.keys():
                self.store[key].append(value)
            else:
                self.store[key] = list([value])

        return dict((k, np.stack(v).mean()) for k, v in self.store.items())

    def update_confmat(self, target, output, ignore_missing=False):
        self._update(output, target)
        return self.accuracy(ignore_missing=ignore_missing)

    def accuracy(self, ignore_missing=False):
        """
        https: // en.wikipedia.org / wiki / Confusion_matrix
        Calculates over all accuracy and per class classification metrics from confusion matrix
        :param confusion_matrix numpy array [n_classes, n_classes] rows True Classes, columns predicted classes:
        :return overall accuracy
                and per class metrics as list[n_classes]:
        """
        confusion_matrix = self.hist

        if type(confusion_matrix) == list:
            confusion_matrix = np.array(confusion_matrix)

        overall_accuracy, kappa, precision, recall, f1, cl_acc = confusion_matrix_to_accuraccies(confusion_matrix, ignore_missing=ignore_missing)

        return dict(
            overall_accuracy=overall_accuracy,
            kappa=kappa,
            precision=precision,
            recall=recall,
            f1=f1,
            accuracy=cl_acc
        )


def regression_metrics(y_true, y_pred, n_strata=10, v_min=0.0, v_max=1.0):
    """Gepoolte Regressionsmetriken ueber den gesamten Split.

    rmse/r2   : ungewichtet, ueber alle Samples gepoolt
    rmse_w/r2_w: bin-resampelt — jedes Label-Stratum traegt gleich viel bei
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true

    # --- ungewichtet, gepoolt ---
    mt = y_true.mean()
    sse = float(np.sum(err ** 2))
    sst = float(np.sum((y_true - mt) ** 2))
    out = {
        "rmse": float(np.sqrt(sse / len(y_true))),
        "r2": float(1.0 - sse / sst) if sst > 0 else float("nan"),
    }

    # --- bin-resampelt ---
    edges = np.linspace(v_min, v_max, n_strata + 1)
    idx = np.clip(np.digitize(y_true, edges[1:-1]), 0, n_strata - 1)
    counts = np.bincount(idx, minlength=n_strata).astype(float)

    w = 1.0 / counts[idx]          # jeder vorkommende Bin hat count > 0
    w = w / w.sum()

    mt_w = float(np.sum(w * y_true))
    sse_w = float(np.sum(w * err ** 2))
    sst_w = float(np.sum(w * (y_true - mt_w) ** 2))
    out["rmse_w"] = float(np.sqrt(sse_w))
    out["r2_w"] = float(1.0 - sse_w / sst_w) if sst_w > 0 else float("nan")
    # collapse diagnostics: share of predictions pinned to the range edges.
    # relative to the value range so this also works for e.g. [0, 40] height.
    span = v_max - v_min
    out["frac_low"] = float((y_pred < v_min + 0.05 * span).mean())
    out["frac_high"] = float((y_pred > v_max - 0.05 * span).mean())

    return out

class RegressionMetric(object):
    def __init__(self):
        self.rmse_values = []
        self.r2_values = []
        self.store = dict()
    def _update(self, true_values, predicted_values):
        mse = mean_squared_error(true_values, predicted_values)
        rmse = np.sqrt(mse)
        r2 = r2_score(true_values, predicted_values)

        self.rmse_values.append(rmse)
        self.r2_values.append(r2)

    def update_mat(self, true_values, predicted_values):
        self._update(true_values, predicted_values)
        return {
            "rmse": np.mean(self.rmse_values),
            "r2": np.mean(self.r2_values)
        }

    def add(self, stats):
        for key, value in stats.items():

            value = value.data.cpu().numpy()

            if key in self.store.keys():
                self.store[key].append(value)
            else:
                self.store[key] = list([value])

        return dict((k, np.stack(v).mean()) for k, v in self.store.items())