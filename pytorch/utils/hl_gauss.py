import numpy as np
import torch
import torch.nn.functional as F


class HLGauss:
    """Histogram loss with Gaussian target smearing (Imani & White 2018,
    Mosig et al. 2026). Regressionsziel y wird als kategoriale Verteilung
    ueber Bins dargestellt, verschmiert mit sample-spezifischem sigma."""

    WEIGHTINGS = ("default", "inverse", "extremes")
    DECODERS = ("mean", "median", "mode")

    def __init__(self, n_bins=50, n_pad=10, v_min=0.0, v_max=1.0,
                 sigma_min=0.02, sigma_scale=1.0, weighting="default", decoder="median",
                 coarse_bin=0.2, symmetric_edges=True, device=None):
        if weighting not in self.WEIGHTINGS:
            raise ValueError(f"weighting must be one of {self.WEIGHTINGS}, got {weighting!r}")
        if decoder not in self.DECODERS:
            raise ValueError(f"decoder must be one of {self.DECODERS}, got {decoder!r}")
        self.v_min = v_min
        self.v_max = v_max
        self.sigma_min = sigma_min
        self.sigma_scale = float(sigma_scale)
        self.weighting = weighting
        self.decoder = decoder
        # per-stratum weight table, filled by set_reference() from the training labels
        self.ref_weights = None
        # coarse_bin is a FRACTION of the value range, not an absolute value
        self.coarse_bin = coarse_bin
        self.coarse_width = coarse_bin * (v_max - v_min)
        self.n_coarse = int(round(1.0 / coarse_bin))

        width = (v_max - v_min) / n_bins
        self.width = width
        self.total_bins = n_bins + 2 * n_pad

        self.symmetric_edges = symmetric_edges
        lo = v_min - n_pad * width
        hi = v_max + n_pad * width
        self.lo, self.hi = lo, hi
        edges = torch.linspace(lo, hi, self.total_bins + 1, dtype=torch.float32)
        self.edges = edges
        self.centers = (edges[:-1] + edges[1:]) / 2
        if device is not None:
            self.to(device)

    def to(self, device):
        self.edges = self.edges.to(device)
        self.centers = self.centers.to(device)
        if self.ref_weights is not None:
            self.ref_weights = self.ref_weights.to(device)
        return self

    @staticmethod
    def _cdf(x):
        return 0.5 * (1.0 + torch.erf(x / np.sqrt(2.0)))

    def target_distribution(self, y, sigma):
        # the reference sigma is the label spread over a 3x3 window (+-10 m), while the
        # actual displacement between reference and S2 grid is ~5 m - sigma_scale rescales
        sigma = (sigma * self.sigma_scale).clamp_min(self.sigma_min).unsqueeze(1)
        y = y.unsqueeze(1)
        edges = self.edges.unsqueeze(0)
        if self.symmetric_edges:
            # clamp bin edges into [y-d, y+d]: bins outside get zero mass,
            # bins straddling the window get the exact partial mass
            d = torch.minimum(y - self.lo, self.hi - y)
            edges = torch.maximum(torch.minimum(edges, y + d), y - d)
        cdf = self._cdf((edges - y) / sigma)
        probs = cdf[:, 1:] - cdf[:, :-1]
        return probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-12)

    def _strata(self, y):
        """Stratum index per sample.
        inverse : coarse bins of width coarse_bin over [v_min, v_max]
        extremes: 0 = y == v_min, 1 = y == v_max, 2 = everything in between
        """
        if self.weighting == "extremes":
            idx = torch.full_like(y, 2, dtype=torch.long)
            idx[y == self.v_min] = 0
            idx[y == self.v_max] = 1
            return idx
        return torch.floor((y - self.v_min) / self.coarse_width).long().clamp(0, self.n_coarse - 1)

    def set_reference(self, y):
        """Derive the per-stratum weights once from the training labels.

        default : no weights - every sample counts the same, so the loss is
                  frequency-weighted exactly like the unweighted RMSE used for
                  model selection.
        inverse : 1/sqrt(count) per coarse bin. Softened inverse frequency for
                  continuous, long-tailed targets (e.g. vegetation height), where
                  rare high values would otherwise be ignored. Linear 1/count is
                  too aggressive (Lang et al. 2023, Tolan et al. 2023); sqrt keeps
                  the ratio between rare and common bins independent of the
                  dataset size, unlike 1/log(count).
        extremes: 1/count over the three strata {v_min}, {v_max}, (v_min, v_max),
                  so each stratum carries one third of the loss. For targets with
                  point masses at both bounds (e.g. fractional cover). Refuses to
                  run if a stratum is (nearly) empty - that is a continuous target.

        Weights are normalised to mean 1 over the reference set. No per-batch
        renormalisation happens afterwards, so a sample's weight does not depend
        on the batch it lands in.
        """
        if self.weighting == "default":
            self.ref_weights = None
            return self
        y = torch.as_tensor(y, dtype=torch.float32).reshape(-1)
        idx = self._strata(y)
        n_strata = 3 if self.weighting == "extremes" else self.n_coarse
        counts = torch.bincount(idx, minlength=n_strata).float()
        if self.weighting == "extremes":
            share = counts / counts.sum()
            if (share < 0.01).any():
                raise ValueError(
                    f"weighting='extremes' needs point masses at both bounds, but the "
                    f"strata shares are v_min={share[0]:.3f}, v_max={share[1]:.3f}, "
                    f"mid={share[2]:.3f}. Use 'inverse' or 'default' for this target.")
            w = 1.0 / counts
        else:
            w = 1.0 / counts.clamp_min(1.0).sqrt()
        # mean weight over the reference set == 1
        w = w * (counts.sum() / (counts * w).sum())
        self.ref_weights = w.to(self.edges.device)
        return self

    def frequency_weights(self, y):
        """Per-sample loss weight, looked up from the table built by set_reference()."""
        if self.weighting == "default":
            return torch.ones_like(y)
        if self.ref_weights is None:
            raise RuntimeError(
                f"weighting='{self.weighting}' requires set_reference(y_train) before the first loss call")
        return self.ref_weights[self._strata(y)]

    def loss(self, logits, y, sigma, return_kl=False):
        target = self.target_distribution(y, sigma)
        logp = F.log_softmax(logits, dim=1)
        ce = -(target * logp).sum(dim=1)
        w = self.frequency_weights(y)
        out = (w * ce).mean()
        if return_kl:
            ent = -(target * torch.log(target.clamp_min(1e-12))).sum(dim=1)
            return out, (w * (ce - ent)).mean()
        return out

    def expectation(self, logits):
        """Rueckkonvertierung zum Skalar (Gleichung 4)."""
        p = torch.softmax(logits, dim=1)
        return (p * self.centers.unsqueeze(0)).sum(dim=1).clamp(self.v_min, self.v_max)

    def median(self, logits):
        """50%-Quantil der Bin-Verteilung, linear im Bin interpoliert.
        Robust gegen Restmasse im Schwanz - im Gegensatz zu expectation()."""
        p = torch.softmax(logits, dim=1)
        cdf = p.cumsum(dim=1)
        half = torch.full_like(cdf[:, :1], 0.5)
        idx = torch.searchsorted(cdf, half).squeeze(1).clamp(max=self.total_bins - 1)
        cdf_shift = F.pad(cdf, (1, 0))[:, :-1]
        cdf_lo = cdf_shift.gather(1, idx.unsqueeze(1)).squeeze(1)
        p_bin = p.gather(1, idx.unsqueeze(1)).squeeze(1).clamp_min(1e-12)
        frac = ((0.5 - cdf_lo) / p_bin).clamp(0.0, 1.0)
        med = self.edges[idx] + frac * self.width
        return med.clamp(self.v_min, self.v_max)

    def mode(self, logits):
        """Center of the most likely bin. Resolution limited to one bin width."""
        idx = logits.argmax(dim=1)
        return self.centers[idx].clamp(self.v_min, self.v_max)

    def decode(self, logits):
        """Scalar prediction with the decoder chosen at construction. Every
        evaluation path (training metrics, validation, inference) must go through
        here so that model selection and inference agree."""
        return {"mean": self.expectation, "median": self.median, "mode": self.mode}[self.decoder](logits)

    def spread(self, logits):
        """Verteilungsbreite als Unsicherheitsmass (Gleichung 5)."""
        p = torch.softmax(logits, dim=1)
        mean = (p * self.centers.unsqueeze(0)).sum(dim=1, keepdim=True)
        return torch.sqrt((p * (self.centers.unsqueeze(0) - mean) ** 2).sum(dim=1))