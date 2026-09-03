import numpy as np
import torch
import torch.nn.functional as F


class HLGauss:
    """Histogram loss with Gaussian target smearing (Imani & White 2018,
    Mosig et al. 2026). Regressionsziel y wird als kategoriale Verteilung
    ueber Bins dargestellt, verschmiert mit sample-spezifischem sigma."""

    def __init__(self, n_bins=50, n_pad=10, v_min=0.0, v_max=1.0,
                 sigma_min=0.02, zero_weight=1.0, max_weight=1.0,
                 coarse_bin=0.2, symmetric_edges=True, device=None):
        self.v_min = v_min
        self.v_max = v_max
        self.sigma_min = sigma_min
        self.zero_weight = zero_weight
        self.max_weight = max_weight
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
        return self

    @staticmethod
    def _cdf(x):
        return 0.5 * (1.0 + torch.erf(x / np.sqrt(2.0)))

    def target_distribution(self, y, sigma):
        """y, sigma: [B] -> [B, total_bins] (Gleichung 1 im Paper)"""
        sigma = sigma.clamp_min(self.sigma_min).unsqueeze(1)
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

    def frequency_weights(self, y):
        """Inverse batch frequency over coarse bins, with optional extra weight on
        the range endpoints.

        zero_weight and max_weight exist because some targets have genuine point
        masses at the bounds: for fractional cover, "no canopy" and "fully covered"
        are physical states and carry ~33 % and ~15 % of the labels. For a
        continuous target such as vegetation height, only the lower bound is an
        atom - hitting the upper bound exactly is an accident, not a category.
        Both default to 1.0, so nothing happens unless it is asked for.
        """
        coarse = torch.floor((y - self.v_min) / self.coarse_width).long().clamp(0, self.n_coarse - 1)
        counts = torch.bincount(coarse, minlength=self.n_coarse).float()
        w = 1.0 / counts[coarse].clamp_min(1.0)
        if self.zero_weight != 1.0:
            w = torch.where(y == self.v_min, w * self.zero_weight, w)
        if self.max_weight != 1.0:
            w = torch.where(y == self.v_max, w * self.max_weight, w)
        return w * (w.numel() / w.sum().clamp_min(1e-12))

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

    def spread(self, logits):
        """Verteilungsbreite als Unsicherheitsmass (Gleichung 5)."""
        p = torch.softmax(logits, dim=1)
        mean = (p * self.centers.unsqueeze(0)).sum(dim=1, keepdim=True)
        return torch.sqrt((p * (self.centers.unsqueeze(0) - mean) ** 2).sum(dim=1))