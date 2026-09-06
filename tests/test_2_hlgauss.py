"""Test 2 - the loss is the paper's core idea; its two non-obvious properties.

The smeared target must keep its mean at y even at the range edges with a wide sigma
(one-sided truncation once taught 0.87 for a fully covered pixel), and the cross-entropy
must decompose into the constant target entropy plus a KL that is zero for a perfect
prediction (loss_kl in log.csv, and the basis of every loss comparison).
"""
import torch
import pytest
from conftest import REPO  # noqa: F401
from pytorch.utils.hl_gauss import HLGauss


def test_target_mean_and_loss_decomposition():
    hl = HLGauss(n_bins=50, n_pad=10, sigma_min=0.02)

    y = torch.tensor([0.0, 0.03, 0.5, 0.9, 1.0])
    for s in (0.02, 0.1, 0.3, 1.0):
        t = hl.target_distribution(y, torch.full_like(y, s))
        assert (t >= 0).all() and torch.allclose(t.sum(1), torch.ones_like(y), atol=1e-6)
        assert torch.allclose((t * hl.centers).sum(1), y, atol=1e-3), f"target mean drifts at sigma={s}"

    y = torch.rand(64)
    s = torch.rand(64) * 0.3 + 0.02
    target = hl.target_distribution(y, s)
    ce, kl = hl.loss(torch.log(target.clamp_min(1e-12)), y, s, return_kl=True)
    assert kl.abs() < 1e-4                                   # perfect prediction -> KL 0
    ce2, kl2 = hl.loss(torch.randn(64, 70) * 50, y, s, return_kl=True)
    assert torch.isfinite(ce2) and kl2 > 0 and ce2 > ce
    assert (hl.expectation(torch.randn(8, 70) * 5).clamp(0, 1) >= 0).all()


def test_decoders_reproduce_target():
    hl = HLGauss(n_bins=50, n_pad=10, sigma_min=0.02)
    y = torch.tensor([0.0, 0.25, 0.5, 0.9, 1.0])
    logits = torch.log(hl.target_distribution(y, torch.full_like(y, 0.05)).clamp_min(1e-12))
    # median is exact everywhere, including the bounds; the mean is pulled inward there
    assert torch.allclose(hl.median(logits), y, atol=1e-4)
    assert torch.allclose(hl.mode(logits), y, atol=hl.width)
    assert torch.allclose(hl.expectation(logits), y, atol=1e-4)
    for d in HLGauss.DECODERS:
        assert torch.allclose(HLGauss(decoder=d).decode(logits), getattr(hl, {"mean": "expectation"}.get(d, d))(logits))


def test_weighting_modes():
    y = torch.cat([torch.zeros(330), torch.ones(150), torch.rand(520) * 0.98 + 0.01])
    hl = HLGauss(weighting="default").set_reference(y)
    assert torch.all(hl.frequency_weights(y) == 1)

    hl = HLGauss(weighting="extremes").set_reference(y)
    w = hl.frequency_weights(y)
    assert abs(w.mean() - 1) < 1e-5                         # mean weight 1 over the reference set
    for m in (y == 0, y == 1, (y > 0) & (y < 1)):            # each stratum carries one third
        assert abs(w[m].sum() / w.sum() - 1 / 3) < 1e-5
    with pytest.raises(ValueError):                          # continuous target has no v_max atom
        HLGauss(weighting="extremes").set_reference(torch.rand(1000) * 0.98)

    hl = HLGauss(weighting="inverse").set_reference(y)
    w = hl.frequency_weights(y)
    assert abs(w.mean() - 1) < 1e-5
    assert w[(y > 0.4) & (y < 0.6)].mean() > w[y == 0].mean()  # sparse bin > full bin
    with pytest.raises(RuntimeError):                        # no reference -> no weights
        HLGauss(weighting="inverse").frequency_weights(y)
