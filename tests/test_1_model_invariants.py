"""Test 1 - the two properties a masked time-series transformer must have.

Padding values must not influence the output, and observation order must not matter.
Both were silently violated once (value-based padding heuristic). Checked over every
pe_mode x pe_combine x pooling so a change in Models.py cannot hide in a non-default arm.
"""
import itertools

import torch

from conftest import make_model, make_batch, C


def test_padding_and_time_order_invariance():
    for pe_mode, pe_combine, pooling in itertools.product(
            ("calendar", "thermal", "thermal_hybrid"), ("add", "concat"),
            ("max", "mean", "attention")):
        m = make_model(pe_mode=pe_mode, pe_combine=pe_combine, pooling=pooling).eval()
        x, doy, th, mask = make_batch(pe_mode=pe_mode)
        out, *_ = m(x, doy, th, mask)
        assert torch.isfinite(out).all()

        x2, doy2, th2 = x.clone(), doy.clone(), th.clone()     # garbage in padded slots
        x2[~mask.unsqueeze(1).expand(-1, C, -1)] = 99.0
        doy2[~mask] = 12345
        th2[~mask] = -777
        out2, *_ = m(x2, doy2, th2, mask)
        assert torch.allclose(out, out2, atol=1e-5), f"padding leaks: {pe_mode}/{pe_combine}/{pooling}"

        perm = torch.randperm(x.size(2))                        # shuffled observations
        out3, *_ = m(x[:, :, perm], doy[:, perm], th[:, perm], mask[:, perm])
        assert torch.allclose(out, out3, atol=1e-5), f"order matters: {pe_mode}/{pe_combine}/{pooling}"
