"""Shared fixtures for the smoke tests. Everything runs on CPU without a GPU or FORCE."""
import os
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
DATA = os.path.join(REPO, "tests")
CSV_REG = os.path.join(DATA, "train_data_csv", "reg_hlgauss")
CSV_CLS = os.path.join(DATA, "train_data_csv", "class")
RAW = os.path.join(DATA, "raw_data")
TILE = os.path.join(DATA, "pred_data_force", "FORCE", "predpoly_potsdam_2022.shp",
                    "tiles_tss", "X0069_Y0043")
FEATURE_ORDER = ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2",
                 "REDEDGE1", "REDEDGE2", "REDEDGE3", "BROADNIR"]

from pytorch.models.TransformerEncoder import TransformerEncoder  # noqa: E402
from pytorch.utils.Dataset import add_cumulative_channel          # noqa: E402

B, T, C, D = 8, 40, 10, 32


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    np.random.seed(0)


def make_model(response="regression_hlgauss", nclasses=70, pe_mode="thermal",
               pe_combine="concat", pooling="attention", dropout=0.0):
    return TransformerEncoder(
        in_channels=C, len_max_seq=T, d_word_vec=D, d_model=D, d_inner=4 * D,
        n_layers=2, n_head=4, d_k=D // 4, d_v=D // 4, dropout=dropout,
        nclasses=nclasses, response=response, pooling=pooling,
        pe_mode=pe_mode, pe_combine=pe_combine)


def make_batch(min_len=10, pe_mode="thermal"):
    """Random batch in the layout the trainer feeds the model: x is B x C x T.

    Thermal layout follows Dataset/predict: pe_mode='thermal' gets the two-channel
    [reset, cumulative] series (B x T x 2), the other modes the raw series (B x T).
    """
    x = torch.rand(B, C, T) * 0.5
    doy = (torch.arange(1, T + 1).float() * 9).repeat(B, 1)
    reset = torch.cumsum(torch.rand(B, T) * 20, 1)
    th = (torch.from_numpy(add_cumulative_channel(reset.numpy())).float()
          if pe_mode == "thermal" else reset)
    lengths = torch.randint(min_len, T + 1, (B,))
    mask = torch.arange(T)[None] < lengths[:, None]
    return x, doy, th, mask
