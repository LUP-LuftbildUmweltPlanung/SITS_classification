"""Test 3 - the whole chain on the shipped test data, CPU only, no FORCE, ~2 min.

    train (HL-Gauss, calendar PE)  ->  checkpoint reloads through predict.load_model
    ->  predict_csv on a test split reproduces the trainer's validation rmse
    ->  the map predicted from the shipped FORCE tile carries the same numbers at the
        test points, and the FORCE block-edge zero stripe in that tile gets nodata.

This is the statement the paper relies on: a number in predictions.csv is the value
in the map, and both are what training measured.
"""
import glob
import os
import shutil

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

from conftest import CSV_REG, TILE, FEATURE_ORDER
from pytorch.models.TransformerEncoder import TransformerEncoder
from pytorch.utils.Dataset import Dataset
from pytorch.utils.hl_gauss import HLGauss
from pytorch.utils.logger import Logger
from pytorch.utils.scheduled_optimizer import ScheduledOptim
from pytorch.utils.trainer import Trainer
from pytorch.train import collate_fn, collate_fn_notransform
from tracking.artifacts import get_model_config

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("geopandas")
from pytorch.predict import load_model, predict_csv, predict_singlegrid  # noqa: E402

pytestmark = pytest.mark.slow

WINDOW = ((2040, 2440), (176, 326))      # artefact rows 2048-2099 + polygon + 45 test points
ARTEFACT_ROWS = (2048, 2100)
D, EPOCHS = 32, 2


def _windowed_tile(dst):
    os.makedirs(dst, exist_ok=True)
    for src_path in sorted(glob.glob(os.path.join(TILE, "*_TSS.tif"))):
        with rasterio.open(src_path) as src:
            win = rasterio.windows.Window.from_slices(*WINDOW)
            data = src.read(window=win)
            meta = src.meta.copy()
            meta.update(height=data.shape[1], width=data.shape[2],
                        transform=src.window_transform(win), compress="lzw")
            with rasterio.open(os.path.join(dst, os.path.basename(src_path)), "w", **meta) as out:
                out.write(data)
                for i, desc in enumerate(src.descriptions):
                    out.set_band_description(i + 1, desc)
    return dst


def test_train_predict_chain(tmp_path):
    torch.manual_seed(0)
    # ---- train -------------------------------------------------------------------
    sets = {}
    for split in ("train", "val"):
        work = tmp_path / f"ds_{split}"
        shutil.copytree(os.path.join(CSV_REG, "sepfiles", split, "csv"), work / "csv")
        sets[split] = Dataset(root=str(work), classes=[0], seed=42, response="regression_hlgauss",
                              norm=1e-4, norm_response=None, thermal=None, std=True, pe_mode="calendar")
    train_dl = DataLoader(sets["train"], batch_size=64, sampler=RandomSampler(sets["train"]),
                          collate_fn=lambda b: collate_fn(b, 0, None, "06-01", False, True))
    valid_dl = DataLoader(sets["val"], batch_size=64, sampler=SequentialSampler(sets["val"]),
                          collate_fn=lambda b: collate_fn_notransform(b, False, True, p=0, plotting=None))
    hl = HLGauss(n_bins=50, n_pad=10, sigma_min=0.02, weighting="extremes", decoder="median")
    hl.set_reference(sets["train"].y)
    cfg = {"model": "transformer", "response": "regression_hlgauss", "nclasses": hl.total_bins,
           "input_dims": sets["train"].ndims, "seqlength": int(sets["train"].sequencelength),
           "hidden_dims": D, "dropout": 0.0, "n_layers": 2, "n_heads": 4, "pooling": "attention",
           "doy_start": 152, "pe_mode": "calendar", "pe_combine": "concat",
           "n_bins": 50, "n_pad": 10, "v_min": 0.0, "v_max": 1.0}
    model = TransformerEncoder(
        in_channels=cfg["input_dims"], len_max_seq=cfg["seqlength"], d_word_vec=D, d_model=D,
        d_inner=4 * D, n_layers=2, n_head=4, d_k=D // 4, d_v=D // 4, dropout=0.0,
        nclasses=hl.total_bins, response="regression_hlgauss", pooling="attention",
        doy_start=152, pe_mode="calendar", pe_combine="concat")

    device = "cuda" if torch.cuda.is_available() else "cpu"   # trainer moves batches there
    model = model.to(device)

    opt = ScheduledOptim(torch.optim.Adam(model.parameters(), betas=(0.9, 0.98), eps=1e-9, lr=0),
                         D, 50, peak_lr=1e-3)
    store = tmp_path / "store"
    store.mkdir()
    trainer = Trainer(None, model, train_dl, valid_dl, epochs=EPOCHS, store=str(store),
                      valid_every_n_epochs=1, checkpoint_every_n_epochs=100, optimizer=opt,
                      logger=Logger(columns=["rmse", "rmse_w", "r2", "r2_w"],
                                    modes=["train", "valid"], rootpath=str(store)),
                      response="regression_hlgauss", hl_gauss=hl, selection_metric="rmse",
                      consistency_weight=0.0,
                      checkpoint_metadata={"model_config": get_model_config(cfg)})
    log = trainer.fit().get_data()
    valid = log[log["mode"] == "valid"].sort_values("epoch")
    assert len(valid) == EPOCHS and np.isfinite(valid["rmse"].astype(float)).all()
    assert np.isfinite(log.loc[log["mode"] == "train", "loss_kl"]).all()

    # ---- checkpoint reloads through the production path -----------------------------
    trainer.snapshot(str(store / "final_model.pth"))
    args = {"response": None, "time_range": None}
    reloaded = load_model(str(store / "final_model.pth"), args)
    assert args["pe_mode"] == "calendar" and args["pooling"] == "attention" and args["doy_start"] == 152
    x, y, doy, th, std, mask, _ = next(iter(valid_dl))
    x, mask = x.to(device), mask.to(device)
    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(x.transpose(1, 2), doy, th, mask)[0],
                              reloaded(x.transpose(1, 2), doy, th, mask)[0], atol=1e-6)

    # ---- predict_csv on a test split == what the trainer measured -------------------
    ref = tmp_path / "ref"
    shutil.copytree(os.path.join(CSV_REG, "sepfiles", "val", "csv"), ref / "sepfiles" / "test" / "csv")
    shutil.copy(os.path.join(CSV_REG, "meta.csv"), ref / "meta.csv")
    pargs = {"reference_folder": str(ref), "feature_order": FEATURE_ORDER,
             "norm_factor_features": 1e-4, "thermal_time_prediction": None, "pe_mode": "calendar",
             "response": "regression_hlgauss", "probability": False, "hl_gauss": hl,
             "norm_factor_response": None, "clip_below": None, "clip_above": None,
             "v_min": 0.0, "v_max": 1.0}
    out = predict_csv(reloaded, pargs)
    assert len(out) == len(sets["val"])
    for col in ("label", "prediction", "spread", "ref_std"):
        assert col in out.columns and np.isfinite(out[col]).all(), col
    rmse = float(np.sqrt(np.mean((out["label"] - out["prediction"]) ** 2)))
    assert abs(rmse - valid.iloc[-1]["rmse"]) < 1e-3, (rmse, valid.iloc[-1]["rmse"])

    # ---- the map carries the same numbers, and the FORCE artefact gets nodata -------
    tile = _windowed_tile(str(tmp_path / "tile"))
    pred = predict_singlegrid(reloaded, tile, dict(pargs, chunksize=1000, time_range=["3", "06-01"],
                                                   hlg_output_std=False)).numpy()[:, 0]
    with rasterio.open(glob.glob(os.path.join(tile, "*_TSS.tif"))[0]) as src:
        h, w, transform = src.height, src.width, src.transform
    values = pred.reshape(h, w)
    predicted = values != -9999
    r0, r1 = ARTEFACT_ROWS[0] - WINDOW[0][0], ARTEFACT_ROWS[1] - WINDOW[0][0]
    assert predicted[r0:r1].sum() == 0, "FORCE block-edge zero stripe was predicted"
    assert predicted.sum() > 10000 and (values[predicted] >= 0).all() and (values[predicted] <= 1).all()

    rows, cols = rasterio.transform.rowcol(transform, out["x"].values, out["y"].values)
    rows, cols = np.asarray(rows), np.asarray(cols)
    hit = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    hit[hit] &= values[rows[hit], cols[hit]] != -9999
    assert hit.sum() >= 10, f"only {hit.sum()} test points inside the predicted window"
    diff = np.abs(values[rows[hit], cols[hit]] - out["prediction"].values[hit])
    assert diff.max() < 1e-3, f"map != predictions.csv at test points, max |diff| {diff.max():.5f}"
