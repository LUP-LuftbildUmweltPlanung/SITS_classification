# -*- coding: utf-8 -*-
"""
Created on Tue Aug 22 20:30:26 2023

@author: benjaminstoeckigt
"""

from pytorch.train import getModel
from pytorch.utils.hw_monitor import HWMonitor, squeeze_hw_info
from pytorch.utils.Dataset import add_cumulative_channel
from force.force_class_utils_inference import force_class, force_class_pre
import subprocess
from concurrent.futures import ThreadPoolExecutor
import time
import os
import torch
import rasterio
import numpy as np
import re
from pathlib import Path
from tqdm import tqdm
import glob
import json
import datetime
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from rasterio.warp import reproject, Resampling
from rasterio.mask import mask
from pytorch.utils.legacy_compat import install_legacy_pickle_compat
from pytorch.utils.hl_gauss import HLGauss
from force import SCREEN_QAI, FORCE_IMAGE
import logging
log = logging.getLogger("sits.predict")

def sanitize_response_normalization(args):
    if args.get("response") in ("classification", "regression_hlgauss") and args.get("norm_factor_response") is not None:
        log.info(f"Ignoring norm_factor_response for {args['response']} predictions.")
        args["norm_factor_response"] = None
    return args

MODEL_CONFIG_KEYS = {
    "model",
    "response",
    "nclasses",
    "input_dims",
    "seqlength",
    "hidden_dims",
    "dropout",
    "num_layers",
    "kernel_size",
    "n_layers",
    "n_heads",
    "pooling",
    "pe_mode",
    "pe_combine",
    "doy_start",
    "n_bins",
    "n_pad",
    "v_min",
    "v_max",
    "decoder",
}

# minimum number of complete observations a pixel needs to be predicted. Fewer is not a
# time series; training drops such samples (singlets), inference writes nodata instead
MIN_OBS = 5
# rows of a tile read and predicted at once. Per block: bands x T x ROW_BLOCK x width x 2 bytes
# (int16) twice (raw + pixel-major copy), and two blocks are in flight because the next
# block is read while the current one predicts. ~32 GB peak for 500 rows of a 3-year tile.
# Do not raise this above 500 on a 116 GB machine.
ROW_BLOCK = 500

def apply_clipping(pred, args_predict):
    """Snap predictions near the range edges to the exact bounds.

    Thresholds are relative to the value range, so the same setting works for
    [0,1] fractional cover and e.g. [0,40] vegetation height.
    """
    v_min = float(args_predict.get("v_min", 0.0))
    v_max = float(args_predict.get("v_max", 1.0))
    span = v_max - v_min

    lo = args_predict.get("clip_below")
    if lo:
        thr = v_min + float(lo) * span
        pred = torch.where(pred < thr, torch.full_like(pred, v_min), pred)

    hi = args_predict.get("clip_above")
    if hi:
        thr = v_max - float(hi) * span
        pred = torch.where(pred > thr, torch.full_like(pred, v_max), pred)

    return pred

def check_same_preprocessing(primary_dir, other_dir):
    """A second model is applied to the time series prepared for the first one, so both
    must have been trained on the same band order, window and screening."""
    a = load_preprocess_settings(primary_dir)
    b = load_preprocess_settings(other_dir)
    for key in ("feature_order", "time_range", "Interpolation", "INT_DAY", "SCREEN_QAI"):
        if a.get(key) != b.get(key):
            raise ValueError(
                f"{other_dir} was trained with {key}={b.get(key)!r}, the primary model "
                f"with {a.get(key)!r} - it cannot share the FORCE output of the primary model")
        
def merge_model_config(args, model_config):
    if not model_config:
        return args
    for key, value in model_config.items():
        if key in MODEL_CONFIG_KEYS and value is not None:
            args[key] = value
    return args

def build_hl_gauss(args):
    """Rekonstruiert die Bin-Geometrie aus Checkpoint bzw. hyperparameters.json."""
    if args.get("response") != "regression_hlgauss":
        return None
    hl = HLGauss(
        n_bins=args["n_bins"],
        n_pad=args["n_pad"],
        v_min=args.get("v_min", 0.0),
        v_max=args.get("v_max", 1.0),
        decoder=args.get("decoder", "median"),
    )
    if args.get("nclasses") not in (None, hl.total_bins):
        raise ValueError(
            f"Checkpoint hat nclasses={args['nclasses']}, Bin-Geometrie ergibt {hl.total_bins}. "
            "Bin-Parameter passen nicht zum Modell.")
    log.info(f"HL-Gauss inference: {hl.total_bins} bins over [{hl.v_min}, {hl.v_max}], decoder={hl.decoder}")
    return hl

def warn_thermal_coverage(thermal_path, aois):
    """Log once, before FORCE runs, if the GDD raster does not contain the AOI.
    Pixels outside the raster are written as nodata - see load_and_resample_thermal_data."""
    try:
        with rasterio.open(thermal_path) as src:
            rb = src.bounds
        for aoi in aois:
            b = gpd.read_file(aoi).to_crs(3035).total_bounds
            if not (rb.left <= b[0] and rb.bottom <= b[1] and rb.right >= b[2] and rb.top >= b[3]):
                log.warning(f"thermal raster {tuple(round(v) for v in rb)} does not cover "
                            f"{os.path.basename(aoi)} {tuple(round(v) for v in b)} - pixels outside "
                            f"the raster will be nodata")
    except Exception as exc:                      # a failed check must not stop the run
        log.warning(f"thermal coverage check skipped ({exc})")


def predict(args_predict):

    # pe_mode is only known after the checkpoint config is merged - see below
    preprocess_params = load_preprocess_settings(os.path.dirname(args_predict["model_path"]))
    preprocess_params["aois"] = args_predict["aois"]

    if args_predict["years"] == None:
        preprocess_params["years"] = [int(re.search(r'(\d{4})', os.path.basename(f)).group(1)) for f in preprocess_params["aois"] if re.search(r'(\d{4})', os.path.basename(f))]
    else:
        preprocess_params["years"] = args_predict["years"]

    time_range = preprocess_params["time_range"]
    preprocess_params["date_ranges"] = [f"{year - int(time_range[0])}-{time_range[1]} {year}-{time_range[1]}" for year in preprocess_params["years"]]
    preprocess_params["hold"] = False
    preprocess_params["NTHREAD_READ"] = int(args_predict.get("nthread_read", 3))
    preprocess_params["NTHREAD_COMPUTE"] = int(args_predict.get("nthread_compute", 3))
    preprocess_params["NTHREAD_WRITE"] = int(args_predict.get("nthread_write", 6))
    preprocess_params["sample"] = False
    preprocess_params["project_name"] = args_predict["project_name"]
    preprocess_params["force_dir"] = args_predict["force_dir"]
    preprocess_params["process_folder"] = args_predict["process_folder"]

    args_predict["time_range"] = preprocess_params["time_range"]
    args_predict["feature_order"] = preprocess_params["feature_order"]

    scripts_skel = f"{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}/force/skel"
    temp_folder = preprocess_params['process_folder'] + "/temp"
    project_name = preprocess_params["project_name"]
    proc_folder = args_predict['process_folder'] + "/results"
    os.makedirs(f"{temp_folder}/{project_name}", exist_ok=True)
    if not log.handlers:                       # idempotent bei mehrfachem Aufruf
        fh = logging.FileHandler(f"{temp_folder}/{project_name}/predict.log")
        fh.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%d.%m %H:%M:%S"))
        log.addHandler(fh)
        ch = logging.StreamHandler()           # Warnungen zusätzlich auf die Konsole
        ch.setLevel(logging.WARNING)
        log.addHandler(ch)
        log.setLevel(logging.INFO)
    log.info(f"run start: project={args_predict['project_name']}, aois={len(preprocess_params['aois'])}")
    hyp = load_hyperparametersplus(os.path.dirname(args_predict["model_path"]))
    run_keys = {k: args_predict[k] for k in
                ("project_name", "process_folder", "force_dir", "aois", "years",
                 "model_path", "model_path2", "model_path3", "reference_folder",
                 "chunksize", "tmp_cleanup", "probability", "thermal_time_prediction",
                 "hlg_output_std", "clip_below", "clip_above", "pe_mode")
                if k in args_predict}
    args_predict.update(hyp)
    args_predict.update(run_keys)
    sanitize_response_normalization(args_predict)
    args_predict.setdefault("profile", False)

    ###LOADING MODEL
    args_predict['store'] = os.path.dirname(args_predict['model_path'])
    model_path = args_predict['model_path']
    model = load_model(model_path, args_predict)
    if args_predict.get("decoder_override"):
        log.info(f"decoder: checkpoint={args_predict['decoder']} -> override={args_predict['decoder_override']}")
        args_predict["decoder"] = args_predict["decoder_override"]
    # now pe_mode comes from the checkpoint's model_config
    pe_mode = args_predict.get("pe_mode", "calendar")
    if pe_mode in ("thermal", "thermal_hybrid") and args_predict["thermal_time_prediction"] is None:
        raise ValueError(
            f"checkpoint was trained with pe_mode='{pe_mode}' but no thermal raster given")
    if pe_mode == "calendar" and args_predict["thermal_time_prediction"] is not None:
        print("WARNING: pe_mode='calendar' - thermal raster given but unused")
    log.info(f"Applying Transformer Model with pe_mode='{pe_mode}', "
             f"pe_combine='{args_predict.get('pe_combine', 'add')}'")
    args_predict['hl_gauss'] = build_hl_gauss(args_predict)
    if args_predict["thermal_time_prediction"] is not None:
        warn_thermal_coverage(args_predict["thermal_time_prediction"], preprocess_params["aois"])
    model2 = None

    if args_predict['model_path2'] is not None:
        args_predict2 = args_predict.copy()
        hyp = load_hyperparametersplus(os.path.dirname(args_predict2["model_path2"]))
        run_keys = {k: args_predict2[k] for k in
                    ("project_name", "process_folder", "force_dir", "aois", "years",
                     "model_path", "model_path2", "model_path3", "reference_folder",
                     "chunksize", "tmp_cleanup", "probability", "thermal_time_prediction",
                     "hlg_output_std", "clip_below", "clip_above", "pe_mode")
                    if k in args_predict2}
        args_predict2.update(hyp)
        args_predict2.update(run_keys)
        sanitize_response_normalization(args_predict2)
        model_path2 = args_predict2['model_path2']
        args_predict2['store'] = os.path.dirname(model_path2)
        check_same_preprocessing(os.path.dirname(model_path), os.path.dirname(model_path2))
        model2 = load_model(model_path2,args_predict2)
        if args_predict2.get("decoder_override"):
            log.info(f"decoder: checkpoint={args_predict2['decoder']} -> override={args_predict2['decoder_override']}")
            args_predict2["decoder"] = args_predict2["decoder_override"]
        args_predict2['hl_gauss'] = build_hl_gauss(args_predict2)
    if (args_predict['model_path2'] is not None) and (args_predict['model_path3'] is not None):
        args_predict3 = args_predict.copy()
        hyp = load_hyperparametersplus(os.path.dirname(args_predict3["model_path3"]))
        run_keys = {k: args_predict3[k] for k in
                    ("project_name", "process_folder", "force_dir", "aois", "years",
                     "model_path", "model_path2", "model_path3", "reference_folder",
                     "chunksize", "tmp_cleanup", "probability", "thermal_time_prediction",
                     "hlg_output_std", "clip_below", "clip_above", "pe_mode")
                    if k in args_predict3}
        args_predict3.update(hyp)
        args_predict3.update(run_keys)
        sanitize_response_normalization(args_predict3)
        model_path3 = args_predict3['model_path3']
        args_predict3['store'] = os.path.dirname(model_path3)
        check_same_preprocessing(os.path.dirname(model_path), os.path.dirname(model_path3))
        model3 = load_model(model_path3,args_predict3)
        if args_predict3.get("decoder_override"):
            log.info(f"decoder: checkpoint={args_predict3['decoder']} -> override={args_predict3['decoder_override']}")
            args_predict3["decoder"] = args_predict3["decoder_override"]
        args_predict3['hl_gauss'] = build_hl_gauss(args_predict3)

    # Save preprocessing settings for prediction
    os.makedirs(f'{temp_folder}/{project_name}/FORCE', exist_ok=True)
    # List of keys you want to save
    keys_to_save = ["time_range","Interpolation","INT_DAY","Sensors","Indices","SPECTRAL_ADJUST","INTERPOLATE","ABOVE_NOISE","BELOW_NOISE","NTHREAD_READ","NTHREAD_COMPUTE","NTHREAD_WRITE","BLOCK_SIZE","band_names","start_doy_month","feature_order","thermal_time","SCREEN_QAI","FORCE_IMAGE"]  # replace these with the actual keys you want to save
    # Create a new dictionary with only the specified keys
    preprocess_params["SCREEN_QAI"] = SCREEN_QAI
    preprocess_params["FORCE_IMAGE"] = FORCE_IMAGE
    filtered_params = {key: preprocess_params[key] for key in keys_to_save if key in preprocess_params}
    # Save the filtered dictionary to the JSON file
    with open(f"{temp_folder}/{project_name}/preprocess_settings.json", 'w') as file:
        json.dump(filtered_params, file, indent=4)

    subprocess.run(['sudo', 'chmod', '-R', '777', f"{Path(scripts_skel).parent}"])
    startzeit = time.time()
    if not args_predict['reference_folder']:
        for aoi,DATE_RANGE in zip(preprocess_params["aois"], preprocess_params["date_ranges"]):
            log.info(f"INFERENCE FOR {aoi} WITHIN TIME RANGE {DATE_RANGE}")

            X_TILES, Y_TILES, aoi = force_class_pre(preprocess_params, aoi)

            for idx, (X_TILE, Y_TILE) in enumerate(tqdm(zip(X_TILES, Y_TILES), total=len(X_TILES), desc="Overall Progress (Processing FORCE Tiles)", position=0, leave=True)):
                basename = os.path.basename(aoi)
                tile_name = f"X{X_TILE:04d}_Y{Y_TILE:04d}"
                args_predict['folder_path'] = f"{temp_folder}/{args_predict['project_name']}/FORCE/{basename}/tiles_tss/{tile_name}"


                last_iteration = (idx == len(X_TILES) - 1)
                done = [f"{args_predict['folder_path']}/predicted1.tif"]
                if args_predict['model_path2'] is not None:
                    done.append(f"{args_predict['folder_path']}/predicted2.tif")
                if all(os.path.exists(f) for f in done):
                    log.info(f"[{tile_name}] already predicted - skipped")
                    continue

                t0 = time.time()
                tss_present = glob.glob(f"{args_predict['folder_path']}/*{args_predict['feature_order'][0]}_*.tif")
                if not tss_present:
                    force_class(preprocess_params, aoi, DATE_RANGE, X_TILE, Y_TILE)
                    if not glob.glob(f"{args_predict['folder_path']}/*{args_predict['feature_order'][0]}_*.tif"):
                        log.warning(f"[{tile_name}] FORCE produced no TSS output - skipped")
                        continue
                t_force = time.time() - t0

                if not os.path.exists(args_predict['folder_path']):
                    continue


                if last_iteration:
                    # create hw_monitor output dir if it doesn't exist
                    drive_name = None
                    Path(os.path.dirname(args_predict['model_path']) + '/hw_monitor').mkdir(parents=True, exist_ok=True)
                    hw_predict_logs_file = os.path.dirname(args_predict['model_path']) + '/hw_monitor/hw_monitor_predict.csv'
                    # Instantiate monitor with a 1-second delay between updates
                    hwmon_p = HWMonitor(1, hw_predict_logs_file, drive_name)
                    hwmon_p.start()
                    hwmon_p.start_averaging()

                tile = args_predict['folder_path']
                t0 = time.time()
                prediction = predict_singlegrid(model, tile, args_predict)
                t_pred = time.time() - t0
                reshape_and_save(prediction, tile, args_predict)
                log.info(f"[{tile_name}] FORCE {t_force/60:.1f} min | predict {t_pred/60:.1f} min")
                os.rename(f"{args_predict['folder_path']}/predicted.tif",f"{args_predict['folder_path']}/predicted1.tif")
                if args_predict['model_path2'] is not None:
                    prediction = predict_singlegrid(model2, tile, args_predict2)
                    reshape_and_save(prediction, tile, args_predict2)
                    os.rename(f"{args_predict['folder_path']}/predicted.tif", f"{args_predict['folder_path']}/predicted2.tif")
                if (args_predict['model_path2'] is not None) and (args_predict['model_path3'] is not None):
                    prediction = predict_singlegrid(model3, tile, args_predict3)
                    reshape_and_save(prediction, tile, args_predict3)
                    os.rename(f"{args_predict['folder_path']}/predicted.tif", f"{args_predict['folder_path']}/predicted3.tif")

                if args_predict["tmp_cleanup"] == True:
                    for f in os.listdir(args_predict['folder_path']):
                        if (f != "predicted1.tif") and (f != "predicted2.tif") and (f != "predicted3.tif"):
                            os.remove(os.path.join(args_predict['folder_path'], f))

                if last_iteration:
                    time.sleep(1)
                    hwmon_p.stop_averaging()
                    avgs = hwmon_p.get_averages()
                    squeezed = squeeze_hw_info(avgs)
                    mean_data = {key: round(value, 1) for key, value in squeezed.items() if "mean" in key}
                    hwmon_p.stop()
                    #print(f"##################\nMean Values Hardware Monitoring (Last Tile):\n{mean_data}\n##################")

            files = glob.glob(f"{temp_folder}/{args_predict['project_name']}/FORCE/{basename}/tiles_tss/X*/predicted1.tif")
            output_filename = f"{proc_folder}/{args_predict['project_name']}/{os.path.basename(aoi.replace('.shp','.tif'))}"
            mosaic_rasters(files, output_filename, args_predict)
            
            if args_predict['model_path2'] is not None:
                files2 = glob.glob(f"{temp_folder}/{args_predict['project_name']}/FORCE/{basename}/tiles_tss/X*/predicted2.tif")
                output_filename2 = f"{proc_folder}/{args_predict['project_name']}/{os.path.basename(aoi.replace('.shp','_2.tif'))}"
                mosaic_rasters(files2, output_filename2, args_predict2)
            if (args_predict['model_path2'] is not None) and (args_predict['model_path3'] is not None):
                files2 = glob.glob(f"{temp_folder}/{args_predict['project_name']}/FORCE/{basename}/tiles_tss/X*/predicted3.tif")
                output_filename2 = f"{proc_folder}/{args_predict['project_name']}/{os.path.basename(aoi.replace('.shp','_3.tif'))}"
                mosaic_rasters(files2, output_filename2, args_predict3)

    else:
        predict_csv(model,args_predict)
    endzeit = time.time()
    log.info(f"Processing beendet nach {(endzeit - startzeit) / 60:.1f} Minuten")


def end_padding(batch_tensor, doy_tensor, thermal_tensor=None, valid=None):
    ###################################################################################
    ###################################################################################
    # valid: B x T bool from the NoData flags of the source rasters, True = every band
    # has a value. Same rule as dropna(how='any') in class_run.py. Without it, fall
    # back to the legacy value heuristic (any non-zero band counts as an observation).
    if valid is None:
        non_zero_mask_pad = torch.any(batch_tensor != 0, dim=1)  # Shape: [batch_size, seq_len]
    else:
        non_zero_mask_pad = valid.to(batch_tensor.device)
    # Convert the boolean mask to integers for sorting (True -> 1, False -> 0)
    # Count the number of non-zero time steps for each sample
    non_zero_counts = non_zero_mask_pad.sum(dim=1)  # Shape: [batch_size]
    # Get indices that sort non-zero time steps to the front
    _, indices = torch.sort(non_zero_mask_pad.int(), descending=True, dim=1, stable=True)
    # Expand indices to match the dimensions of batch_tensor for gathering
    indices_expanded = indices.unsqueeze(1).expand(-1, batch_tensor.size(1),
                                                   -1)  # Shape: [batch_size, features, seq_len]
    # Rearrange batch_tensor to move zeros to the end along the sequence dimension
    batch_tensor = torch.gather(batch_tensor, dim=2, index=indices_expanded)
    # Rearrange doy_tensor and thermal_tensor similarly
    doy_tensor = torch.gather(doy_tensor, dim=1, index=indices)
    # Now, set the padding positions in doy_tensor and thermal_tensor to zeros
    batch_size, seq_len = doy_tensor.shape
    device = doy_tensor.device
    # Create a tensor of sequence indices
    seq_indices = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size,
                                                                           -1)  # Shape: [batch_size, seq_len]
    # Expand non_zero_counts to match seq_len
    non_zero_counts_expanded = non_zero_counts.unsqueeze(1).expand(-1, seq_len)  # Shape: [batch_size, seq_len]
    # Create a mask where positions beyond non_zero_counts are padding positions
    padding_mask = seq_indices >= non_zero_counts_expanded  # Shape: [batch_size, seq_len]
    # Set the padding positions in doy_tensor and thermal_tensor to zeros
    doy_tensor[padding_mask] = 0  # Use your desired padding value if different
    if thermal_tensor is not None:
        if thermal_tensor.dim() == 3:  # B x T x C (pe_mode="thermal")
            idx3 = indices.unsqueeze(-1).expand(-1, -1, thermal_tensor.size(2))
            thermal_tensor = torch.gather(thermal_tensor, dim=1, index=idx3)
            thermal_tensor[padding_mask] = 0  # broadcasts over C
        else:  # B x T
            thermal_tensor = torch.gather(thermal_tensor, dim=1, index=indices)
            thermal_tensor[padding_mask] = 0
    ###################################################################################
    valid_mask = ~padding_mask                      # B x T, True = real observation
    return batch_tensor, doy_tensor, thermal_tensor, valid_mask


def mosaic_rasters(input_files, output_filename, args_predict=None):
    """Mosaic aligned tiles into one BigTIFF by writing each tile into its window.
    Never holds the full mosaic in memory. Tiles must share CRS, resolution and grid
    alignment (FORCE tiles do). If the tiles are float32 and args_predict asks for an
    integer output_dtype, the conversion happens here - useful for tiles written before
    the setting existed."""
    from rasterio.windows import from_bounds
    srcs = [rasterio.open(fp) for fp in input_files]
    try:
        res = srcs[0].res
        left   = min(s.bounds.left   for s in srcs)
        bottom = min(s.bounds.bottom for s in srcs)
        right  = max(s.bounds.right  for s in srcs)
        top    = max(s.bounds.top    for s in srcs)
        width  = int(round((right - left) / res[0]))
        height = int(round((top - bottom) / res[1]))
        meta = srcs[0].meta.copy()
        convert = None
        out_dtype = str((args_predict or {}).get("output_dtype", "")).lower()
        if out_dtype in ("uint8", "uint16") and not np.issubdtype(np.dtype(meta["dtype"]), np.integer):
            nodata = 255 if out_dtype == "uint8" else 65535
            v_max = float((args_predict or {}).get("v_max", 1.0))
            scale = (args_predict or {}).get("output_scale")
            if scale is None:
                scale = next((s for s in (10000, 1000, 100, 10, 1) if v_max * s <= nodata - 1), None)
            if scale is None or v_max * scale > nodata - 1:
                raise ValueError(f"output_scale={scale} x v_max={v_max} exceeds {out_dtype} range")
            src_nodata = srcs[0].nodata if srcs[0].nodata is not None else -9999
            convert = (out_dtype, float(scale), nodata, src_nodata)
            meta.update(dtype=out_dtype, nodata=nodata)
            log.info(f"mosaic converts float tiles -> {out_dtype}, scale x{scale:g}, nodata {nodata}")
        is_int = np.issubdtype(np.dtype(meta["dtype"]), np.integer)
        meta.update(driver="GTiff", height=height, width=width,
                    transform=rasterio.transform.from_origin(left, top, res[0], res[1]),
                    compress="lzw", predictor=2 if is_int else 3,
                    tiled=True, blockxsize=512, blockysize=512, BIGTIFF="YES")
        os.makedirs(os.path.dirname(output_filename), exist_ok=True)
        with rasterio.open(output_filename, "w", **meta) as dst:
            if convert:
                dst.scales = [1.0 / convert[1]] * meta["count"]
            elif srcs[0].scales and any(sc != 1.0 for sc in srcs[0].scales):
                dst.scales = srcs[0].scales                # keep the scaling from the tiles
            for s in tqdm(srcs, desc="mosaic", leave=False):
                win = from_bounds(*s.bounds, transform=dst.transform).round_offsets().round_lengths()
                data = s.read()
                if convert:
                    out_dtype, scale, nodata, src_nodata = convert
                    conv = np.full(data.shape, nodata, dtype=out_dtype)
                    valid = data != src_nodata
                    conv[valid] = np.clip(np.round(data[valid] * scale), 0, nodata - 1).astype(out_dtype)
                    data = conv
                dst.write(data, window=win)
        log.info(f"mosaic written: {output_filename} ({height} x {width}, {meta['dtype']})")
    finally:
        for s in srcs:
            s.close()

def load_model(model_path,args):

    # Load a PyTorch model from the given path
    install_legacy_pickle_compat()
    saved_state = torch.load(model_path, map_location="cpu", weights_only=False)
    model_state_dict = saved_state["model_state"]
    merge_model_config(args, saved_state.get("model_config"))
    args.setdefault("pooling", "max")
    cfg = saved_state.get("model_config") or {}
    log.info(f"Loaded model_config: {cfg}")
    if "doy_start" in cfg and args.get("time_range"):
        try:
            derived = datetime.datetime.strptime(str(args["time_range"][1]), "%m-%d").timetuple().tm_yday
            if derived != cfg["doy_start"]:
                raise ValueError(
                    f"doy_start mismatch: checkpoint={cfg['doy_start']}, "
                    f"time_range implies {derived}. Training and prediction windows differ.")
        except ValueError as exc:
            if "mismatch" in str(exc):
                raise
    if (saved_state.get("model_config") or {}).get("nclasses") is None:
        args['nclasses'] = saved_state.get("nclasses", args.get("nclasses"))
    args['seqlength'] = saved_state.get("sequencelength", args.get('seqlength'))
    args['input_dims'] = saved_state.get("ndims", args.get("input_dims"))
    log.info(f"Input Dims: {args['input_dims']}, Prediction Classes: {args['nclasses']}")
    model = getModel(args)

    model.load_state_dict(model_state_dict)

    model.eval()  # Set the model to evaluation mode
    return model

# Function to match and load necessary thermal bands based on doa_dates, spatial extent, and resample them
def load_and_resample_thermal_data(thermal_file_path, bands_data_extent, bands_data_res, doa_dates):
    """
    Matches necessary thermal bands based on doa_dates, loads and resamples thermal data to match the spatial
    extent and resolution of the bands_data.

    Parameters:
    - thermal_file_path (str): Path to the thermal raster dataset.
    - bands_data_extent (tuple): The spatial extent (min_x, min_y, max_x, max_y) of the bands_data.
    - bands_data_res (float): The spatial resolution of the bands_data.
    - doa_dates (list): List of acquisition dates in '%Y%m%d' format for the bands_data.

    Returns:
    - resampled_thermal_data (numpy.ndarray): The resampled thermal data that matches bands_data's extent and resolution.
    - resampled_transform (Affine): The affine transform of the resampled thermal data.
    """
    from shapely.geometry import box
    # Convert doa_dates into a set for quick lookup
    required_dates = [datetime.datetime.strptime(str(date), '%Y-%m-%d %H:%M:%S').strftime('%Y%m%d') for date in doa_dates]

    from collections import defaultdict

    with rasterio.open(thermal_file_path) as thermal_dataset:
        # Create reverse map from date -> list of bands
        date_to_bands = defaultdict(list)
        for i, desc in enumerate(thermal_dataset.descriptions):
            date_to_bands[desc].append(i + 1)

        matched_bands = [date_to_bands[date][0] if date_to_bands[date] else None
                         for date in required_dates]
        missing = [d for d, b in zip(required_dates, matched_bands) if b is None]
        if missing:
            raise ValueError(
                f"thermal raster has no band for {len(missing)} required dates, "
                f"e.g. {missing[:5]}")

        # Check the nodata value of the thermal dataset
        nodata_value = thermal_dataset.nodata

        # Convert the bounding box (extent) to a Shapely geometry polygon
        min_x, min_y, max_x, max_y = bands_data_extent
        geometry = [box(min_x, min_y, max_x, max_y)]  # Create a polygon from the bounding box

        resampled_height = int(round((bands_data_extent[3] - bands_data_extent[1]) / bands_data_res))
        resampled_width = int(round((bands_data_extent[2] - bands_data_extent[0]) / bands_data_res))
        try:
            thermal_data, thermal_transform = mask(thermal_dataset, geometry, crop=True, indexes=matched_bands, all_touched=True, nodata=nodata_value)
        except ValueError:
            # window lies entirely outside the GDD raster: every pixel becomes nodata
            return (np.zeros((len(matched_bands), resampled_height, resampled_width), dtype=np.float32),
                    np.zeros((resampled_height, resampled_width), dtype=bool))

        # Create an empty array to hold the resampled thermal data
        resampled_thermal_data = np.empty((len(matched_bands), resampled_height, resampled_width), dtype=np.float32)
        # Resample the cropped thermal data to match the resolution of bands_data
        reproject(
            source=thermal_data,
            destination=resampled_thermal_data,
            src_transform=thermal_transform,
            src_crs=thermal_dataset.crs,
            dst_transform=rasterio.transform.from_bounds(*bands_data_extent, resampled_width, resampled_height),
            dst_crs=thermal_dataset.crs,
            resampling=Resampling.nearest,
            src_nodata=nodata_value,  # Specify the nodata value to ignore it during reprojection
            dst_nodata=nodata_value   # Set the destination nodata value to the same, or None if no nodata
        )

        # pixels with a missing thermal value at ANY date are not predicted (nodata in
        # the output) - the same rule as training, which drops such samples. Typical for
        # tiles that cross the border of the GDD raster.
        thermal_valid = np.ones((resampled_height, resampled_width), dtype=bool)
        if nodata_value is not None:
            thermal_valid = ~np.any(resampled_thermal_data == nodata_value, axis=0)
            if (~thermal_valid).any():
                resampled_thermal_data[:, ~thermal_valid] = 0     # keep the tensor finite

    return resampled_thermal_data, thermal_valid


def read_tif_files(folder_path, order, year, month, day, thermal_dataset=None, window=None):
    """
    Reads all bands directly into a preallocated array.
    Return value: bands_data with shape [num_bands, T, H, W]
    """
    bands_data = None
    valid = None    
    bands_data_transform = None
    bands_data_res = None
    timestamp = None
    src_dtype = None

    for i, band in enumerate(order):
        file_pattern = os.path.join(folder_path, f"*{band}_*.tif")
        file_list = glob.glob(file_pattern)

        if len(file_list) == 0:
            raise FileNotFoundError(f"No file found for pattern {file_pattern}")

        file_path = file_list[0]

        with rasterio.open(file_path) as src:
            if bands_data is None:
                # Allocate once, when shape and data type is known
                src_dtype = src.dtypes[0]
                if window is not None:
                    h, w = int(window.height), int(window.width)
                else:
                    h, w = src.height, src.width

                bands_data = np.empty((len(order), src.count, h, w), dtype=src_dtype)
                valid = np.ones((src.count, h, w), dtype=bool)
                bands_data_transform = (
                    src.window_transform(window) if window is not None else src.transform
                )
                bands_data_res = src.res[0]

            # Read directly into the target "slab" for every band - o intermediate array
            if window is not None:
                src.read(out=bands_data[i], window=window)
            else:
                src.read(out=bands_data[i])

            # record NoData BEFORE zero-filling: a timestep with any missing band is
            # not a complete acquisition (FORCE TSA outlier screening is per band)
            nodata = bands_data[i] == -9999
            valid &= ~nodata
            bands_data[i][nodata] = 0

            if i == len(order) - 1:
                timestamp = src.descriptions

    # Vectorized “YYYYMMDD” integer conversion
    date_only = np.fromiter((int(ts[:8]) for ts in timestamp), dtype=np.int32, count=len(timestamp))
    _, first_idx, counts = np.unique(date_only, return_index=True, return_counts=True)

    if counts.max() > 1:
        log.info("Duplicate timestamps detected - reducing to distinct daily values")
        keep = np.sort(first_idx)
        date_only = date_only[keep]
        bands_data = bands_data[:, keep, :, :]   # entlang T-Achse filtern (jetzt Achse 1)
        valid = valid[keep]

    date_only = date_only.tolist()
    doa_dates = [datetime.datetime.strptime(str(d), '%Y%m%d') for d in date_only]

    latest_year = max(doa_dates, key=lambda x: x.year).year
    start_date = datetime.datetime(latest_year - year, month, day)
    doy = [(doa_date - start_date).days + 1 for doa_date in doa_dates]

    # Compute spatial extent
    num_bands_out, T, height, width = bands_data.shape
    # pixel EDGES, not centres (transform.xy returns centres and would shift the
    # extent by half a pixel, mapping boundary pixels to the neighbouring GDD cell)
    bands_data_extent = tuple(rasterio.transform.array_bounds(height, width, bands_data_transform))

    thermal_grid = None
    if thermal_dataset is not None and not valid.any():
        # FORCE wrote no valid pixel in this window (outside the AOI mask) - nothing to
        # predict, so do not touch the thermal raster, which may not even cover it
        thermal_grid = np.zeros((T, height, width), dtype=np.float32)
    elif thermal_dataset is not None:
        resampled_thermal_data, thermal_valid = load_and_resample_thermal_data(
            thermal_dataset, bands_data_extent, bands_data_res, doa_dates
        )
        thermal_grid = resampled_thermal_data.astype(np.float32, copy=False)
        valid &= thermal_valid[None, :, :]        # no GDD -> no valid observation at all

    return bands_data, doy, thermal_grid, valid


def predict_singlegrid(model, tiles, args_predict):
    """Predict one FORCE tile folder. Returns [H*W, n_out] in row-major pixel order.

    The tile is read in horizontal row blocks (ROW_BLOCK rows each): a whole 3-year
    tile is bands x T x 3000 x 3000 int16 = 25+ GB, a 500-row block is a tenth of that.
    """
    order = args_predict["feature_order"]
    row_block = int(args_predict.get("row_block", ROW_BLOCK))
    first = glob.glob(os.path.join(tiles, f"*{order[0]}_*.tif"))
    if not first:
        raise FileNotFoundError(f"no *{order[0]}_*.tif in {tiles}")
    with rasterio.open(first[0]) as src:
        height, width = src.height, src.width
    windows = [rasterio.windows.Window(col_off=0, row_off=r0, width=width, height=min(row_block, height - r0))
               for r0 in range(0, height, row_block)]
    predictions = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(_read_window, tiles, args_predict, windows[0])
        for k in range(len(windows)):
            data, doy_single, data_thermal, valid = pending.result()
            if k + 1 < len(windows):
                pending = pool.submit(_read_window, tiles, args_predict, windows[k + 1])   # next block reads while this one predicts
            predictions.append(_predict_window(model, args_predict, data, doy_single, data_thermal, valid))
    return torch.cat(predictions, dim=0)


def _read_window(tiles, args_predict, window):
    """Read one row block and lay it out pixel-major. Runs in a background thread
    while the GPU works on the previous block - rasterio and numpy release the GIL."""
    order = args_predict["feature_order"]
    year = int(args_predict['time_range'][0])
    month = int(args_predict['time_range'][1].split('-')[0])
    day = int(args_predict['time_range'][1].split('-')[1])
    thermal_dataset = args_predict["thermal_time_prediction"]
    t0 = time.time()
    data, doy_single, thermal, valid = read_tif_files(
        tiles, order, year, month, day, thermal_dataset, window=window)

    num_bands, seq_len, height, width = data.shape
    XY = height * width
    valid = np.ascontiguousarray(np.transpose(valid.reshape(seq_len, XY), (1, 0)))         # [XY, T]
    data_thermal = None
    if thermal_dataset is not None:
        data_thermal = np.ascontiguousarray(np.transpose(thermal.reshape(seq_len, XY), (1, 0)))  # [XY, T]
    data = np.ascontiguousarray(np.transpose(data.reshape(num_bands, seq_len, XY), (2, 0, 1)))    # [XY, bands, T]
    if args_predict.get("profile"):
        log.info(f"  window rows {window.row_off}-{window.row_off + window.height}: read {time.time() - t0:.0f} s")
    if thermal_dataset is not None:
        n_dead = int((~valid.any(1)).sum())
        if n_dead:
            log.info(f"  window rows {window.row_off}-{window.row_off + window.height}: "
                     f"{n_dead} px without any valid obs (clouds or GDD)")
    return data, doy_single, data_thermal, valid


def _predict_window(model, args_predict, data, doy_single, data_thermal, valid):
    normalizing_factor = args_predict["norm_factor_features"]
    chunksize = args_predict["chunksize"]
    thermal_dataset = args_predict["thermal_time_prediction"]

    # Move model to the appropriate device
    device = next(model.parameters()).device

    # process pixels in order of decreasing valid-observation count, so that each
    # chunk holds similar sequence lengths and the truncation to max(valid) bites
    n_valid = valid.sum(1)
    order = np.argsort(-n_valid, kind="stable")

    # every pixel of a tile shares the same acquisition dates: build the row once on
    # the device instead of np.tile-ing (chunksize x T) int64 per chunk and shipping it
    doy_row = torch.as_tensor(np.asarray(doy_single), dtype=torch.long, device=device)


    if args_predict["response"] == "classification" and args_predict["probability"] is True:
        cls = len(args_predict["classes_lst"])
        dtype_out = torch.float32
        fill_value = -9999
    elif args_predict["response"] == "classification" and args_predict["probability"] == "top_3":
        cls = 6
        dtype_out = torch.uint8
        fill_value = 255
    elif args_predict["response"] == "classification" and args_predict["probability"] is False:
        cls = 1
        dtype_out = torch.uint8
        fill_value = 255
    else:  # regression
        cls = 1
        if args_predict.get("hlg_output_std") and args_predict.get("hl_gauss") is not None:
            cls += 1
        dtype_out = torch.float32
        fill_value = -9999

    # filled in pixel order via `order`, so the result is row-major again
    result = torch.full((data.shape[0], cls), fill_value, dtype=dtype_out)

    profile = bool(args_predict.get("profile"))
    if profile:
        log.info(f"  T={valid.shape[1]}, valid/pixel mean {n_valid.mean():.0f}, max {n_valid.max()}, "
                 f"chunk maxima {[int(n_valid[order[i:i+chunksize]].max()) for i in range(0, len(order), chunksize)][:6]}")
    t_host = t_gpu = t_back = 0.0
    with torch.inference_mode():
        for i in tqdm(range(0, data.shape[0], chunksize), desc=f"Predicting FORCE Tile with Chunksize {chunksize}", position=0, leave=False):
            ts = time.time()
            idx = order[i:i + chunksize]
            batch = data[idx]                              # int16, sorted by length
            batch_valid = valid[idx]                       # [chunk, T] bool
            batch_valid = batch_valid & np.any(batch != 0, axis=1)
            if thermal_dataset is not None:
                batch_thermal = data_thermal[idx]
            non_zero_mask = batch_valid.sum(axis=1) >= MIN_OBS

            if not np.any(non_zero_mask):
                batch_predictions = torch.full((batch.shape[0], cls), fill_value, dtype=dtype_out, device=device)
            else:
                # ship the raw int16 and scale on the GPU: multiplying by a python
                # float on the host promotes the array to float64 and quadruples the
                # transfer (312 MB instead of 78 MB per chunk at chunksize 25000)
                batch_tensor = torch.from_numpy(batch[non_zero_mask]).to(
                    device, non_blocking=True).float() * normalizing_factor
                doy_tensor = doy_row.unsqueeze(0).expand(
                    batch_tensor.size(0), -1).contiguous()
                valid_tensor = torch.from_numpy(
                    np.ascontiguousarray(batch_valid[non_zero_mask])).to(device)
                if thermal_dataset is not None:
                    batch_thermal = batch_thermal[non_zero_mask]
                    if args_predict.get("pe_mode") == "thermal":
                        batch_thermal = add_cumulative_channel(batch_thermal)
                    thermal_tensor = torch.from_numpy(
                        np.ascontiguousarray(batch_thermal)).to(
                        device, dtype=torch.float32, non_blocking=True)
                    batch_tensor, doy_tensor, thermal_tensor, valid_mask = end_padding(
                        batch_tensor, doy_tensor, thermal_tensor, valid=valid_tensor)
                else:
                    thermal_tensor = None
                    batch_tensor, doy_tensor, _, valid_mask = end_padding(batch_tensor, doy_tensor, valid=valid_tensor)
                if profile:
                    if device.type == "cuda": 
                        torch.cuda.synchronize(); t_host += time.time() - ts
                # drop trailing padding: end_padding moved the valid observations to
                # the front, PE and mask depend on values, not positions
                L = int(valid_mask.sum(1).max())
                batch_tensor = batch_tensor[:, :, :L]
                doy_tensor = doy_tensor[:, :L]
                valid_mask = valid_mask[:, :L]
                if thermal_tensor is not None:
                    thermal_tensor = thermal_tensor[:, :L]

                hl = args_predict.get("hl_gauss")
                if hl is not None:
                    hl.to(device)
                ts = time.time()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model(batch_tensor, doy_tensor, thermal_tensor, valid_mask)
                out = out[0].float()
                dist_std = None
                if args_predict["response"] != "classification" and hl is not None:
                    dist_std = hl.spread(out).unsqueeze(1)
                    out = hl.decode(out).unsqueeze(1)
                predictions_non_zero = out

                # Handle normalization response factor
                norm_factor_response = args_predict.get("norm_factor_response")
                if norm_factor_response == "log10":
                    predictions_non_zero = torch.pow(10, predictions_non_zero) - 1
                elif norm_factor_response is not None and norm_factor_response != 0:
                    predictions_non_zero = predictions_non_zero / norm_factor_response

                if args_predict["response"] != "classification":
                    # band 1 only - the spread bands stay untouched
                    predictions_non_zero = apply_clipping(predictions_non_zero, args_predict)

                    if args_predict.get("hlg_output_std") and dist_std is not None:
                        predictions_non_zero = torch.cat(
                            [predictions_non_zero, dist_std], dim=1)


                if args_predict["response"] == "classification":
                    if args_predict["probability"] is True:
                        probs = torch.softmax(predictions_non_zero, dim=1)
                        predictions_non_zero = probs
                    elif args_predict["probability"] == "top_3":
                        probs = torch.softmax(predictions_non_zero, dim=1)
                        top_probs, top_classes = torch.topk(probs, k=3, dim=1)

                        # scale probability to a value between 0-100
                        #top_probs = torch.round(top_probs * 100)
                        top_probs = torch.round(top_probs * 100).to(dtype_out)
                        top_classes = top_classes.to(dtype_out)
                        # [class1, prob1, class2, prob2, class3, prob3]
                        predictions_non_zero = torch.empty(
                            (probs.shape[0], 6),
                            dtype=dtype_out,
                            device=device
                        )
                        predictions_non_zero[:, 0] = top_classes[:, 0]#.to(torch.int16)
                        predictions_non_zero[:, 1] = top_probs[:, 0]#.to(torch.int16)
                        predictions_non_zero[:, 2] = top_classes[:, 1]#.to(torch.int16)
                        predictions_non_zero[:, 3] = top_probs[:, 1]#.to(torch.int16)
                        predictions_non_zero[:, 4] = top_classes[:, 2]#.to(torch.int16)
                        predictions_non_zero[:, 5] = top_probs[:, 2]#.to(torch.int16)
                    else:
                        predictions_non_zero = torch.argmax(
                            predictions_non_zero, dim=1
                        ).unsqueeze(1).to(dtype_out)

                batch_predictions = torch.full((batch.shape[0], *predictions_non_zero.shape[1:]), fill_value, dtype=predictions_non_zero.dtype, device=device)
                batch_predictions[non_zero_mask] = predictions_non_zero
                if profile:
                    if device.type == "cuda": 
                        torch.cuda.synchronize(); t_gpu += time.time() - ts
            ts = time.time()
            result[torch.from_numpy(idx)] = batch_predictions.cpu().to(result.dtype)
            t_back += time.time() - ts
    if profile:
        log.info(f"  host {t_host:.0f} s | gpu {t_gpu:.0f} s | back {t_back:.0f} s")
    return result


def reshape_and_save(predictions, tiles, args_predict):

    num_bands = predictions.shape[1]

    existing_tif_path = glob.glob(os.path.join(tiles, "*.tif"))[0]

    with rasterio.open(existing_tif_path) as src:
        metadata = src.meta.copy()
        height, width = src.height, src.width

    # shape comes from the source raster, never from a fixed tile size
    if predictions.shape[0] != height * width:
        raise ValueError(f"{predictions.shape[0]} predictions for a {height}x{width} raster")
    if num_bands > 1:
        reshaped_predictions = predictions.reshape(height, width, num_bands).cpu().numpy()
        reshaped_predictions = reshaped_predictions.transpose((2, 0, 1))
    else:
        reshaped_predictions = predictions.reshape(height, width).cpu().numpy()

    if args_predict["response"] == "classification" and args_predict["probability"] is False:
        reshaped_predictions = reshaped_predictions.astype("uint8")
        metadata.update(dtype=rasterio.uint8, count=1, nodata=255)
    elif args_predict["response"] == "classification" and args_predict["probability"] is True:
        reshaped_predictions = reshaped_predictions.astype("float32")
        metadata.update(dtype=rasterio.float32, count=num_bands, nodata=-9999)
    elif args_predict["response"] == "classification" and args_predict["probability"] == "top_3":
        reshaped_predictions = reshaped_predictions.astype("uint8")
        metadata.update(dtype=rasterio.uint8, count=num_bands, nodata=255)
    else:  # regression
        out_dtype = str(args_predict.get("output_dtype", "float32")).lower()
        if out_dtype in ("uint8", "uint16"):
            v_min = float(args_predict.get("v_min", 0.0)); v_max = float(args_predict.get("v_max", 1.0))
            if v_min < 0:
                raise ValueError(f"output_dtype={out_dtype} needs v_min >= 0, got {v_min} - use float32")
            nodata = 255 if out_dtype == "uint8" else 65535
            scale = args_predict.get("output_scale")
            if scale is None:                         # auto: finest decimal scale that fits
                scale = next((s for s in (10000, 1000, 100, 10, 1) if v_max * s <= nodata - 1), None)
            if scale is None or v_max * scale > nodata - 1:
                raise ValueError(f"output_scale={scale} x v_max={v_max} exceeds {out_dtype} range")
            pred = reshaped_predictions if num_bands > 1 else reshaped_predictions[None]   # bands-first
            out = np.full(pred.shape, nodata, dtype=out_dtype)
            valid = pred != -9999
            out[valid] = np.clip(np.round(pred[valid] * scale), 0, nodata - 1).astype(out_dtype)
            reshaped_predictions = out if num_bands > 1 else out[0]
            metadata.update(dtype=out_dtype, count=num_bands, nodata=nodata)
            metadata["_scales"] = [1.0 / scale] * num_bands
            log.info(f"output {out_dtype}, scale x{scale} (step {1/scale:g}), nodata {nodata}")
        else:
            reshaped_predictions = reshaped_predictions.astype("float32")
            metadata.update(dtype=rasterio.float32, count=num_bands, nodata=-9999)

    output_path = os.path.join(tiles, "predicted.tif")

    scales = metadata.pop("_scales", None)
    with rasterio.open(output_path, "w", **metadata) as dst:
        if scales:
            dst.scales = scales                    
        if num_bands == 1:
            dst.write(reshaped_predictions, 1)
        else:
            for band in range(num_bands):
                dst.write(reshaped_predictions[band], band + 1)

def load_hyperparametersplus(model_name):
    """
    Load the hyperparameters from a JSON file.
    """
    file_path = os.path.join(model_name, "hyperparameters.json")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"No hyperparameters file found at {file_path}")
    with open(file_path, 'r') as file:
        hyperparameters = json.load(file)
    return hyperparameters

def load_preprocess_settings(model_name):
    """
    Load the hyperparameters from a JSON file.
    """
    file_path = os.path.join(model_name, "preprocess_settings.json")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"No hyperparameters file found at {file_path}")
    with open(file_path, 'r') as file:
        hyperparameters = json.load(file)
    return hyperparameters


def predict_csv(model, args_predict):

    output_path = args_predict["reference_folder"]
    reference_folder = args_predict["reference_folder"]
    folder_path = os.path.join(reference_folder, "sepfiles/test/csv")
    meta_path = os.path.join(reference_folder, "meta.csv")


    order = args_predict["feature_order"]
    # Load metadata once
    metadata_df = pd.read_csv(meta_path).set_index("global_idx")

    # load device before loop
    device = next(model.parameters()).device

    # --- Get test csv ids ---
    test_ids = sorted(
        int(f.replace(".csv", ""))
        for f in os.listdir(folder_path)
        if f.endswith(".csv")
    )

    assert len(test_ids) > 0, "No test CSV files found!"

    predictions_df = pd.DataFrame()

    # Iterate over CSV files
    for global_idx in tqdm(test_ids, desc="Predicting test samples"):

        if global_idx not in metadata_df.index:
            continue  # should not happen

        row = metadata_df.loc[global_idx]
        csv_file_path = os.path.join(folder_path, f"{global_idx}.csv")

        # Read spectral data
        pixel_df = pd.read_csv(csv_file_path)

        # Extract relevant columns and normalize if necessary
        data = pixel_df[order].values
        doy = pixel_df['doy'].values

        # Preprocess data for the model
        data = data * args_predict['norm_factor_features']  # Normalize data
        data = torch.tensor(data, dtype=torch.float32).unsqueeze(0)  # Add batch dimension
        data = data.permute(0, 2, 1).to(device)   # This swaps the second and third dimensions

        doy = torch.tensor(doy, dtype=torch.long).unsqueeze(0).to(device)  # 1 x T
        if args_predict["thermal_time_prediction"] is not None:
            th = pixel_df["thermal"].values
            if args_predict.get("pe_mode") == "thermal":
                th = add_cumulative_channel(th)                # T -> T x 2
            thermal_data = torch.tensor(th, dtype=torch.float32).unsqueeze(0).to(device)
        else:
            thermal_data = None

        # every timestep in the CSV is a real observation
        valid_mask = torch.ones(1, doy.size(1), dtype=torch.bool, device=device)

        with torch.inference_mode():
            prediction = model(data, doy, thermal_data, valid_mask)[0]
            # classification
            if args_predict["response"] == "classification":
                # create column for every class and insert probability value
                if args_predict["probability"] is True:
                    probs = torch.softmax(prediction, dim=1).squeeze().cpu().numpy()
                    new_row_df = {
                        'x': row['x'],
                        'y': row['y'],
                        'label': pixel_df['label'].iloc[0],
                        'aoi': row['aoi']
                    }
                    for i, p in enumerate(probs):
                        new_row_df[f'prob_{i}'] = float(p)
                elif args_predict["probability"] == "top_3":
                    probs = torch.softmax(prediction, dim=1)
                    top_probs, top_classes = torch.topk(probs, k=3, dim=1)
                    top_probs = torch.round(top_probs * 100).to(torch.uint8)
                    top_classes = top_classes.to(torch.uint8)
                    new_row_df = {
                        'x': row['x'],
                        'y': row['y'],
                        'label': pixel_df['label'].iloc[0],
                        'pred_c1': int(top_classes[0, 0].item()),
                        'pred_p1': int(top_probs[0, 0].item()),
                        'pred_c2': int(top_classes[0, 1].item()),
                        'pred_p2': int(top_probs[0, 1].item()),
                        'pred_c3': int(top_classes[0, 2].item()),
                        'pred_p3': int(top_probs[0, 2].item()),
                        'aoi': row['aoi']
                    }
                else:
                    pred_class = torch.argmax(prediction, dim=1).item()
                    new_row_df = {
                        'x': row['x'],
                        'y': row['y'],
                        'label': int(pixel_df['label'].iloc[0]),
                        'prediction': int(pred_class),
                        'aoi': row['aoi']
                    }
            # Regression
            else:
                spread = None
                if args_predict.get("hl_gauss") is not None:
                    hl = args_predict["hl_gauss"]
                    hl.to(prediction.device)
                    spread = hl.spread(prediction).item()
                    prediction = hl.decode(prediction).item()
                else:
                    prediction = prediction.squeeze().item()

                if args_predict["norm_factor_response"] == "log10":
                    prediction = 10 ** prediction - 1  # Reverse log10(x + 1) using Python's scalar operations
                elif args_predict["norm_factor_response"] != None:
                    prediction = prediction / (args_predict["norm_factor_response"])

                v_min = float(args_predict.get("v_min", 0.0))
                v_max = float(args_predict.get("v_max", 1.0))
                span = v_max - v_min
                lo, hi = args_predict.get("clip_below"), args_predict.get("clip_above")
                if lo and prediction < v_min + float(lo) * span:
                    prediction = v_min
                if hi and prediction > v_max - float(hi) * span:
                    prediction = v_max

                # Create a DataFrame for the new row you want to add
                new_row = {
                    'x': row['x'],
                    'y': row['y'],
                    'label': pixel_df['label'].iloc[0],  # Assuming label is constant
                    'prediction': float(prediction),
                    'aoi': row['aoi'],
                }
                if spread is not None:
                    new_row['spread'] = float(spread)          # predicted uncertainty
                if 'std' in pixel_df.columns:
                    new_row['ref_std'] = float(pixel_df['std'].iloc[0])   # reference uncertainty
                new_row_df = pd.DataFrame([new_row])
        # Use concat to add the new row to predictions_df
        predictions_df = pd.concat([predictions_df, pd.DataFrame(new_row_df, index=[0])], ignore_index=True)
        #predictions_df = pd.concat([predictions_df, pd.DataFrame([new_row_df])], ignore_index=True)
    # Save predictions
    predictions_df.to_csv(os.path.join(output_path, "predictions.csv"), index=False)

    # Convert to a GeoDataFrame
    gdf = gpd.GeoDataFrame(
        predictions_df,
        geometry=[Point(xy) for xy in zip(predictions_df.x, predictions_df.y)],
        crs="EPSG:3035"  # Assuming original coordinates are in WGS84
    )

    # save as geopackage
    gdf.to_file(os.path.join(output_path, "predictions.gpkg"), driver="GPKG")
    return predictions_df