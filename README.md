# SITS Classification

Per-pixel classification and regression from Sentinel-2 image time series (SITS), built on the
[FORCE Time Series Framework](https://force-eo.readthedocs.io/en/latest/index.html).
The main model is a transformer encoder that consumes irregular, cloud-gapped time series
directly (no interpolation) and supports thermal time as positional encoding.


## 1. Installing
```
conda create --name SITSclass python==3.9
conda activate SITSclass
cd /path/to/repository/SITS_classification
pip install -r requirements.txt
sudo apt install xterm
```

Requirements:
- FORCE as Docker image, pinned to `davidfrantz/force:3.10.04` (`force/__init__.py`) →
  [How to install FORCE with Docker](https://force-eo.readthedocs.io/en/latest/setup/docker.html#docker).
  FORCE is called through `sudo docker run`; the user needs passwordless sudo, or membership
  in the `docker` group with the `sudo` removed in `force/`. FORCE runs headless by default;
  `hold=True` in `preprocess_params` opens each FORCE step in an `xterm` window that stays
  open for debugging and therefore needs a display (`apt-get install xterm`).
- A FORCE Level-2 datacube (Sentinel-2, EPSG:3035) mounted at `force_dir`.
- CUDA-capable GPU for training (developed on CUDA 11.4 / torch 2.0.1, see `requirements.txt`).
  Prediction and the tests also run on CPU.
- Thermal-time raster (daily cumulative growing degree days, EPSG:3035, one band per day
  with the date `YYYYMMDD` as band description), only if `pe_mode` uses thermal time.
  Based on interpolated DWD soil temperature ([source](https://opendata.dwd.de/climate_environment/CDC/grids_germany/daily/soil_temperature_5cm/)),
  download the current raster [here](https://cloud2.lup-umwelt.de/index.php/s/pM8FaSL5WgjP2PD).

Quick check that the installation works (no data, GPU or FORCE needed, ~2 min):

```
python -m pytest tests/ -q
```


## 2. Getting Started

### 2.1 Basics

Two entry points, executed in order. Parameters are set inside the scripts and documented there.
Both ship with the bundled test data (`tests/raw_data/`) as a runnable example.

<img src="img/folderstructure.png" width="650" height="700" />

- `class_main_1_train.py` – extract FORCE time series at the reference points and train a model
- `class_main_2_predict.py` – predict a map for an AOI with a trained model

<img src="img/flowchart.png" width="700" height="700" />

Reference points are one or more point shapefiles (`*_YYYY.shp`, the year is the observation
year; with `split_method="user_defined"` the file name also carries `train`, `val` or `test`)
with a response column; for classification the classes must be contiguous integers `0, 1, 2, …`.

To skip FORCE and train on already extracted features, see `tests/train_data_csv/`: one
folder per response (`reg_hlgauss` with `cc`/`cc_std`, `class` with five classes), each with
`sepfiles/{train,val,test}/csv/` (one CSV per sample: `year`, `doy`, `label`, `thermal`, `std`
and the ten bands) and a `meta.csv` with coordinates.

`preprocess_settings.json` is written next to every model and carries the FORCE and
time-window settings (`FORCE_IMAGE`, `SCREEN_QAI`, band order, `time_range`) from training to
prediction, so a model can only be applied to data prepared exactly like its training data. The
checkpoint itself stores `model_config` (architecture, `pe_mode`, `pooling`, HL-Gauss bin
geometry, `doy_start`); prediction reads these and refuses mismatches.


### 2.2 Responses

Set `response` in `args_train`:

| response | target | loss | notes |
|---|---|---|---|
| `classification` | integer classes `0, 1, 2, …` (contiguous) | NLL, optional class weights | `use_class_weights` |
| `regression` / `regression_relu` / `regression_sigmoid` | continuous | MSE | optional `norm_factor_response` |
| `regression_hlgauss` | continuous in `[v_min, v_max]` with per-sample std | HL-Gauss (see 2.3) | needs `column_name_hlstd` |


### 2.3 HL-Gauss regression

For reference data with a known per-sample uncertainty (e.g. canopy cover from drone mosaics with a
`cc_std` column) the target is not a number but a Gaussian over histogram bins, and the model
predicts that histogram (Imani & White 2018, Farebrother et al. 2024). The prediction is decoded from
the predicted histogram (`decoder`, default median), its spread is available as an uncertainty band.

Parameters in `config_hyperparameter.py` (`_transformer_static`):

- `n_bins`, `n_pad` – bins across `[v_min, v_max]` plus padding bins beyond both ends, so values at the range limits can be represented without bias. Default 50 + 2×10 over [0, 1] → 70 logits.
- `sigma_min` – lower bound on the per-sample std (≈ one bin width).
- `sigma_scale` – factor on the reference std before `sigma_min` is applied. The std column is the label spread over the 3×3 neighbourhood (±10 m), the actual displacement between reference and Sentinel-2 grid is ~5 m. Default 0.5; 1.0 reproduces the old behaviour, 0 means a fixed width of `sigma_min`. Stored in the checkpoint.
- `weighting` – loss sample weights, derived once from the training labels: `default` (none), `inverse` (1/√count over coarse bins, for continuous long-tailed targets such as height), `extremes` (strata {v_min}, {v_max} and the interior each carry 1/3 of the loss, for cover targets with point masses at both limits).
- `decoder` – histogram → value: `median` (default), `mean` or `mode`. Used for the validation metrics (model selection) and for inference; stored in the checkpoint and can be overridden at prediction time (`decoder_override`, section 2.6).
- `v_min`, `v_max` – target range; all other settings (bins, clipping) are relative to it.

Target distributions near the range limits are truncated symmetrically around the label
(`symmetric_edges=True` in `HLGauss`), so a wide uncertainty at 0 or 1 does not pull the training
target inward.

Metrics in `log.csv`: `rmse`, `r2`, their variants weighted by inverse target frequency (`rmse_w`, `r2_w`),
`frac_low` / `frac_high` (share of predictions at the range limits), `loss` (cross-entropy, includes
the constant target entropy) and `loss_kl` (the reducible part; compare this one across runs).


### 2.4 Positional encoding and time

`pe_mode` in `config_hyperparameter.py`:

- `calendar` – absolute day within the window + day of year (no thermal raster needed)
- `thermal` – cumulative growing degree days (GDD) + GDD with yearly reset (needs `thermal_time` raster)
- `thermal_hybrid` – absolute day + cumulative GDD

`pe_combine="concat"` gives each time axis half of `d_model`; `add` is the legacy sum.
`time_range = ["3", "06-01"]` means a three-year window ending on 1 June of the observation year.
Thermal values are matched to acquisitions by the raster's band descriptions (`YYYYMMDD`), in
training and prediction alike; a missing date is an error, not a silent gap.


### 2.5 Training (`class_main_1_train.py`)

Two parameter blocks: `preprocess_params` (FORCE extraction at the reference points) and `args_train`
(model and training). Hyperparameters live in `config_hyperparameter.py`; set `tune=True` for an
Optuna search (results next to the model in `optuna/`, browse with `optuna-dashboard /path/to/optuna/storage`).

Training writes `best_model.pth` (selected by `selection_metric` on the validation split),
`final_model.pth`, `log.csv`, `hyperparameters.json`, `preprocess_settings.json`,
`valid_predictions_best.csv` and an `artifact_manifest.json` with hashes. MLflow logging is optional
(`use_mlflow`). Server and credentials come from environment variables (`MLFLOW_TRACKING_URI`,
`MLFLOW_TRACKING_USERNAME/PASSWORD`, `MLFLOW_S3_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID/SECRET_ACCESS_KEY`);
`mlflow_config.py` only holds `None` placeholders – never commit real values there.

Evaluation protocol: the `val` split selects the checkpoint and drives early stopping, so its
numbers in `log.csv` are optimistically biased. Report results from a `test` split that was never
used for selection (CSV mode of the prediction script, section 2.6).

Data augmentation (`augmentation` = 0 … 1): band gain, day shift and observation drop, jointly scaled.
A consistency term between two disjoint half-series of the same pixel is implemented
(`consistency_weight`) but off by default: it regularised training without improving held-out
validation in our tests. See the comment in `config_hyperparameter.py` before turning it on.

FORCE thread split (`NTHREAD_READ/COMPUTE/WRITE`): writing the multi-band time-series stacks is the
heaviest stage, `3 / 3 / 6` worked best for us.


### 2.6 Prediction (`class_main_2_predict.py`)

Set `model_path` and the AOI shapefile(s); the observation year is taken from the shapefile name
(`*_YYYY.shp`) or `years`. FORCE is run per tile with the settings stored next to the model.

Settings:
- `chunksize` – pixels per GPU batch. Attention memory scales with chunksize × T², halve it on CUDA out-of-memory.
- `row_block` – rows of a tile read and predicted at once (default `ROW_BLOCK = 500` in `pytorch/predict.py`). Host memory per block is bands × T × rows × width × 2 bytes; 500 rows of a 3-year tile need ~4 GB, a whole 3000-row tile 25 GB. Results do not depend on the block size.
- `thermal_time_prediction` – GDD raster, required for thermal `pe_mode`s; must cover the AOI.
- `clip_below`, `clip_above` – snap predictions within this fraction of the range to the exact limit (e.g. 0.04 → predictions < 0.04 become 0).
- `hlg_output_std` – write the predicted spread as a second band (HL-Gauss only).
- `decoder_override` – HL-Gauss only: `None` uses the decoder stored in the checkpoint, `"median"`, `"mean"` or `"mode"` overrides it without retraining. Note that the model was selected with its own decoder.
- `output_dtype`, `output_scale` – regression only: `"float32"` (nodata -9999), `"uint8"` (nodata 255) or `"uint16"` (nodata 65535). Stored as DN = round(value × scale), the scale factor is written to the GeoTIFF metadata so GDAL/QGIS show physical values. `output_scale=None` picks the finest decimal factor that fits (uint8 and [0, 1] → 100). Tiles are mosaicked into a tiled, compressed BigTIFF.
- `probability` – classification only: `False` (class), `True` (all class probabilities), `"top_3"`.
- `model_path2`, `model_path3` – apply further models to the same time series without re-running FORCE. Their `preprocess_settings.json` must match the primary model's band order, window and screening; this is checked at start.

Which pixels get a prediction: a timestep counts as an observation only if every band has a
value (same rule as training) and the bands are not all zero (FORCE writes 0-filled stripes at the
edge of skipped blocks). Pixels with fewer than `MIN_OBS = 5` observations (`pytorch/predict.py`) get nodata.
On CUDA, inference runs under bf16 autocast for speed; the model was validated in fp32.

`reference_folder` switches to CSV mode: predicts the `test` CSVs of a reference dataset and writes
`predictions.csv` / `.gpkg` with `label`, `prediction`, `spread` (HL-Gauss) and `ref_std`. This is
the path for reported numbers and for uncertainty calibration (error vs. `spread`, error vs. `ref_std`).


### 2.7 Importing legacy models into MLflow

```
python scripts/import_legacy_model_to_mlflow.py \
    --checkpoint /path/to/model.pth \
    --config-dir /path/to/model_directory \
    --experiment legacy_models
```

Logs the checkpoint, an MLflow PyTorch model, an import summary and the config files in
`--config-dir` (`hyperparameters.json`, `preprocess_settings.json`, …). If the checkpoint has no
`model_config`, supply one with `--model-config`, minimal example:

```json
{"model": "transformer", "response": "classification", "nclasses": 5, "input_dims": 10,
 "seqlength": 366, "hidden_dims": 128, "dropout": 0.2, "n_layers": 4, "n_heads": 8}
```

Prediction still uses the local `.pth` path; the MLflow import is for tracking only.


## 3. Tests

```
python -m pytest tests/ -q                 # all three, ~2 min on CPU
python -m pytest tests/ -q -m "not slow"   # tests 1 and 2 only, ~5 s
```

| test | what it pins down |
|---|---|
| `test_1_model_invariants.py` | padded positions and observation order do not change the output, over every `pe_mode` × `pe_combine` × `pooling` |
| `test_2_hlgauss.py` | the smeared target keeps its mean at y (also at the range edges), CE = target entropy + KL |
| `test_3_pipeline.py` (`slow`) | train → checkpoint reloads via `predict.load_model` → `predict_csv` on a test split reproduces the logged validation rmse → the map predicted from the bundled FORCE tile carries the same numbers at the test points, and the FORCE block-edge zero stripe gets nodata |

Fixtures: `tests/raw_data/` (reference points Berlin 2020 / Potsdam 2022, prediction polygon),
`tests/train_data_csv/` (extracted time series per response), `tests/pred_data_force/` (one FORCE
TSS tile over the polygon). When a silent bug is found (wrong value, no exception), add the value it
produced as an assertion here.

Results are reproducible up to GPU nondeterminism: seeds are set, attention on GPU is not bit-exact.


## Versioning

2.4.0


## Authors

* [**Benjamin Stöckigt**](https://github.com/Bensouh)
* [**Sebastian Valencia**](https://github.com/Azarozo19)
* [**Frederic Sorbe**](https://github.com/FredericSorbe)
* [**Agnessa Karapetian**](https://github.com/Agnessa14)


## License

GNU General Public Licence, Version 3 (GPLv3) – see [LICENSE](LICENSE).


## Acknowledgments

* Time series transformer based on [Marc Rußwurm](https://github.com/MarcCoru), [crop-type-mapping](https://github.com/MarcCoru/crop-type-mapping)
* Thermal time integration based on [Joachim Nyborg](https://github.com/jnyborg), [publication](https://arxiv.org/pdf/2203.09175)
* HL-Gauss: Imani & White (2018), Farebrother et al. (2024)