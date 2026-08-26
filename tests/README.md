# Tests

    python -m pytest tests/ -q                 # all three, ~2 min on CPU, no GPU / FORCE / GDD raster
    python -m pytest tests/ -q -m "not slow"   # tests 1 and 2 only, ~5 s

| test | what it pins down |
|---|---|
| `test_1_model_invariants.py` | padded positions and observation order do not change the output, over every pe_mode x pe_combine x pooling |
| `test_2_hlgauss.py` | the smeared target keeps its mean at y (also at the range edges), CE = target entropy + KL |
| `test_3_pipeline.py` (`slow`) | train -> checkpoint reloads via `predict.load_model` -> `predict_csv` on a test split reproduces the logged validation rmse -> the map from the shipped FORCE tile has the same numbers at the test points, and the FORCE block-edge zero stripe gets nodata |

Fixtures: `raw_data/` (reference points, prediction polygon), `train_data_csv/` (extracted
time series per response), `pred_data_force/` (one FORCE TSS tile over the polygon).

When a silent bug is found (wrong value, no exception), add the value it produced as an
assertion here.
