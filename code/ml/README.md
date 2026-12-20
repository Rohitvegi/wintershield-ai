# WinterShield AI — ML Pipeline (`code/ml/`)

## Training & Evaluation
Run from the repository root after building `datasets/processed/segments.parquet` and `datasets/processed/network.db`:

```bash
python code/ml/training/train_segment_model.py
```

### What `train_segment_model.py` does
- Trains quantile `HistGradientBoostingRegressor` models (`P50` and `P85`) on `101,991` winter 2025–26 segments (`split == "train"`), filtered with journey-quality rules (`|net_arr_delta_min| < 120`, no reversed timestamps).
- Features include segment distance, scheduled runtime/speed, dwell time, entry delay, route progress, departure hour, train priority tier (`PREMIUM`, `EXPRESS`, `LOCAL`), arrival-hour Open-Meteo weather (`visibility_m`, `rel_humidity`, `dew_spread_c`, `temp_c`, `wind_kmh`, `precip_mm`), and train-segment priors.
- Evaluates out-of-time on December 2026 (`split == "test"`, `884` multi-stop journeys to `CNB`):
  - Segment-level MAE: **`9.16 min`** (`P85` coverage `82.7%`)
  - Multi-stop rollout MAE: **`28.35 min`** (GBDT) / **`29.24 min`** (pure-Python compact model) vs `42.57 min` timetable baseline and `41.07 min` single-station `CNB` baseline.

### Artifacts
- `models/delay_prediction/segment_models.joblib` — trained `P50` & `P85` GBDT models
- `evaluation/eval_report.json` — out-of-time December 2026 benchmark metrics
- `datasets/processed/route_model.json` — compact pure-Python calibrated model used at inference time in `backend/assess/`
