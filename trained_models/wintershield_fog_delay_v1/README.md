# WinterShield AI — Fog Delay Ensemble Models (v1, Leak-Free)

Trained on Kaggle GPU T4 x2 using chronological train/val/test splits (unseen test window: 2026-01-11 to 2026-02-07).

## Folder Contents

- `models/`
  - `wintershield_all_models.pt` (37.81 MB) — Unified bundle containing LightGBM, LightGBM P90, XGBoost, Causal GRU, ensemble weights, scalers, and target encoders.
  - `lgbm_model.txt` — Standalone LightGBM point regressor.
  - `lgbm_p90_model.txt` — Standalone LightGBM 90th-percentile (worst-case) quantile regressor.
  - `xgb_model.json` — Standalone XGBoost GPU regressor.
  - `causal_gru_model.pt` — Standalone PyTorch Causal GRU model.
  - `inference_encoders.json` — Station, train, and category target encoders for inference.
  - `ensemble_meta.json` — Ridge meta-learner weights and feature list.
- `evaluation/`
  - `model_comparison_metrics.csv` — Test-set benchmark table (MAE, RMSE, R2, within +/-15 min, HIGH-fog MAE).
  - `shap_bar_top15.png` — Top 15 delay drivers (mean |SHAP|).
  - `shap_beeswarm_top15.png` — SHAP directional feature impact.
  - `ensemble_actual_vs_predicted.png` — Stacked Ensemble actual vs. predicted scatter plot.

## ML Feature Dataset

The segment-level ML dataset (`segment_ml_dataset.parquet`, 198.11 MB) is stored separately in:
`datasets/ml_ready/segment_ml_dataset.parquet` (excluded from Git via `.gitignore` due to GitHub's 100 MB file limit).

## Unseen Test Set Performance (Stacked Ensemble)

| Metric | Persistence Baseline | Stacked Ensemble |
|---|---:|---:|
| MAE (min) | 6.821 | **5.397** |
| RMSE (min) | 14.297 | **10.706** |
| R² | — | **0.9618** |
| Within ±15 min | — | **92.78%** |
| HIGH-Fog MAE (min) | 8.689 | **6.767** |
