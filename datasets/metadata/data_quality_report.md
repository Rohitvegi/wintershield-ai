# WinterShield AI — Data Compatibility & Quality Report

## 1. Critical Compatibility Findings

1. **Temporal Alignment:**
   - `RSTGCN` covers **September 2024** (post-monsoon, not peak winter fog). It is excellent for **railway network topology, station codes, and baseline delay modeling**, but cannot alone prove winter fog-delay correlation.
   - `Mangesh-07/indian-railways-delays` and `prabh21243343/indian-railways-delays` must be inspected for winter month coverage (Dec–Feb) before claiming fog-delay correlation.
2. **Weather Ground-Truth vs. Model-Derived:**
   - **Open-Meteo Historical API** provides reanalysis/model-derived estimates (`temperature_2m`, `relative_humidity_2m`, `dew_point_2m`, `wind_speed_10m`, `surface_pressure`). Do **not** treat Open-Meteo variables as actual station visibility observations.
   - **NOAA ISD** provides actual station-level `visibility` and present-weather codes, making it the preferred source for ground-truth fog/visibility labels where Indian station coverage exists.
3. **Identified Data Gaps:**
   - No public live Indian Railways tracking API.
   - No universal platform-to-platform walking distance dataset.
   - No labelled passenger missed-connection dataset.

## 2. Recommended First Training Datasets
- **Railway Delay Baseline:** `Mangesh-07/indian-railways-delays` (Hugging Face Parquet) + `RSTGCN` (station/route topology).
- **Weather & Fog:** **NOAA ISD** (for stations with visibility labels) + **Open-Meteo** (for continuous hourly meteorological features).
