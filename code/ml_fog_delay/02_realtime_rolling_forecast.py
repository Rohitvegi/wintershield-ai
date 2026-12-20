"""
02_realtime_rolling_forecast.py
===============================
Generic real-time rolling-horizon fog-delay predictor for Indian Railways.

Works for ANY train, ANY route (Stop 1 -> Stop 2 -> ... -> Stop N), and ANY real departure time:
  1. Given the train's current stop index, actual current IST timestamp, observed delay,
     and remaining scheduled stops (station_code, lat, lon, scheduled_run_to_next_min):
     - Computes expected arrival time at each upcoming stop using `scheduled_run_to_next_min`.
     - Queries Open-Meteo Forecast API for that stop's coordinates at that expected arrival hour.
     - Predicts next-station arrival delay (+ P90 worst-case delay bound) using the
       leak-free Stacked Ensemble (LightGBM + XGBoost + Causal GRU) from `wintershield_all_models.pt`.
     - Carries predicted delay and updated ETA forward to every subsequent stop along the route.
  2. Live Re-Anchoring:
     - Whenever the train reaches a new station, call `forecast_remaining_journey(...)` again
       with the new `current_stop_idx`, real `current_time_ist`, and real `observed_delay_min`
       to refresh all downstream stop predictions.
"""

from __future__ import annotations

import math
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import lightgbm as lgb
import numpy as np
import requests
import torch
import torch.nn as nn
import xgboost as xgb

IST = timezone(timedelta(hours=5, minutes=30))
FORECAST_API_URL = "https://api.open-meteo.com/v1/forecast"


class FogDelayCausalGRU(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, layers: int = 2, dropout: float = 0.15):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.gru = nn.GRU(
            hidden, hidden, num_layers=layers, batch_first=True,
            dropout=dropout if layers > 1 else 0.0, bidirectional=False,
        )
        self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        out, _ = self.gru(h)
        return self.head(out).squeeze(-1)


def _calc_fog_risk(hum: float, temp: float, dew: float, wind: float, wcode: Optional[int]) -> str:
    if wcode in (45, 48):
        return "HIGH"
    dd = temp - dew
    if hum >= 95.0 and dd <= 1.0:
        return "HIGH"
    if hum >= 90.0 and dd <= 2.0:
        return "MEDIUM"
    if hum >= 85.0 and dd <= 2.5 and wind <= 5.0:
        return "MEDIUM"
    return "LOW"


def fetch_forecast_weather(lat: float, lon: float, target_dt_ist: datetime) -> Dict[str, Any]:
    """Fetch Open-Meteo hourly forecast weather for `(lat, lon)` at the nearest IST hour."""
    rounded = (target_dt_ist + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)
    date_str = rounded.strftime("%Y-%m-%d")
    hour_str = rounded.strftime("%Y-%m-%dT%H:00")

    r = requests.get(
        FORECAST_API_URL,
        params={
            "latitude": f"{lat:.4f}",
            "longitude": f"{lon:.4f}",
            "start_date": date_str,
            "end_date": date_str,
            "hourly": "temperature_2m,relative_humidity_2m,dew_point_2m,surface_pressure,wind_speed_10m,weather_code",
            "timezone": "Asia/Kolkata",
        },
        timeout=20,
    )
    r.raise_for_status()
    h = r.json().get("hourly", {})
    times = h.get("time", [])
    idx = times.index(hour_str) if hour_str in times else 0

    temp = float(h["temperature_2m"][idx])
    hum = float(h["relative_humidity_2m"][idx])
    dew = float(h["dew_point_2m"][idx])
    pres = float(h["surface_pressure"][idx])
    wind = float(h["wind_speed_10m"][idx])
    wcode = int(h["weather_code"][idx]) if h.get("weather_code") and h["weather_code"][idx] is not None else None
    risk = _calc_fog_risk(hum, temp, dew, wind, wcode)
    dd = temp - dew

    return {
        "temp_mean": temp,
        "temp_min": temp,
        "humidity_mean": hum,
        "humidity_max": hum,
        "dew_point_mean": dew,
        "dew_depression_min": dd,
        "dew_depression_mean": dd,
        "pressure_mean": pres,
        "wind_speed_mean": wind,
        "wind_speed_min": wind,
        "fog_high_pct": 1.0 if risk == "HIGH" else 0.0,
        "fog_med_high_pct": 1.0 if risk in ("HIGH", "MEDIUM") else 0.0,
        "has_high_fog": 1.0 if risk == "HIGH" else 0.0,
        "fog_risk_label": risk,
    }


class RollingFogDelayForecaster:
    """Loads `wintershield_all_models.pt` and forecasts remaining stops along any train route."""

    def __init__(self, bundle_path: str | Path):
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
        self.features: List[str] = bundle["features"]
        self.feat_mean = np.asarray(bundle["feat_mean"], dtype=np.float32)
        self.feat_std = np.asarray(bundle["feat_std"], dtype=np.float32)
        self.weights: Dict[str, float] = bundle["ensemble_weights"]
        self.te = bundle["target_encoders"]
        self.cat_maps = bundle["cat_maps"]

        self.lgb_model = lgb.Booster(model_str=bundle["lgbm_model_str"])
        self.lgb_p90 = lgb.Booster(model_str=bundle["lgbm_p90_model_str"])

        self.xgb_model = xgb.XGBRegressor()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tf:
            tf.write(bundle["xgb_model_json"])
            tmp_xgb = tf.name
        self.xgb_model.load_model(tmp_xgb)
        Path(tmp_xgb).unlink(missing_ok=True)

        self.gru = FogDelayCausalGRU(len(self.features))
        self.gru.load_state_dict(bundle["causal_gru_state_dict"])
        self.gru.eval()

    def forecast_remaining_journey(
        self,
        train_number: str,
        category: str,
        stops: List[Dict[str, Any]],
        current_stop_idx: int,
        current_time_ist: datetime,
        observed_delay_min: float,
        prev_1_delay_min: float = 0.0,
        prev_2_delay_min: float = 0.0,
        prior_fog_exposure_min: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """
        Forecast delays for all remaining stops starting at `current_stop_idx`.

        Parameters
        ----------
        train_number : str
            5-digit train identifier.
        category : str
            Train category (e.g. 'RAJ', 'SUF', 'MEX', 'PAS', 'VNDB', 'SHT', 'GBR').
        stops : list of dict
            Ordered route stops:
            [{"station_code": str, "lat": float, "lon": float, "scheduled_run_to_next_min": float}, ...]
        current_stop_idx : int
            0-based index of the station where the train currently is.
        current_time_ist : datetime
            Real current departure/observation timestamp (IST).
        observed_delay_min : float
            Real observed delay (minutes) at `current_stop_idx`.
        """
        g_mean = float(self.te["global_mean"])
        tn_te = float(self.te["maps"]["train_number"].get(str(train_number), g_mean))
        cat_id = int(self.cat_maps["category"].get(str(category), -1))
        pm_id = int(self.cat_maps["position_method"].get("osm_track_constant_speed", 0))

        cur_delay = float(observed_delay_min)
        p1_delay = float(prev_1_delay_min)
        p2_delay = float(prev_2_delay_min)
        cur_dt = current_time_ist.astimezone(IST)
        cum_fog = float(prior_fog_exposure_min)

        seq_vecs = []
        forecasts = []

        for idx in range(current_stop_idx, len(stops) - 1):
            st_a = stops[idx]
            st_b = stops[idx + 1]
            sched_min = float(st_a["scheduled_run_to_next_min"])

            est_arr_b = cur_dt + timedelta(minutes=sched_min)
            wx = fetch_forecast_weather(st_b["lat"], st_b["lon"], est_arr_b)
            fog_exp = wx["fog_high_pct"] * max(sched_min, 0.0)

            row_map = {
                "seq": idx + 1,
                "seq_gap": 0,
                "dep_hour": cur_dt.hour,
                "dep_hour_sin": math.sin(2.0 * math.pi * cur_dt.hour / 24.0),
                "dep_hour_cos": math.cos(2.0 * math.pi * cur_dt.hour / 24.0),
                "dep_dayofweek": cur_dt.weekday(),
                "dep_month": cur_dt.month,
                "is_night_fog_window": 1 if (cur_dt.hour >= 22 or cur_dt.hour <= 9) else 0,
                "is_weekend": 1 if cur_dt.weekday() >= 5 else 0,
                "scheduled_run_min": sched_min,
                "current_delay_min": cur_delay,
                "prev_1_delay_min": p1_delay,
                "prev_2_delay_min": p2_delay,
                "recent_delay_trend_min": cur_delay - p1_delay,
                "temp_mean": wx["temp_mean"],
                "temp_min": wx["temp_min"],
                "humidity_mean": wx["humidity_mean"],
                "humidity_max": wx["humidity_max"],
                "dew_point_mean": wx["dew_point_mean"],
                "dew_depression_min": wx["dew_depression_min"],
                "dew_depression_mean": wx["dew_depression_mean"],
                "pressure_mean": wx["pressure_mean"],
                "wind_speed_mean": wx["wind_speed_mean"],
                "wind_speed_min": wx["wind_speed_min"],
                "fog_high_pct": wx["fog_high_pct"],
                "fog_med_high_pct": wx["fog_med_high_pct"],
                "has_high_fog": wx["has_high_fog"],
                "fog_exposure_min": fog_exp,
                "cum_prev_fog_exposure_min": cum_fog,
                "train_number_te": tn_te,
                "station_code_te": float(self.te["maps"]["station_code"].get(st_a["station_code"], g_mean)),
                "next_station_te": float(self.te["maps"]["next_station"].get(st_b["station_code"], g_mean)),
                "category_id": cat_id,
                "position_method_id": pm_id,
            }

            x_vec = np.array([[row_map[f] for f in self.features]], dtype=np.float32)
            p_lgb = float(self.lgb_model.predict(x_vec)[0])
            p_p90 = float(self.lgb_p90.predict(x_vec)[0])
            p_xgb = float(self.xgb_model.predict(x_vec)[0])

            x_norm = np.nan_to_num((x_vec[0] - self.feat_mean) / self.feat_std, nan=0.0)
            seq_vecs.append(x_norm)
            with torch.no_grad():
                seq_t = torch.from_numpy(np.array([seq_vecs], dtype=np.float32))
                p_gru = float(self.gru(seq_t)[0, -1].item())

            pred_delay_b = (
                self.weights["LightGBM"] * p_lgb
                + self.weights["XGBoost"] * p_xgb
                + self.weights["Causal_GRU"] * p_gru
                + self.weights["intercept"]
            )
            delay_gain = pred_delay_b - cur_delay
            updated_eta_b = est_arr_b + timedelta(minutes=delay_gain)

            forecasts.append(
                {
                    "segment": f"{st_a['station_code']} -> {st_b['station_code']}",
                    "forecast_weather_time_ist": est_arr_b.isoformat(timespec="minutes"),
                    "fog_risk": wx["fog_risk_label"],
                    "temp_c": round(wx["temp_mean"], 1),
                    "humidity_pct": round(wx["humidity_mean"], 1),
                    "predicted_delay_min": round(pred_delay_b, 1),
                    "worst_case_p90_delay_min": round(p_p90, 1),
                    "predicted_eta_ist": updated_eta_b.isoformat(timespec="minutes"),
                }
            )

            p2_delay = p1_delay
            p1_delay = cur_delay
            cur_delay = pred_delay_b
            cur_dt = updated_eta_b
            cum_fog += fog_exp

        return forecasts
