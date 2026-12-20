"""WinterShield AI - LightGBM + P90 Ensemble Adapter (from wintershield_fog_delay_v1).

Loads `lgbm_model.txt`, `lgbm_p90_model.txt`, and `inference_encoders.json` when
`lightgbm` is installed, providing step-by-step next-station delay & P90 bounds
alongside `route_model.json` fallback.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "trained_models" / "wintershield_fog_delay_v1" / "models"

FEATURES = [
    "seq", "seq_gap", "dep_hour", "dep_hour_sin", "dep_hour_cos",
    "dep_dayofweek", "dep_month", "is_night_fog_window", "is_weekend",
    "scheduled_run_min", "current_delay_min", "prev_1_delay_min",
    "prev_2_delay_min", "recent_delay_trend_min", "temp_mean", "temp_min",
    "humidity_mean", "humidity_max", "dew_point_mean", "dew_depression_min",
    "dew_depression_mean", "pressure_mean", "wind_speed_mean", "wind_speed_min",
    "fog_high_pct", "fog_med_high_pct", "has_high_fog", "fog_exposure_min",
    "cum_prev_fog_exposure_min", "train_number_te", "station_code_te",
    "next_station_te", "category_id", "position_method_id",
]

_state = {}


def load_ensemble():
    if "ready" in _state:
        return _state["ready"]
    try:
        import lightgbm as lgb
        import numpy as np

        p_lgb = MODEL_DIR / "lgbm_model.txt"
        p_p90 = MODEL_DIR / "lgbm_p90_model.txt"
        p_enc = MODEL_DIR / "inference_encoders.json"
        if not (p_lgb.exists() and p_p90.exists() and p_enc.exists()):
            _state["ready"] = False
            return False
        _state["lgb"] = lgb.Booster(model_str=p_lgb.read_text(encoding="utf-8").replace("\r\n", "\n"))
        _state["p90"] = lgb.Booster(model_str=p_p90.read_text(encoding="utf-8").replace("\r\n", "\n"))
        enc = json.loads(p_enc.read_text(encoding="utf-8"))
        _state["te"] = enc.get("target_encoders") or {}
        _state["cat_maps"] = enc.get("cat_maps") or {}
        _state["np"] = np
        _state["ready"] = True
    except Exception as e:
        _state["error"] = str(e)
        _state["ready"] = False
    return _state["ready"]


def is_loaded():
    return load_ensemble()


def _cat_idx(map_name, val):
    m = _state["cat_maps"].get(map_name)
    if isinstance(m, dict):
        return float(m.get(str(val), -1))
    if isinstance(m, list):
        try:
            return float(m.index(str(val)))
        except ValueError:
            return -1.0
    return -1.0


def predict_next_stop(
    *,
    train_number,
    category,
    from_station,
    to_station,
    seq,
    dep_dt,
    scheduled_run_min,
    current_delay_min,
    prev_1_delay_min,
    prev_2_delay_min,
    wx,
    cum_prev_fog_exposure_min=0.0,
):
    """Predict `(pred_delay_min, p90_delay_min)` at `to_station`."""
    if not load_ensemble():
        return None
    np = _state["np"]
    te = _state["te"]
    g_mean = float(te.get("global_mean", 0.0))
    maps = te.get("maps", {})

    hr = dep_dt.hour
    dow = dep_dt.weekday()
    wx_ok = wx is not None

    def _wx(k, default=float("nan")):
        v = wx.get(k) if wx_ok else None
        return float(v) if v is not None else default

    temp = _wx("tempC")
    rh = _wx("humidity")
    dew = _wx("dewPointC")
    if math.isnan(dew) and not math.isnan(temp) and not math.isnan(rh):
        dew = temp - (100.0 - rh) / 5.0
    dd = (temp - dew) if (not math.isnan(temp) and not math.isnan(dew)) else float("nan")
    pres = _wx("pressureHpa")
    wind = _wx("windKmh")
    vis = _wx("visibilityM")

    # Classify fog risk consistently with 02_realtime_rolling_forecast.py
    if wx_ok:
        if (not math.isnan(vis) and vis < 500) or (not math.isnan(rh) and rh >= 95 and not math.isnan(dd) and dd <= 1.0):
            risk = "HIGH"
        elif (not math.isnan(vis) and vis < 1200) or (not math.isnan(rh) and rh >= 90 and not math.isnan(dd) and dd <= 2.0):
            risk = "MEDIUM"
        else:
            risk = "LOW"
        fog_high = 1.0 if risk == "HIGH" else 0.0
        fog_med_high = 1.0 if risk in ("HIGH", "MEDIUM") else 0.0
        fog_exp = fog_high * max(float(scheduled_run_min), 0.0)
    else:
        fog_high = fog_med_high = fog_exp = float("nan")

    row = {
        "seq": float(seq),
        "seq_gap": 0.0,
        "dep_hour": float(hr),
        "dep_hour_sin": math.sin(2.0 * math.pi * hr / 24.0),
        "dep_hour_cos": math.cos(2.0 * math.pi * hr / 24.0),
        "dep_dayofweek": float(dow),
        "dep_month": float(dep_dt.month),
        "is_night_fog_window": 1.0 if (hr >= 22 or hr <= 9) else 0.0,
        "is_weekend": 1.0 if dow >= 5 else 0.0,
        "scheduled_run_min": float(scheduled_run_min),
        "current_delay_min": float(current_delay_min),
        "prev_1_delay_min": float(prev_1_delay_min),
        "prev_2_delay_min": float(prev_2_delay_min),
        "recent_delay_trend_min": float(current_delay_min - prev_1_delay_min),
        "temp_mean": temp,
        "temp_min": temp,
        "humidity_mean": rh,
        "humidity_max": rh,
        "dew_point_mean": dew,
        "dew_depression_min": dd,
        "dew_depression_mean": dd,
        "pressure_mean": pres,
        "wind_speed_mean": wind,
        "wind_speed_min": wind,
        "fog_high_pct": fog_high,
        "fog_med_high_pct": fog_med_high,
        "has_high_fog": fog_high,
        "fog_exposure_min": fog_exp,
        "cum_prev_fog_exposure_min": float(cum_prev_fog_exposure_min),
        "train_number_te": float(maps.get("train_number", {}).get(str(train_number), g_mean)),
        "station_code_te": float(maps.get("station_code", {}).get(str(from_station), g_mean)),
        "next_station_te": float(maps.get("next_station", {}).get(str(to_station), g_mean)),
        "category_id": _cat_idx("category", category),
        "position_method_id": _cat_idx("position_method", "great_circle_fallback"),
    }
    x = np.array([[row[f] for f in FEATURES]], dtype=np.float32)
    p50 = float(_state["lgb"].predict(x)[0])
    p90 = max(p50, float(_state["p90"].predict(x)[0]))
    return p50, p90, (fog_exp if not math.isnan(fog_exp) else 0.0)
