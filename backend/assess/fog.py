"""WinterShield AI - tonight's fog forecast from Open-Meteo (free, no key).

Fog = visibility under 1 km (the WMO definition), anywhere in the night window
20:00 the evening before -> 10:00 on the journey date, India time. The same window
is used for last winter's fog days in datasets/scripts/build_dataset.py.
"""
import json
import time
import urllib.request
from datetime import date, datetime, timedelta

FOG_VISIBILITY_M = 1000
STATIONS = {"CNB": (26.4537, 80.3507)}  # Kanpur Central
URL = (
    "https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
    "&hourly=visibility,relative_humidity_2m&timezone=Asia%2FKolkata"
    "&past_days=1&forecast_days=16"
)
_cache = {}  # station -> (fetched_at, hourly)


def _hourly(station):
    hit = _cache.get(station)
    if hit and time.time() - hit[0] < 1800:
        return hit[1]
    lat, lon = STATIONS[station]
    with urllib.request.urlopen(URL.format(lat=lat, lon=lon), timeout=4) as r:
        hourly = json.load(r)["hourly"]
    _cache[station] = (time.time(), hourly)
    return hourly


def tonight(station, journey_date):
    """Forecast for the fog window of `journey_date` (YYYY-MM-DD).

    Returns fogLikely True/False, or None when no forecast covers that date
    (too far ahead, in the past, or the API couldn't be reached).
    """
    base = {"label": "FORECAST", "source": "Open-Meteo", "thresholdM": FOG_VISIBILITY_M}
    if station not in STATIONS:
        return {**base, "fogLikely": None, "reason": "No coordinates for this station"}
    try:
        day = date.fromisoformat(journey_date)
        hourly = _hourly(station)
    except ValueError:
        return {**base, "fogLikely": None, "reason": "Date must be YYYY-MM-DD"}
    except Exception as e:  # network down, API change: fall back to last winter overall
        return {**base, "fogLikely": None, "reason": "Forecast service unreachable right now", "error": type(e).__name__}

    start = datetime.combine(day - timedelta(days=1), datetime.min.time()) + timedelta(hours=20)
    end = datetime.combine(day, datetime.min.time()) + timedelta(hours=10)
    vis = [
        v for t, v in zip(hourly["time"], hourly["visibility"])
        if v is not None and start <= datetime.fromisoformat(t) <= end
    ]
    if len(vis) < 6:
        return {**base, "fogLikely": None, "reason": "No forecast for that date (forecasts cover 16 days)"}
    lowest = min(vis)
    return {
        **base,
        "fogLikely": lowest < FOG_VISIBILITY_M,
        "minVisibilityM": round(lowest),
        "window": f"{start:%d %b %H:%M} - {end:%d %b %H:%M} IST",
    }


def batch_route_weather(stations):
    """Fetch 16-day hourly forecast for multiple route stops in one Open-Meteo call.

    `stations` is an iterable of dicts with `station`, `lat`, `lon`.
    Returns {station_code: hourly_dict} (empty entries if unreachable).
    """
    now = time.time()
    out = {}
    todo = []
    seen = set()
    for s in stations:
        code = s.get("station")
        if not code or code in seen or s.get("lat") is None or s.get("lon") is None:
            continue
        seen.add(code)
        hit = _cache.get(("wx", code))
        if hit and now - hit[0] < 1800:
            out[code] = hit[1]
        else:
            todo.append((code, float(s["lat"]), float(s["lon"])))

    if not todo:
        return out

    for i in range(0, len(todo), 40):
        chunk = todo[i:i + 40]
        lats = ",".join(f"{lat:.4f}" for _, lat, _ in chunk)
        lons = ",".join(f"{lon:.4f}" for _, _, lon in chunk)
        url = (
            "https://api.open-meteo.com/v1/forecast?"
            f"latitude={lats}&longitude={lons}"
            "&hourly=visibility,relative_humidity_2m,temperature_2m,dew_point_2m,surface_pressure,wind_speed_10m,precipitation"
            "&timezone=Asia%2FKolkata&past_days=1&forecast_days=16"
        )
        try:
            with urllib.request.urlopen(url, timeout=6) as r:
                raw = json.load(r)
            items = raw if isinstance(raw, list) else [raw]
            for (code, _, _), item in zip(chunk, items):
                hourly = item.get("hourly") or {}
                _cache[("wx", code)] = (now, hourly)
                out[code] = hourly
        except Exception:
            break
    return out


def weather_at_hour(hourly, dt_local):
    """Extract hourly weather dict at the hour containing `dt_local` (naive IST datetime)."""
    if not hourly or not hourly.get("time"):
        return None
    target = dt_local.strftime("%Y-%m-%dT%H:00")
    times = hourly["time"]
    try:
        idx = times.index(target)
    except ValueError:
        return None
    def _at(key):
        arr = hourly.get(key)
        return arr[idx] if arr and idx < len(arr) else None

    vis = _at("visibility")
    rh = _at("relative_humidity_2m")
    temp = _at("temperature_2m")
    dew = _at("dew_point_2m")
    pres = _at("surface_pressure")
    wind = _at("wind_speed_10m")
    precip = _at("precipitation")
    return {
        "hour": target,
        "visibilityM": round(vis) if vis is not None else None,
        "humidity": round(rh) if rh is not None else None,
        "tempC": round(temp, 1) if temp is not None else None,
        "dewPointC": round(dew, 1) if dew is not None else None,
        "pressureHpa": round(pres, 1) if pres is not None else None,
        "windKmh": round(wind, 1) if wind is not None else None,
        "precipMm": round(precip, 1) if precip is not None else None,
    }
