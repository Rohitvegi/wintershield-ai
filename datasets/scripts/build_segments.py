"""Build WinterShield's segment-level route dataset with time-shifted Open-Meteo weather.

Reads the cached Hugging Face parquet runs (winter 2025-26 + Dec 2026), builds:
  1. datasets/processed/stations_coords.csv   (with renamed IR station aliases + interpolated halts)
  2. datasets/processed/route_stops.csv       (canonical ordered route & segment speed/recovery stats per train)
  3. datasets/processed/segments.parquet      (every observed consecutive stretch with weather at arrival hour)
"""
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
OUT = ROOT / "processed"

ALIASES = {
    "DDU": "MGS",
    "PRYJ": "ALD",
    "VGLJ": "JHS",
    "AYC": "FD",
    "PNKD": "PNK",
    "PYGS": "PRG",
    "RKMP": "HBJ",
    "MBDP": "PBH",
    "PRRB": "ALY",
    "SBIB": "SBI",
    "CSMT": "CSTM",
    "DADN": "MHOW",
}

TRAIN_START, TRAIN_END = "2025-12-01", "2026-02-07"
TEST_START, TEST_END = "2026-12-01", "2026-12-17"


def log(msg):
    print(msg, flush=True)


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def to_ist_naive(s):
    s = pd.to_datetime(s, errors="coerce")
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return s


def load_coords():
    path = OUT / "stations_coords.csv"
    df = pd.read_csv(path, dtype={"station_code": str})
    df["station_code"] = df["station_code"].str.strip().str.upper()
    df = df.drop_duplicates("station_code").set_index("station_code")
    added = []
    for new_code, old_code in ALIASES.items():
        if new_code not in df.index and old_code in df.index:
            row = df.loc[old_code].to_dict()
            added.append({"station_code": new_code, **row})
    if added:
        df = pd.concat([df, pd.DataFrame(added).set_index("station_code")])
        df.reset_index().to_csv(path, index=False)
    return df


def load_cnb_runs():
    tt = pd.read_csv(OUT / "timetable.csv", dtype={"train": str})
    trains = sorted(tt["train"].unique())
    files = sorted(str(p) for p in (RAW / "hf").rglob("*.parquet"))
    log(f"Reading {len(files)} parquet file(s) for {len(trains)} CNB trains...")
    dset = ds.dataset(files, format="parquet")
    cols = [
        "train_number", "train_name", "start_date", "seq", "station_code",
        "scheduled_arrival", "scheduled_departure", "actual_arrival", "actual_departure",
        "arrival_delay_min", "departure_delay_min",
    ]
    df = dset.to_table(columns=cols, filter=ds.field("train_number").isin(trains)).to_pandas()
    df["train_number"] = df["train_number"].astype(str).str.strip()
    df["station_code"] = df["station_code"].astype(str).str.strip().str.upper()
    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")
    for c in ("scheduled_arrival", "scheduled_departure", "actual_arrival", "actual_departure"):
        df[c] = to_ist_naive(df[c])

    in_train = (df["start_date"] >= TRAIN_START) & (df["start_date"] <= TRAIN_END)
    in_test = (df["start_date"] >= TEST_START) & (df["start_date"] <= TEST_END)
    df = df[in_train | in_test].copy()
    df["split"] = np.where(df["start_date"] >= TEST_START, "test", "train")
    df = df.sort_values(["train_number", "start_date", "seq"]).reset_index(drop=True)
    log(f"Loaded {len(df):,} stop rows ({(df['split']=='train').sum():,} train, {(df['split']=='test').sum():,} test)")
    return df


def interpolate_missing_coords(df, coords):
    """Fill rare unmapped intermediate stations by linear interpolation along canonical routes."""
    missing = sorted(set(df["station_code"]) - set(coords.index))
    if not missing:
        return coords
    # Build canonical sequence per train from latest run
    canon = (
        df.sort_values(["train_number", "start_date", "seq"])
        .drop_duplicates(["train_number", "seq"], keep="last")
        .sort_values(["train_number", "seq"])
    )
    interp = {}
    for _, g in canon.groupby("train_number"):
        codes = g["station_code"].tolist()
        for idx, code in enumerate(codes):
            if code in coords.index or code in interp:
                continue
            prev_i = next((j for j in range(idx - 1, -1, -1) if codes[j] in coords.index), None)
            next_i = next((j for j in range(idx + 1, len(codes)) if codes[j] in coords.index), None)
            if prev_i is not None and next_i is not None:
                frac = (idx - prev_i) / (next_i - prev_i)
                p1, p2 = coords.loc[codes[prev_i]], coords.loc[codes[next_i]]
                interp[code] = {
                    "name": code, "state": "", "zone": "",
                    "lat": round(float(p1["lat"] + frac * (p2["lat"] - p1["lat"])), 6),
                    "lon": round(float(p1["lon"] + frac * (p2["lon"] - p1["lon"])), 6),
                }
            elif prev_i is not None or next_i is not None:
                ref = codes[prev_i if prev_i is not None else next_i]
                p = coords.loc[ref]
                interp[code] = {"name": code, "state": "", "zone": "", "lat": float(p["lat"]), "lon": float(p["lon"])}
    if interp:
        add_df = pd.DataFrame.from_dict(interp, orient="index")
        add_df.index.name = "station_code"
        coords = pd.concat([coords, add_df])
        coords.reset_index().to_csv(OUT / "stations_coords.csv", index=False)
        log(f"Interpolated {len(interp)} minor station coordinates")
    return coords


def build_segment_table(df, coords):
    df = df.copy()
    df["lat"] = df["station_code"].map(coords["lat"])
    df["lon"] = df["station_code"].map(coords["lon"])

    # Shift within same (train_number, start_date) to get consecutive segments S_{k-1} -> S_k
    g = df.groupby(["train_number", "start_date"], sort=False)
    segs = pd.DataFrame({
        "train_number": df["train_number"],
        "start_date": df["start_date"],
        "split": df["split"],
        "seq_from": df["seq"],
        "seq_to": g["seq"].shift(-1),
        "from_station": df["station_code"],
        "to_station": g["station_code"].shift(-1),
        "from_lat": df["lat"],
        "from_lon": df["lon"],
        "to_lat": g["lat"].shift(-1),
        "to_lon": g["lon"].shift(-1),
        "sched_dep": df["scheduled_departure"].fillna(df["scheduled_arrival"]),
        "sched_arr_next": g["scheduled_arrival"].shift(-1).fillna(g["scheduled_departure"].shift(-1)),
        "actual_dep": df["actual_departure"].fillna(df["actual_arrival"]),
        "actual_arr_next": g["actual_arrival"].shift(-1).fillna(g["actual_departure"].shift(-1)),
        "entry_delay_min": df["departure_delay_min"].fillna(df["arrival_delay_min"]),
        "prev_arr_delay_min": df["arrival_delay_min"].fillna(df["departure_delay_min"]),
        "next_arr_delay_min": g["arrival_delay_min"].shift(-1).fillna(g["departure_delay_min"].shift(-1)),
        "halt_sched_min": (df["scheduled_departure"] - df["scheduled_arrival"]).dt.total_seconds() / 60.0,
    })
    segs = segs[segs["to_station"].notna() & (segs["seq_to"] == segs["seq_from"] + 1)].copy()
    segs["sched_run_min"] = (segs["sched_arr_next"] - segs["sched_dep"]).dt.total_seconds() / 60.0
    segs["actual_run_min"] = (segs["actual_arr_next"] - segs["actual_dep"]).dt.total_seconds() / 60.0
    segs["dist_km"] = haversine_km(segs["from_lat"], segs["from_lon"], segs["to_lat"], segs["to_lon"]).clip(lower=0.5)

    # Filter corrupted timestamps (negative or absurd run times)
    valid = (
        segs["sched_run_min"].between(2, 600)
        & segs["actual_run_min"].between(2, 900)
        & segs["entry_delay_min"].between(-120, 1440)
        & segs["dist_km"].notna()
    )
    segs = segs[valid].copy()
    segs["segment_delta_min"] = segs["actual_run_min"] - segs["sched_run_min"]
    segs["net_arr_delta_min"] = segs["next_arr_delay_min"] - segs["prev_arr_delay_min"]
    segs["sched_speed_kmh"] = segs["dist_km"] / (segs["sched_run_min"] / 60.0)
    segs["actual_speed_kmh"] = (segs["dist_km"] / (segs["actual_run_min"] / 60.0)).clip(upper=160.0)

    max_seq = segs.groupby("train_number")["seq_to"].transform("max").clip(lower=1)
    segs["route_progress"] = (segs["seq_to"] / max_seq).clip(0.0, 1.0)
    segs["dep_hour"] = segs["sched_dep"].dt.hour
    segs["arr_hour"] = segs["actual_arr_next"].dt.floor("h")
    segs["sched_arr_hour"] = segs["sched_arr_next"].dt.floor("h")
    log(f"Built {len(segs):,} clean segment runs across {segs['train_number'].nunique()} trains")
    return segs


def _fetch_weather_batch(stations_batch, start_date, end_date):
    lats = ",".join(f"{lat:.4f}" for _, lat, _ in stations_batch)
    lons = ",".join(f"{lon:.4f}" for _, _, lon in stations_batch)
    url = (
        "https://historical-forecast-api.open-meteo.com/v1/forecast?"
        f"latitude={lats}&longitude={lons}&start_date={start_date}&end_date={end_date}"
        "&hourly=visibility,relative_humidity_2m,dew_point_2m,temperature_2m,wind_speed_10m,precipitation"
        "&timezone=Asia%2FKolkata"
    )
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "WinterShield-AI/2.0"})
            data = json.loads(urllib.request.urlopen(req, timeout=45).read())
            items = data if isinstance(data, list) else [data]
            frames = []
            for (code, _, _), item in zip(stations_batch, items):
                h = item["hourly"]
                f = pd.DataFrame({
                    "station_code": code,
                    "arr_hour": pd.to_datetime(h["time"]),
                    "visibility_m": h["visibility"],
                    "rel_humidity": h["relative_humidity_2m"],
                    "dew_point_c": h["dew_point_2m"],
                    "temp_c": h["temperature_2m"],
                    "wind_kmh": h["wind_speed_10m"],
                    "precip_mm": h["precipitation"],
                })
                frames.append(f)
            return pd.concat(frames, ignore_index=True)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = 15 * (attempt + 1)
                log(f"  Rate-limited (429), sleeping {wait}s...")
                time.sleep(wait)
                continue
            if attempt == 4:
                log(f"  Batch failed ({start_date}..{end_date}): {e}")
                return pd.DataFrame()
            time.sleep(3 * (attempt + 1))
        except Exception as e:
            if attempt == 4:
                log(f"  Batch failed for {len(stations_batch)} stations ({start_date}..{end_date}): {e}")
                return pd.DataFrame()
            time.sleep(3 * (attempt + 1))
    return pd.DataFrame()


def fetch_all_weather(stations_df):
    cache_path = RAW / "weather_cache.parquet"
    if cache_path.exists():
        cached = pd.read_parquet(cache_path)
        counts = cached.groupby("station_code")["arr_hour"].count()
        have = set(counts[counts >= 2000].index)
        todo = stations_df[~stations_df["station_code"].isin(have)]
        if todo.empty:
            log(f"Using cached hourly weather for {len(have)} stations")
            return cached
    else:
        cached = pd.DataFrame()
        todo = stations_df

    pts = list(todo[["station_code", "lat", "lon"]].itertuples(index=False, name=None))
    batches = [pts[i:i + 50] for i in range(0, len(pts), 50)]
    log(f"Fetching Open-Meteo historical hourly weather for {len(pts)} remaining stations ({len(batches)} batches x 2 windows)...")

    parts = []
    for b in batches:
        for s_dt, e_dt in ((TRAIN_START, TRAIN_END), (TEST_START, TEST_END)):
            df_part = _fetch_weather_batch(b, s_dt, e_dt)
            if not df_part.empty:
                parts.append(df_part)
            time.sleep(1.5)

    new_wx = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    all_wx = pd.concat([cached, new_wx], ignore_index=True) if not cached.empty else new_wx
    if not all_wx.empty:
        all_wx = all_wx.drop_duplicates(["station_code", "arr_hour"])
        all_wx.to_parquet(cache_path, index=False)
        log(f"Cached {len(all_wx):,} hourly weather rows across {all_wx['station_code'].nunique()} stations")
    return all_wx


def build_route_stops(df, coords):
    """Canonical route table per train with segment distances and observed speed/recovery percentiles."""
    # Latest scheduled timetable per train
    latest_date = df.groupby("train_number")["start_date"].transform("max")
    canon = df[df["start_date"] == latest_date].sort_values(["train_number", "seq"]).drop_duplicates(["train_number", "seq"])
    canon = canon.copy()
    canon["lat"] = canon["station_code"].map(coords["lat"])
    canon["lon"] = canon["station_code"].map(coords["lon"])
    canon["station_name"] = canon["station_code"].map(coords["name"]).fillna(canon["station_code"])

    # Segment stats from train split only (avoid test leakage!)
    train_df = df[df["split"] == "train"].sort_values(["train_number", "start_date", "seq"]).copy()
    g = train_df.groupby(["train_number", "start_date"], sort=False)
    train_df["to_station"] = g["station_code"].shift(-1)
    train_df["sched_dep_t"] = train_df["scheduled_departure"].fillna(train_df["scheduled_arrival"])
    train_df["sched_arr_next"] = g["scheduled_arrival"].shift(-1).fillna(g["scheduled_departure"].shift(-1))
    train_df["actual_dep_t"] = train_df["actual_departure"].fillna(train_df["actual_arrival"])
    train_df["actual_arr_next"] = g["actual_arrival"].shift(-1).fillna(g["actual_departure"].shift(-1))
    train_df["actual_run_min"] = (train_df["actual_arr_next"] - train_df["actual_dep_t"]).dt.total_seconds() / 60.0
    train_df = train_df[train_df["actual_run_min"].between(2, 900)]
    seg_stats = (
        train_df.groupby(["train_number", "station_code", "to_station"])["actual_run_min"]
        .agg(
            obsRuns="count",
            medRunMin="median",
            p20FastRunMin=lambda s: float(np.quantile(s, 0.2)),
            p80SlowRunMin=lambda s: float(np.quantile(s, 0.8)),
        )
        .reset_index()
    )

    cg = canon.groupby("train_number", sort=False)
    canon["to_station"] = cg["station_code"].shift(-1)
    canon["to_lat"] = cg["lat"].shift(-1)
    canon["to_lon"] = cg["lon"].shift(-1)
    canon["sched_dep_t"] = canon["scheduled_departure"].fillna(canon["scheduled_arrival"])
    canon["sched_arr_next"] = cg["scheduled_arrival"].shift(-1).fillna(cg["scheduled_departure"].shift(-1))
    canon["segKm"] = np.where(
        canon["to_station"].notna(),
        haversine_km(canon["lat"], canon["lon"], canon["to_lat"], canon["to_lon"]).round(2),
        0.0,
    )
    canon["schedRunMin"] = np.where(
        canon["to_station"].notna(),
        ((canon["sched_arr_next"] - canon["sched_dep_t"]).dt.total_seconds() / 60.0).round(1),
        0.0,
    )
    canon["haltMin"] = (
        ((canon["scheduled_departure"] - canon["scheduled_arrival"]).dt.total_seconds() / 60.0)
        .fillna(0.0)
        .clip(lower=0.0, upper=120.0)
        .round(1)
    )
    canon = canon.merge(seg_stats, on=["train_number", "station_code", "to_station"], how="left")
    canon["schedArr"] = canon["scheduled_arrival"].dt.strftime("%H:%M").fillna("")
    canon["schedDep"] = canon["scheduled_departure"].dt.strftime("%H:%M").fillna("")

    keep = [
        "train_number", "seq", "station_code", "station_name", "lat", "lon",
        "schedArr", "schedDep", "haltMin", "to_station", "segKm", "schedRunMin",
        "obsRuns", "medRunMin", "p20FastRunMin", "p80SlowRunMin",
    ]
    out = canon[keep].rename(columns={"train_number": "train", "station_code": "station", "station_name": "name"})
    for col in ("medRunMin", "p20FastRunMin", "p80SlowRunMin"):
        out[col] = out[col].round(1)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    coords = load_coords()
    df = load_cnb_runs()
    coords = interpolate_missing_coords(df, coords)
    segs = build_segment_table(df, coords)

    unique_stations = (
        segs[["to_station", "to_lat", "to_lon"]]
        .drop_duplicates("to_station")
        .rename(columns={"to_station": "station_code", "to_lat": "lat", "to_lon": "lon"})
    )
    wx = fetch_all_weather(unique_stations)
    if not wx.empty:
        segs = segs.merge(wx, left_on=["to_station", "arr_hour"], right_on=["station_code", "arr_hour"], how="left")
        segs["dew_spread_c"] = segs["temp_c"] - segs["dew_point_c"]
        segs["is_fog"] = (segs["visibility_m"] < 1000).astype("float")
    segs.to_parquet(OUT / "segments.parquet", index=False)

    route_stops = build_route_stops(df, coords)
    route_stops.to_csv(OUT / "route_stops.csv", index=False)
    log(f"Wrote {len(segs):,} segments -> {OUT / 'segments.parquet'}")
    log(f"Wrote {len(route_stops):,} route stops -> {OUT / 'route_stops.csv'}")


if __name__ == "__main__":
    main()
