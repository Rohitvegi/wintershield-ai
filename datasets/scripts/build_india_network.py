"""Build the all-India 11,002-train SQLite network (`datasets/processed/network.db`)
from `indian_railways_combined.parquet` + `stations_coords.csv`, applying
anomaly filtering and category normalization (PREMIUM / EXPRESS / LOCAL).
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "processed"
COMBINED = Path("C:/Users/rohit/Downloads/indian_railways_combined.parquet")
COORDS_CSV = OUT / "stations_coords.csv"
DB_PATH = OUT / "network.db"

PREMIUM_CATS = {"RAJ", "SHT", "VNDB", "GBR", "DUR", "TEJ", "HUM"}
EXPRESS_CATS = {"SUF", "MEX", "EXP", "SPL", "ANT", "JS"}


def log(msg):
    print(msg, flush=True)


def cat_tier(cat):
    c = (str(cat or "")).strip().upper()
    if c in PREMIUM_CATS:
        return "PREMIUM"
    if c in EXPRESS_CATS:
        return "EXPRESS"
    if c in ("PAS", "MEMU", "DEMU", "DMU", "SUB", "EMU"):
        return "LOCAL"
    return "OTHER"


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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    coords = pd.read_csv(COORDS_CSV, dtype={"station_code": str})
    coords["station_code"] = coords["station_code"].str.strip().str.upper()
    coords = coords.drop_duplicates("station_code").set_index("station_code")

    log(f"Loading {COMBINED} ...")
    cols = [
        "train_number", "train_name", "category", "start_date", "status", "seq", "station_code",
        "scheduled_arrival", "scheduled_departure", "actual_arrival", "actual_departure",
        "arrival_delay_min", "departure_delay_min",
    ]
    df = pq.read_table(COMBINED, columns=cols).to_pandas()
    df["train_number"] = df["train_number"].astype(str).str.strip()
    df["station_code"] = df["station_code"].astype(str).str.strip().str.upper()
    df["category"] = df["category"].fillna("").astype(str).str.strip().str.upper()
    df["status"] = df["status"].fillna("completed").astype(str).str.strip().str.lower()
    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")
    for c in ("scheduled_arrival", "scheduled_departure", "actual_arrival", "actual_departure"):
        df[c] = to_ist_naive(df[c])
    log(f"Loaded {len(df):,} rows across {df['train_number'].nunique():,} trains")

    # Quality gate (aligned with preprocessing.py): exact dedup, conflict detection, completed runs
    df = df[df["train_number"].ne("") & df["station_code"].ne("") & df["start_date"].notna() & (df["seq"] >= 1)].copy()
    before_dedup = len(df)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    exact_removed = before_dedup - len(df)
    conflict_mask = df.duplicated(subset=["train_number", "start_date", "seq"], keep=False).to_numpy()
    df = df.sort_values(["train_number", "start_date", "seq"]).reset_index(drop=True)
    conflict_mask = df.duplicated(subset=["train_number", "start_date", "seq"], keep=False).to_numpy()
    df["is_clean_journey"] = (df["status"] == "completed") & (~conflict_mask)
    log(f"Quality gate: exact_removed={exact_removed:,}, conflicting_rows={int(conflict_mask.sum()):,}, clean_rows={int(df['is_clean_journey'].sum()):,}")

    # 1. Modal canonical routes per train (avoids picking a one-off diverted run as canonical timetable)
    clean_runs = df[df["is_clean_journey"]]
    route_sigs = (
        clean_runs.groupby(["train_number", "start_date"], sort=False)["station_code"]
        .agg(lambda s: "|".join(s.tolist()))
        .reset_index(name="sig")
    )
    sig_counts = route_sigs.groupby(["train_number", "sig"]).size().rename("cnt").reset_index()
    modal_sigs = (
        sig_counts.sort_values(["train_number", "cnt"], ascending=[True, False])
        .drop_duplicates("train_number")
        .merge(route_sigs, on=["train_number", "sig"])
        .sort_values(["train_number", "start_date"])
        .drop_duplicates("train_number", keep="last")[["train_number", "start_date"]]
    )
    canon = clean_runs.merge(modal_sigs, on=["train_number", "start_date"], how="inner")
    if canon["train_number"].nunique() < df["train_number"].nunique():
        missing_tr = set(df["train_number"].unique()) - set(canon["train_number"].unique())
        sub = df[df["train_number"].isin(missing_tr)]
        latest_m = sub.groupby("train_number")["start_date"].transform("max")
        canon = pd.concat([canon, sub[sub["start_date"] == latest_m]], ignore_index=True)
    canon = canon.drop_duplicates(["train_number", "seq"]).sort_values(["train_number", "seq"]).reset_index(drop=True)

    # Interpolate any missing coordinates along canonical routes
    coord_map = coords[["lat", "lon"]].to_dict("index")
    name_map = coords["name"].to_dict()
    for _, g in canon.groupby("train_number", sort=False):
        codes = g["station_code"].tolist()
        for idx, code in enumerate(codes):
            if code in coord_map:
                continue
            pi = next((j for j in range(idx - 1, -1, -1) if codes[j] in coord_map), None)
            ni = next((j for j in range(idx + 1, len(codes)) if codes[j] in coord_map), None)
            if pi is not None and ni is not None:
                frac = (idx - pi) / (ni - pi)
                p1, p2 = coord_map[codes[pi]], coord_map[codes[ni]]
                coord_map[code] = {
                    "lat": round(p1["lat"] + frac * (p2["lat"] - p1["lat"]), 6),
                    "lon": round(p1["lon"] + frac * (p2["lon"] - p1["lon"]), 6),
                }
            elif pi is not None or ni is not None:
                ref = coord_map[codes[pi if pi is not None else ni]]
                coord_map[code] = {"lat": ref["lat"], "lon": ref["lon"]}

    canon["lat"] = canon["station_code"].map(lambda c: coord_map.get(c, {}).get("lat"))
    canon["lon"] = canon["station_code"].map(lambda c: coord_map.get(c, {}).get("lon"))

    cg = canon.groupby("train_number", sort=False)
    canon["to_station"] = cg["station_code"].shift(-1)
    canon["to_lat"] = cg["lat"].shift(-1)
    canon["to_lon"] = cg["lon"].shift(-1)
    canon["sched_dep_t"] = canon["scheduled_departure"].fillna(canon["scheduled_arrival"])
    canon["sched_arr_next"] = cg["scheduled_arrival"].shift(-1).fillna(cg["scheduled_departure"].shift(-1))
    canon["seg_km"] = np.where(
        canon["to_station"].notna() & canon["lat"].notna() & canon["to_lat"].notna(),
        haversine_km(canon["lat"], canon["lon"], canon["to_lat"], canon["to_lon"]).round(2),
        0.0,
    )
    canon["sched_run_min"] = np.where(
        canon["to_station"].notna(),
        ((canon["sched_arr_next"] - canon["sched_dep_t"]).dt.total_seconds() / 60.0).clip(lower=1.0, upper=900.0).round(1),
        0.0,
    )
    canon["halt_min"] = (
        ((canon["scheduled_departure"] - canon["scheduled_arrival"]).dt.total_seconds() / 60.0)
        .fillna(0.0).clip(lower=0.0, upper=120.0).round(1)
    )
    canon["sched_arr"] = canon["scheduled_arrival"].dt.strftime("%H:%M").fillna("")
    canon["sched_dep"] = canon["scheduled_departure"].dt.strftime("%H:%M").fillna("")
    log(f"Canonical route stops: {len(canon):,} across {canon['train_number'].nunique():,} trains")

    # 2. Compute winter-season (Nov-Feb) segment priors across clean journeys only
    df["month"] = df["start_date"].dt.month
    df["is_winter"] = df["month"].isin([11, 12, 1, 2])
    g = df.groupby(["train_number", "start_date"], sort=False)
    df["to_station"] = g["station_code"].shift(-1)
    df["seq_to"] = g["seq"].shift(-1)
    df["actual_dep_t"] = df["actual_departure"].fillna(df["actual_arrival"])
    df["actual_arr_next"] = g["actual_arrival"].shift(-1).fillna(g["actual_departure"].shift(-1))
    df["prev_arr_delay"] = df["arrival_delay_min"].fillna(df["departure_delay_min"])
    df["next_arr_delay"] = g["arrival_delay_min"].shift(-1).fillna(g["departure_delay_min"].shift(-1))
    df["net_delta"] = df["next_arr_delay"] - df["prev_arr_delay"]

    # Preprocessing anomaly rules: drop non-completed, conflicting, reversed actual timestamps, or |jump| >= 120 min
    ts_order_ok = df["actual_arr_next"].isna() | df["actual_dep_t"].isna() | (df["actual_arr_next"] >= df["actual_dep_t"])
    valid_seg = (
        df["is_clean_journey"]
        & df["to_station"].notna()
        & (df["seq_to"] == df["seq"] + 1)
        & (df["to_station"] != df["station_code"])
        & ts_order_ok
        & df["net_delta"].between(-90, 119.9)
    )
    seg_obs = df.loc[valid_seg, ["train_number", "station_code", "to_station", "net_delta", "is_winter", "arrival_delay_min"]]

    # Prefer winter runs when >= 3 runs exist, else use all-season runs; store both median and winsorized mean
    seg_obs["net_w"] = seg_obs["net_delta"].clip(-30, 90)
    win_obs = seg_obs[seg_obs["is_winter"]]
    pair_win = win_obs.groupby(["station_code", "to_station"])["net_w"].agg(["count", "median", "mean"]).reset_index()
    pair_all = seg_obs.groupby(["station_code", "to_station"])["net_w"].agg(["count", "median", "mean"]).reset_index()
    pair = pair_all.merge(pair_win, on=["station_code", "to_station"], how="left", suffixes=("_all", "_win"))
    use_win = pair["count_win"].fillna(0) >= 3
    pair["med_delta"] = np.where(use_win, pair["median_win"], pair["median_all"]).round(2)
    pair["mean_delta"] = np.where(use_win, pair["mean_win"], pair["mean_all"]).round(2)
    pair["runs"] = np.where(use_win, pair["count_win"], pair["count_all"]).astype(int)
    pair = pair[pair["runs"] >= 3][["station_code", "to_station", "med_delta", "mean_delta", "runs"]].rename(
        columns={"station_code": "from_station"}
    )

    tr_pair_all = seg_obs.groupby(["train_number", "station_code", "to_station"])["net_w"].agg(["count", "median", "mean"]).reset_index()
    tr_pair_win = win_obs.groupby(["train_number", "station_code", "to_station"])["net_w"].agg(["count", "median", "mean"]).reset_index()
    tr_pair = tr_pair_all.merge(tr_pair_win, on=["train_number", "station_code", "to_station"], how="left", suffixes=("_all", "_win"))
    use_tr_win = tr_pair["count_win"].fillna(0) >= 3
    tr_pair["med_delta"] = np.where(use_tr_win, tr_pair["median_win"], tr_pair["median_all"]).round(2)
    tr_pair["mean_delta"] = np.where(use_tr_win, tr_pair["mean_win"], tr_pair["mean_all"]).round(2)
    tr_pair["runs"] = np.where(use_tr_win, tr_pair["count_win"], tr_pair["count_all"]).astype(int)
    tr_pair = tr_pair[tr_pair["runs"] >= 5][["train_number", "station_code", "to_station", "med_delta", "mean_delta"]].rename(
        columns={"station_code": "from_station"}
    )

    # Train metadata table (include winter mean arrival delay!)
    df_win = df[df["is_winter"]]
    win_delay = df_win.groupby("train_number")["arrival_delay_min"].mean().rename("win_mean_delay")
    tr_delay = df.groupby("train_number").agg(
        name=("train_name", lambda s: s.dropna().iloc[-1] if len(s.dropna()) else ""),
        category=("category", lambda s: s[s != ""].iloc[-1] if len(s[s != ""]) else "OTHER"),
        med_arr_delay=("arrival_delay_min", "median"),
        mean_arr_delay=("arrival_delay_min", "mean"),
    ).reset_index()
    tr_delay = tr_delay.merge(win_delay, on="train_number", how="left")
    tr_delay["tier"] = tr_delay["category"].map(cat_tier)
    tr_delay["med_arr_delay"] = tr_delay["med_arr_delay"].fillna(0.0).round(1)
    tr_delay["mean_arr_delay"] = tr_delay["win_mean_delay"].fillna(tr_delay["mean_arr_delay"]).fillna(15.0).clip(0.0, 300.0).round(1)
    tr_delay = tr_delay.drop(columns=["win_mean_delay"])
    stop_counts = canon.groupby("train_number")["seq"].count().rename("stop_count")
    tr_delay = tr_delay.merge(stop_counts, on="train_number", how="inner")

    # Station metadata table
    st_counts = canon.groupby("station_code")["train_number"].nunique().rename("train_count").reset_index()
    st_counts["name"] = st_counts["station_code"].map(lambda c: name_map.get(c, c))
    st_counts["lat"] = st_counts["station_code"].map(lambda c: coord_map.get(c, {}).get("lat"))
    st_counts["lon"] = st_counts["station_code"].map(lambda c: coord_map.get(c, {}).get("lon"))

    # 3. Write indexed SQLite DB
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = sqlite3.connect(DB_PATH)
    st_counts.to_sql("stations", conn, index=False)
    tr_delay.rename(columns={"train_number": "train"}).to_sql("trains", conn, index=False)
    canon_out = canon[[
        "train_number", "seq", "station_code", "lat", "lon",
        "sched_arr", "sched_dep", "halt_min", "to_station", "seg_km", "sched_run_min",
    ]].rename(columns={"train_number": "train", "station_code": "station"})
    canon_out.to_sql("stops", conn, index=False)
    pair.to_sql("seg_priors", conn, index=False)
    tr_pair.rename(columns={"train_number": "train"}).to_sql("train_seg_priors", conn, index=False)

    cur = conn.cursor()
    cur.execute("CREATE INDEX idx_stops_station ON stops(station, train, seq)")
    cur.execute("CREATE INDEX idx_stops_train ON stops(train, seq)")
    cur.execute("CREATE INDEX idx_seg_priors ON seg_priors(from_station, to_station)")
    cur.execute("CREATE INDEX idx_tr_seg_priors ON train_seg_priors(train, from_station, to_station)")
    cur.execute("CREATE INDEX idx_trains_pk ON trains(train)")
    cur.execute("CREATE INDEX idx_stations_pk ON stations(station_code)")
    conn.commit()
    conn.close()
    log(
        f"Built {DB_PATH} ({DB_PATH.stat().st_size / 1e6:.1f} MB): "
        f"{len(st_counts):,} stations, {len(tr_delay):,} trains, {len(canon_out):,} stops, "
        f"{len(pair):,} segment priors, {len(tr_pair):,} train-segment priors"
    )


if __name__ == "__main__":
    main()
