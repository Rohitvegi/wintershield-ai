"""Build WinterShield's tables from real public data (last winter at one station).

Run on a laptop with normal internet (downloads about 200 MB the first time):

    pip install -r datasets/scripts/requirements.txt
    python datasets/scripts/build_dataset.py            # Kanpur Central, Dec 2025 - Feb 2026

Inputs
  Train runs  : Hugging Face pjay-in/indian-railways-delays, subset 2025-02-08_2026-02-07
                (CC-BY-4.0; Kaggle original MIT, credit rxydenxd)
  Fog days    : NOAA Integrated Surface Database, hourly visibility at the nearest
                Indian airport station(s); fog = visibility < 1 km between 20:00 the
                evening before and 10:00, India time.
                Fallback (--fog-source openmeteo or NOAA unreachable): Open-Meteo
                reanalysis humidity >= 97 % with wind < 10 km/h in the same window,
                labelled as an ESTIMATE in fog_days.csv.

Outputs (datasets/processed/, loaded into DynamoDB by infra/load_data.py)
  timetable.csv    each train calling at the station: schedule, winter delay stats, route
  connections.csv  each train pair A -> B at the station: days it worked / failed,
                   split into fog days and clear days (failed = Train B had actually
                   left before Train A actually arrived + 15 min transfer)
  fog_days.csv     each winter date: foggy, clear or unknown, and the source
  meta.json        when and how the tables were made
"""
import argparse
import io
import json
import math
import sys
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "processed"
RAW = ROOT / "raw"

REPO = "pjay-in/indian-railways-delays"
SUBSET = "2025-02-08_2026-02-07"
STATIONS = {"CNB": ("Kanpur Central", 26.4537, 80.3507)}
FOG_VIS_M = 1000
TRANSFER_MIN = 15
MIN_GAP, MAX_GAP = 15, 240  # scheduled minutes between A's arrival and B's departure
COLUMNS = [
    "train_number", "train_name", "start_date", "seq", "station_code",
    "scheduled_arrival", "scheduled_departure", "actual_arrival", "actual_departure",
    "arrival_delay_min", "departure_delay_min",
]


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- train runs

def download_runs(start=None, end=None):
    from concurrent.futures import ThreadPoolExecutor
    import re
    from huggingface_hub import HfApi, hf_hub_download

    files = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet")]
    if start and end:
        lo, hi = start - timedelta(days=2), end + timedelta(days=1)
        chosen = []
        for f in files:
            m = re.search(r"(\d{4}-\d{2}-\d{2})\.parquet$", f)
            if m:
                d = date.fromisoformat(m.group(1))
                if lo <= d <= hi:
                    chosen.append(f)
    else:
        chosen = [f for f in files if SUBSET in f] or files
    if not chosen:
        chosen = [f for f in files if SUBSET in f] or files
    log(f"Downloading {len(chosen)} parquet file(s) from {REPO} (cached after the first run)")
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(lambda f: hf_hub_download(REPO, f, repo_type="dataset", cache_dir=str(RAW / "hf")), chosen))


def to_ist_naive(s):
    s = pd.to_datetime(s, errors="coerce")
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return s


def load_runs(paths, station, start, end):
    """All rows at the station (for schedules/delays) and the routes of those trains."""
    import pyarrow.dataset as ds

    dset = ds.dataset(paths, format="parquet")
    have = set(dset.schema.names)
    cols = [c for c in COLUMNS if c in have]
    at = dset.to_table(columns=cols, filter=ds.field("station_code") == station).to_pandas()
    for c in ("scheduled_arrival", "scheduled_departure", "actual_arrival", "actual_departure"):
        at[c] = to_ist_naive(at[c])
    at["train_number"] = at["train_number"].astype(str)
    when = at["scheduled_arrival"].fillna(at["scheduled_departure"])
    lo = pd.Timestamp(start) - pd.Timedelta(days=1)
    hi = pd.Timestamp(end) + pd.Timedelta(days=1)
    at = at[(when >= lo) & (when < hi)].copy()
    if at.empty:
        sys.exit(f"No runs at {station} between {start} and {end} in the dataset")
    log(f"{len(at):,} train stops at {station}, {at['train_number'].nunique()} trains")

    trains = sorted(at["train_number"].unique())
    route = dset.to_table(
        columns=["train_number", "start_date", "seq", "station_code"],
        filter=ds.field("train_number").isin(trains),
    ).to_pandas()
    route["train_number"] = route["train_number"].astype(str)
    return at, route


def downstream_stops(route, station):
    """For each train, the stations it calls at after `station` (from its latest run)."""
    out = {}
    for train, g in route.groupby("train_number"):
        latest = g[g["start_date"] == g["start_date"].max()].sort_values("seq")
        codes = latest["station_code"].tolist()
        if station in codes:
            out[train] = codes[codes.index(station) + 1:]
    return out


# ---------------------------------------------------------------- fog days

def fog_date(ts):
    """The 'fog night' a moment belongs to: 20:00 on D-1 .. 19:59 on D -> D.
    The fog window checked for D is 20:00 on D-1 to 10:00 on D."""
    return (ts + pd.Timedelta(hours=4)).dt.date


def _get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "WinterShield-AI hackathon"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _km(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = 0.5 - math.cos((lat2 - lat1) * p) / 2 + math.cos(lat1 * p) * math.cos(lat2 * p) * (1 - math.cos((lon2 - lon1) * p)) / 2
    return 12742 * math.asin(math.sqrt(a))


def windows(start, end):
    days = pd.date_range(start, end, freq="D")
    return days, {d.date(): (d - pd.Timedelta(hours=4), d + pd.Timedelta(hours=10)) for d in days}


def fog_from_noaa(lat, lon, start, end, max_km=150):
    hist = pd.read_csv(io.BytesIO(_get("https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv")), dtype=str)
    hist = hist[(hist["CTRY"] == "IN") & (hist["END"].astype(float) >= int(f"{end:%Y%m%d}"))].copy()
    hist["km"] = [_km(lat, lon, float(a), float(b)) for a, b in zip(hist["LAT"], hist["LON"])]
    hist = hist[hist["km"] <= max_km].sort_values("km")
    if hist.empty:
        raise RuntimeError(f"No NOAA stations within {max_km} km")

    for _, st in hist.iterrows():
        sid = f"{st['USAF']}{st['WBAN']}"
        frames = []
        for year in sorted({start.year, end.year}):
            try:
                frames.append(pd.read_csv(io.BytesIO(_get(
                    f"https://www.ncei.noaa.gov/data/global-hourly/access/{year}/{sid}.csv")),
                    usecols=["DATE", "VIS"], dtype=str))
            except Exception:
                pass
        if not frames:
            continue
        obs = pd.concat(frames)
        obs["vis"] = pd.to_numeric(obs["VIS"].str.split(",").str[0], errors="coerce")
        obs = obs[obs["vis"].notna() & (obs["vis"] < 999999)]
        obs["t"] = pd.to_datetime(obs["DATE"]) + pd.Timedelta(hours=5, minutes=30)  # UTC -> IST
        days, win = windows(start, end)
        rows = []
        for d, (a, b) in win.items():
            v = obs.loc[(obs["t"] >= a) & (obs["t"] <= b), "vis"]
            fog = None if len(v) < 4 else bool((v < FOG_VIS_M).any())
            rows.append({"date": d, "fog": fog, "minVisibilityM": None if v.empty else int(v.min()), "obs": len(v)})
        out = pd.DataFrame(rows)
        if out["fog"].notna().mean() >= 0.6:  # station must actually report most nights
            name = f"NOAA ISD {st['STATION NAME'].title()} ({sid}, {st['km']:.0f} km)"
            out["source"], out["label"] = name, "OBSERVED"
            return out
        log(f"  {sid} {st['STATION NAME']}: too few visibility reports, trying next station")
    raise RuntimeError("No nearby NOAA station with enough visibility reports")


def fog_from_openmeteo(lat, lon, start, end):
    url = (
        "https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={lat}&longitude={lon}&start_date={start - timedelta(days=1)}&end_date={end}"
        "&hourly=relative_humidity_2m,wind_speed_10m&timezone=Asia%2FKolkata"
    )
    h = json.loads(_get(url))["hourly"]
    obs = pd.DataFrame({"t": pd.to_datetime(h["time"]), "rh": h["relative_humidity_2m"], "wind": h["wind_speed_10m"]})
    days, win = windows(start, end)
    rows = []
    for d, (a, b) in win.items():
        w = obs[(obs["t"] >= a) & (obs["t"] <= b)].dropna()
        fog = None if w.empty else bool(((w["rh"] >= 97) & (w["wind"] < 10)).any())
        rows.append({"date": d, "fog": fog, "minVisibilityM": None, "obs": len(w)})
    out = pd.DataFrame(rows)
    out["source"] = "Open-Meteo reanalysis: humidity >= 97% and wind < 10 km/h (proxy, no visibility)"
    out["label"] = "ESTIMATE"
    return out


# ---------------------------------------------------------------- tables

def hhmm_mode(s):
    s = s.dropna()
    return s.dt.strftime("%H:%M").mode().iloc[0] if not s.empty else ""


def med(s):
    s = s.dropna()
    return int(round(s.median())) if len(s) else ""


def p80(s):
    s = s.dropna()
    return int(round(s.quantile(0.8))) if len(s) else ""


def build_timetable(at, fog_by_date, station, downstream):
    at = at.copy()
    at["fog"] = fog_date(at["scheduled_arrival"].fillna(at["scheduled_departure"])).map(fog_by_date)
    rows = []
    for train, g in at.groupby("train_number"):
        fog, clear = g[g["fog"] == True], g[g["fog"] == False]  # noqa: E712
        stops = downstream.get(train, [])
        rows.append({
            "pk": f"{station}#{train}", "station": station, "train": train,
            "name": g["train_name"].dropna().mode().iloc[0] if g["train_name"].notna().any() else "",
            "schedArr": hhmm_mode(g["scheduled_arrival"]), "schedDep": hhmm_mode(g["scheduled_departure"]),
            "runs": len(g),
            "arrDelayFogMed": med(fog["arrival_delay_min"]), "arrDelayClearMed": med(clear["arrival_delay_min"]),
            "arrDelayAllMed": med(g["arrival_delay_min"]),
            "arrDelayFogP80": p80(fog["arrival_delay_min"]), "arrDelayClearP80": p80(clear["arrival_delay_min"]),
            "depDelayFogMed": med(fog["departure_delay_min"]), "depDelayClearMed": med(clear["departure_delay_min"]),
            "depDelayAllMed": med(g["departure_delay_min"]),
            "downstream": " ".join(stops), "finalStation": stops[-1] if stops else "",
            "label": "OBSERVED",
        })
    return pd.DataFrame(rows)


def build_connections(at, fog_by_date, station, period, min_days):
    arr = at[at["scheduled_arrival"].notna()][
        ["train_number", "train_name", "scheduled_arrival", "actual_arrival"]].rename(
        columns={"train_number": "A", "train_name": "nameA"})
    dep = at[at["scheduled_departure"].notna()][
        ["train_number", "train_name", "scheduled_departure", "actual_departure", "departure_delay_min"]].rename(
        columns={"train_number": "B", "train_name": "nameB"})

    # Candidate pairs from typical times of day
    ta = arr.groupby("A")["scheduled_arrival"].agg(lambda s: s.dt.hour.mul(60).add(s.dt.minute).mode().iloc[0])
    tb = dep.groupby("B")["scheduled_departure"].agg(lambda s: s.dt.hour.mul(60).add(s.dt.minute).mode().iloc[0])
    pairs = pd.DataFrame([(a, b, (mb - ma) % 1440) for a, ma in ta.items() for b, mb in tb.items() if a != b],
                         columns=["A", "B", "gap"])
    pairs = pairs[(pairs["gap"] >= MIN_GAP) & (pairs["gap"] <= MAX_GAP)]
    log(f"{len(pairs):,} candidate connections ({MIN_GAP}-{MAX_GAP} min apart on the timetable)")

    # Match each run of A with the run of B scheduled `gap` minutes later (same journey)
    ev = arr.merge(pairs, on="A")
    ev["key"] = (ev["scheduled_arrival"] + pd.to_timedelta(ev["gap"], unit="m")).dt.floor("min")
    dep = dep.assign(key=dep["scheduled_departure"].dt.floor("min"))
    ev = ev.merge(dep, on=["B", "key"], how="inner")
    ev = ev[ev["actual_arrival"].notna() & ev["actual_departure"].notna()].copy()
    ev["margin"] = (ev["actual_departure"] - ev["actual_arrival"]).dt.total_seconds() / 60 - TRANSFER_MIN
    ev["failed"] = ev["margin"] < 0
    ev["fog"] = fog_date(ev["scheduled_arrival"]).map(fog_by_date)

    rows = []
    for (a, b), g in ev.groupby(["A", "B"]):
        known = g[g["fog"].notna()]
        if len(known) < min_days:
            continue
        fog, clear = known[known["fog"] == True], known[known["fog"] == False]  # noqa: E712
        rows.append({
            "pk": f"{station}#{a}#{b}", "station": station, "trainA": a,
            "nameA": g["nameA"].dropna().mode().iloc[0] if g["nameA"].notna().any() else "",
            "trainB": b, "nameB": g["nameB"].dropna().mode().iloc[0] if g["nameB"].notna().any() else "",
            "arrA": f"{int(ta[a]) // 60:02d}:{int(ta[a]) % 60:02d}",
            "depB": f"{int(tb[b]) // 60:02d}:{int(tb[b]) % 60:02d}",
            "gapMin": int(g["gap"].iloc[0]),
            "fogDays": len(fog), "fogFailed": int(fog["failed"].sum()),
            "clearDays": len(clear), "clearFailed": int(clear["failed"].sum()),
            "allDays": len(known), "allFailed": int(known["failed"].sum()),
            "typicalDelayB": med(g["departure_delay_min"]),
            "medianMarginMin": med(g["margin"]),
            "period": period, "label": "OBSERVED",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--station", default="CNB", choices=sorted(STATIONS))
    ap.add_argument("--start", default="2025-12-01")
    ap.add_argument("--end", default="2026-02-07")
    ap.add_argument("--fog-source", default="auto", choices=["auto", "noaa", "openmeteo"])
    ap.add_argument("--min-days", type=int, default=20, help="drop connections with fewer observed days")
    ap.add_argument("--parquet", nargs="*", help="use local parquet files instead of downloading")
    args = ap.parse_args(argv)

    station = args.station
    name, lat, lon = STATIONS[station]
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    period = f"{start:%d %b %Y} - {end:%d %b %Y}"

    log(f"Fog days for {name}, {period}")
    fog = None
    if args.fog_source in ("auto", "noaa"):
        try:
            fog = fog_from_noaa(lat, lon, start, end)
        except Exception as e:
            if args.fog_source == "noaa":
                raise
            log(f"  NOAA failed ({e}); using the Open-Meteo humidity proxy instead")
    if fog is None:
        fog = fog_from_openmeteo(lat, lon, start, end)
    known = fog["fog"].dropna()
    log(f"  {int(known.sum())} fog nights, {int((~known.astype(bool)).sum())} clear, "
        f"{int(fog['fog'].isna().sum())} unknown  [{fog['source'].iloc[0]}]")
    fog_by_date = dict(zip(fog["date"], fog["fog"]))

    paths = args.parquet or download_runs(start, end)
    at, route = load_runs(paths, station, start, end)
    timetable = build_timetable(at, fog_by_date, station, downstream_stops(route, station))
    connections = build_connections(at, fog_by_date, station, period, args.min_days)
    if connections.empty:
        sys.exit("No connections with enough observed days; try --min-days 10")

    OUT.mkdir(parents=True, exist_ok=True)
    fog.to_csv(OUT / "fog_days.csv", index=False)
    timetable.to_csv(OUT / "timetable.csv", index=False)
    connections.sort_values("allDays", ascending=False).to_csv(OUT / "connections.csv", index=False)
    meta = {
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "station": station, "period": period, "transferMinAssumed": TRANSFER_MIN,
        "fogDefinition": f"visibility < {FOG_VIS_M} m between 20:00 (previous day) and 10:00 IST",
        "fogSource": fog["source"].iloc[0], "fogLabel": fog["label"].iloc[0],
        "trainSource": f"huggingface.co/datasets/{REPO} ({SUBSET}), CC-BY-4.0",
        "trains": len(timetable), "connections": len(connections),
        "fogNights": int(known.sum()), "clearNights": int((~known.astype(bool)).sum()),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    log(f"Wrote {len(timetable)} trains and {len(connections)} connections to {OUT}")
    risky = connections.assign(r=connections["fogFailed"] / connections["fogDays"].clip(lower=1))
    log("Riskiest on fog days:")
    for _, r in risky.sort_values("r", ascending=False).head(5).iterrows():
        log(f"  {r.trainA} -> {r.trainB}  {r.fogFailed}/{r.fogDays} fog days failed, "
            f"{r.clearFailed}/{r.clearDays} clear days")


if __name__ == "__main__":
    main()
