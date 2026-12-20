"""WinterShield AI - where the risk engine reads its tables from.

Sources:
  DATA_SOURCE=csv       (default, laptop)  datasets/processed/* (including network.db when present),
                                           or datasets/sample/*.csv when DATA_DIR points to sample/
  DATA_SOURCE=dynamodb  (AWS Lambda)       DynamoDB tables `connections` and `timetable`
"""
import csv
import json
import os
import sqlite3
from decimal import Decimal
from pathlib import Path

SOURCE = os.environ.get("DATA_SOURCE", "csv").lower()
ROOT = Path(__file__).resolve().parents[2]
CSV_DIR = Path(os.environ.get("DATA_DIR", ROOT / "datasets" / "processed"))
SAMPLE_DIR = ROOT / "datasets" / "sample"
CONNECTIONS_TABLE = os.environ.get("CONNECTIONS_TABLE", "connections")
TIMETABLE_TABLE = os.environ.get("TIMETABLE_TABLE", "timetable")

INT_FIELDS = {
    "fogDays", "fogFailed", "clearDays", "clearFailed", "allDays", "allFailed",
    "typicalDelayB", "medianMarginMin", "runs",
    "arrDelayFogMed", "arrDelayClearMed", "arrDelayAllMed", "arrDelayFogP80", "arrDelayClearP80",
    "depDelayFogMed", "depDelayClearMed", "depDelayAllMed",
}

_cache = {}


def _clean(row):
    """Strings/Decimals from CSV or DynamoDB -> ints, None for blanks."""
    out = {}
    for k, v in row.items():
        if isinstance(v, Decimal):
            v = int(v) if v == v.to_integral_value() else float(v)
        if isinstance(v, str):
            v = v.strip()
            if v == "":
                v = None
        if k in INT_FIELDS and v is not None:
            try:
                v = int(float(v))
            except (TypeError, ValueError):
                v = None
        out[k] = v
    return out


def _csv_dir():
    if (CSV_DIR / "connections.csv").exists() and (CSV_DIR / "timetable.csv").exists():
        return CSV_DIR
    return SAMPLE_DIR


def _db():
    """Return read-only SQLite connection to network.db (local processed/ or bundled inside Lambda)."""
    candidates = []
    if SOURCE != "dynamodb":
        candidates.append(_csv_dir() / "network.db")
    candidates.append(Path(__file__).resolve().parent / "network.db")
    db_path = next((p for p in candidates if p.exists()), None)
    if not db_path:
        return None
    if "db" not in _cache:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
        con.row_factory = sqlite3.Row
        _cache["db"] = con
    return _cache["db"]


def _load_csv(name):
    key = ("csv", name)
    if key not in _cache:
        path = _csv_dir() / f"{name}.csv"
        with open(path, newline="", encoding="utf-8") as f:
            rows = [_clean(r) for r in csv.DictReader(f)]
        _cache[key] = {r["pk"]: r for r in rows}
    return _cache[key]


def _table(name):
    import boto3

    key = ("ddb", name)
    if key not in _cache:
        _cache[key] = boto3.resource("dynamodb").Table(name)
    return _cache[key]


def _scan(name):
    key = ("scan", name)
    if key not in _cache:
        table = _table(name)
        items, kwargs = [], {}
        while True:
            page = table.scan(**kwargs)
            items += page.get("Items", [])
            if "LastEvaluatedKey" not in page:
                break
            kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]
        _cache[key] = {i["pk"]: _clean(i) for i in items}
    return _cache[key]


def _get(table_name, csv_name, pk):
    if SOURCE == "dynamodb":
        item = _table(table_name).get_item(Key={"pk": pk}).get("Item")
        return _clean(item) if item else None
    return _load_csv(csv_name).get(pk)


def source_name():
    if SOURCE == "dynamodb":
        return "dynamodb"
    return "sample" if _csv_dir() == SAMPLE_DIR else "processed"


def get_connection(station, train_a, train_b):
    return _get(CONNECTIONS_TABLE, "connections", f"{station}#{train_a}#{train_b}")


def get_train(station, train):
    return _get(TIMETABLE_TABLE, "timetable", f"{station}#{train}")


def all_connections():
    rows = _scan(CONNECTIONS_TABLE) if SOURCE == "dynamodb" else _load_csv("connections")
    return list(rows.values())


def all_trains():
    rows = _scan(TIMETABLE_TABLE) if SOURCE == "dynamodb" else _load_csv("timetable")
    return list(rows.values())


def get_train_meta(train):
    con = _db()
    if con:
        r = con.execute("SELECT train, name, category, tier, med_arr_delay, mean_arr_delay, stop_count FROM trains WHERE train = ?", (str(train),)).fetchone()
        if r:
            return dict(r)
    for t in all_trains():
        if t.get("train") == str(train):
            return {"train": str(train), "name": t.get("name") or "", "category": "EXPRESS", "tier": "EXPRESS", "med_arr_delay": t.get("arrDelayAllMed") or 0, "mean_arr_delay": t.get("arrDelayAllMed") or 0}
    return {"train": str(train), "name": "", "category": "OTHER", "tier": "OTHER", "med_arr_delay": 0, "mean_arr_delay": 0}


def all_routes():
    """Return {train: [ordered stops]} from route_stops.csv when network.db is absent (tests/sample)."""
    all_key = ("routes_all",)
    if all_key not in _cache:
        path = _csv_dir() / "route_stops.csv"
        if not path.exists():
            local = Path(__file__).resolve().parent / "route_stops.csv"
            if local.exists():
                path = local
        by_train = {}
        if path.exists():
            with open(path, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    t = (r.get("train") or "").strip()
                    if not t:
                        continue
                    for nf in ("seq", "obsRuns"):
                        r[nf] = int(float(r[nf])) if r.get(nf) not in (None, "") else None
                    for ff in ("lat", "lon", "haltMin", "segKm", "schedRunMin", "medRunMin", "p20FastRunMin", "p80SlowRunMin"):
                        r[ff] = float(r[ff]) if r.get(ff) not in (None, "") else None
                    by_train.setdefault(t, []).append(r)
            for stops in by_train.values():
                stops.sort(key=lambda x: x["seq"] or 0)
        _cache[all_key] = by_train
    return _cache[all_key]


def get_route(train):
    """Ordered stops for `train` from network.db (11k trains) or route_stops.csv."""
    key = ("route", str(train))
    if key in _cache:
        return _cache[key]
    con = _db()
    if con:
        rows = con.execute(
            "SELECT s.seq, s.station, COALESCE(st.name, s.station) AS name, s.lat, s.lon, "
            "s.sched_arr AS schedArr, s.sched_dep AS schedDep, s.halt_min AS haltMin, "
            "s.to_station, s.seg_km AS segKm, s.sched_run_min AS schedRunMin "
            "FROM stops s LEFT JOIN stations st ON s.station = st.station_code "
            "WHERE s.train = ? ORDER BY s.seq",
            (str(train),),
        ).fetchall()
        res = [dict(r) for r in rows]
        _cache[key] = res
        return res
    res = all_routes().get(str(train), [])
    _cache[key] = res
    return res


def get_segment_prior(train, from_st, to_st):
    con = _db()
    if con:
        r = con.execute(
            "SELECT COALESCE(mean_delta, med_delta) AS d FROM train_seg_priors WHERE train = ? AND from_station = ? AND to_station = ?",
            (str(train), from_st, to_st),
        ).fetchone()
        if r:
            return float(r["d"])
        r2 = con.execute(
            "SELECT COALESCE(mean_delta, med_delta) AS d FROM seg_priors WHERE from_station = ? AND to_station = ?",
            (from_st, to_st),
        ).fetchone()
        if r2:
            return float(r2["d"])
    return None


def list_stations(query="", limit=150):
    con = _db()
    if con:
        q = (query or "").strip().upper()
        if q:
            like = f"%{q}%"
            rows = con.execute(
                "SELECT station_code AS station, name, train_count AS trainCount FROM stations "
                "WHERE station_code LIKE ? OR UPPER(name) LIKE ? "
                "ORDER BY CASE WHEN station_code = ? THEN 0 WHEN station_code LIKE ? THEN 1 ELSE 2 END, train_count DESC LIMIT ?",
                (like, like, q, f"{q}%", limit),
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT station_code AS station, name, train_count AS trainCount FROM stations "
                "ORDER BY train_count DESC, station_code LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
    counts, names = {}, {}
    for stops in all_routes().values():
        for s in stops:
            code = s.get("station")
            if not code:
                continue
            counts[code] = counts.get(code, 0) + 1
            if code not in names and s.get("name"):
                names[code] = s["name"]
    out = [{"station": code, "name": names.get(code, code), "trainCount": n} for code, n in counts.items()]
    out.sort(key=lambda x: (-x["trainCount"], x["station"]))
    return out[:limit]


def find_direct_trains(src, dst):
    """Return list of (train, i_src_seq, i_dst_seq) passing src before dst."""
    con = _db()
    if con:
        rows = con.execute(
            "SELECT a.train FROM stops a JOIN stops b ON a.train = b.train AND a.seq < b.seq "
            "WHERE a.station = ? AND b.station = ? ORDER BY a.sched_dep",
            (src, dst),
        ).fetchall()
        return [r["train"] for r in rows]
    out = []
    for train, stops in all_routes().items():
        codes = [s["station"] for s in stops]
        if src in codes and dst in codes and codes.index(src) < codes.index(dst):
            out.append(train)
    return out


def find_trains_from_to_hubs(src, dst):
    """Return (legs_from_src, legs_to_dst) via SQL or fallback for fast pan-India 1-hop interchange search."""
    con = _db()
    if con:
        from_rows = con.execute(
            "SELECT a.train, a.seq AS src_seq, a.sched_dep AS src_dep, "
            "h.station AS hub, h.seq AS hub_seq, h.sched_arr AS hub_arr, h.sched_dep AS hub_dep "
            "FROM stops a JOIN stops h ON a.train = h.train AND a.seq < h.seq "
            "WHERE a.station = ?",
            (src,),
        ).fetchall()
        to_rows = con.execute(
            "SELECT b.train, h.station AS hub, h.seq AS hub_seq, h.sched_dep AS hub_dep, "
            "b.seq AS dst_seq, b.sched_arr AS dst_arr "
            "FROM stops b JOIN stops h ON b.train = h.train AND h.seq < b.seq "
            "WHERE b.station = ?",
            (dst,),
        ).fetchall()
        return [dict(r) for r in from_rows], [dict(r) for r in to_rows]
    # Fallback using all_routes() (sample/tests)
    from_rows, to_rows = [], []
    for train, stops in all_routes().items():
        codes = [s["station"] for s in stops]
        if src in codes:
            i_s = codes.index(src)
            for j in range(i_s + 1, len(stops)):
                from_rows.append({
                    "train": train, "src_seq": stops[i_s]["seq"], "src_dep": stops[i_s].get("schedDep") or stops[i_s].get("schedArr"),
                    "hub": stops[j]["station"], "hub_seq": stops[j]["seq"],
                    "hub_arr": stops[j].get("schedArr") or stops[j].get("schedDep"),
                    "hub_dep": stops[j].get("schedDep") or stops[j].get("schedArr"),
                })
        if dst in codes:
            i_d = codes.index(dst)
            for j in range(0, i_d):
                to_rows.append({
                    "train": train, "hub": stops[j]["station"], "hub_seq": stops[j]["seq"],
                    "hub_dep": stops[j].get("schedDep") or stops[j].get("schedArr"),
                    "dst_seq": stops[i_d]["seq"], "dst_arr": stops[i_d].get("schedArr") or stops[i_d].get("schedDep"),
                })
    return from_rows, to_rows


def find_trains_serving_pair(hub, dst):
    """Return trains going from `hub` to `dst` with their scheduled departure at `hub` and arrival at `dst`."""
    con = _db()
    if con:
        rows = con.execute(
            "SELECT h.train, h.sched_dep AS hub_dep, h.sched_arr AS hub_arr, b.sched_arr AS dst_arr, b.sched_dep AS dst_dep "
            "FROM stops h JOIN stops b ON h.train = b.train AND h.seq < b.seq "
            "WHERE h.station = ? AND b.station = ?",
            (hub, dst),
        ).fetchall()
        return [dict(r) for r in rows]
    out = []
    for train, stops in all_routes().items():
        codes = [s["station"] for s in stops]
        if hub in codes and dst in codes and codes.index(hub) < codes.index(dst):
            ih, idst = codes.index(hub), codes.index(dst)
            out.append({
                "train": train,
                "hub_dep": stops[ih].get("schedDep") or stops[ih].get("schedArr"),
                "hub_arr": stops[ih].get("schedArr") or stops[ih].get("schedDep"),
                "dst_arr": stops[idst].get("schedArr") or stops[idst].get("schedDep"),
                "dst_dep": stops[idst].get("schedDep") or stops[idst].get("schedArr"),
            })
    return out


def get_route_model():
    """Load calibrated pure-Python route delay/recovery model if built."""
    key = ("route_model",)
    if key not in _cache:
        path = _csv_dir() / "route_model.json"
        if not path.exists():
            local = Path(__file__).resolve().parent / "route_model.json"
            if local.exists():
                path = local
        _cache[key] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return _cache[key]


def get_model_metrics():
    """Return combined evaluation metrics from route rollout and v1 stacked ensemble."""
    key = ("model_metrics",)
    if key in _cache:
        return _cache[key]
    here = Path(__file__).resolve().parent
    eval_paths = [ROOT / "code" / "ml" / "evaluation" / "eval_report.json", here / "eval_report.json"]
    ens_csv_paths = [ROOT / "trained_models" / "wintershield_fog_delay_v1" / "evaluation" / "model_comparison_metrics.csv", here / "model_comparison_metrics.csv"]
    ens_meta_paths = [ROOT / "trained_models" / "wintershield_fog_delay_v1" / "models" / "ensemble_meta.json", here / "ensemble_meta.json"]

    rollout = next((json.loads(p.read_text(encoding="utf-8")) for p in eval_paths if p.exists()), None)
    ensemble_meta = next((json.loads(p.read_text(encoding="utf-8")) for p in ens_meta_paths if p.exists()), None)
    ensemble_rows = []
    csv_p = next((p for p in ens_csv_paths if p.exists()), None)
    if csv_p:
        with open(csv_p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                ensemble_rows.append({
                    k: (float(v) if k != "model" and v not in (None, "") else v)
                    for k, v in r.items()
                })
    out = {"routeRollout": rollout, "stackedEnsemble": ensemble_rows, "ensembleMeta": ensemble_meta}
    _cache[key] = out
    return out
