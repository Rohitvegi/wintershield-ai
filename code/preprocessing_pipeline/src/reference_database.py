"""Stage 4b: Build local SQLite + Parquet Railway Reference Database preserving distinct timetable versions."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

from .utils import (
    CheckpointManager,
    RunPaths,
    atomic_write_json,
    get_duckdb_connection,
)

logger = logging.getLogger("railway_prep.refdb")

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# Normalized category mapping matching parent dataset category codes (PAS, MEX, SUF, VNDB, RAJ, SHT, GBR)
NTES_TYPE_TO_CATEGORY = {
    "PAS": "PAS",
    "MEMU": "PAS",
    "DEMU": "PAS",
    "DMU": "PAS",
    "EMU": "PAS",
    "SUB": "PAS",
    "MMTS": "PAS",
    "TOY": "PAS",
    "MEX": "MEX",
    "EXP": "MEX",
    "SPL": "MEX",
    "TOD": "MEX",
    "TRST": "MEX",
    "ANT": "MEX",
    "HUM": "MEX",
    "SKR": "MEX",
    "AMTB": "MEX",
    "SUF": "SUF",
    "DRNT": "SUF",
    "TEJ": "SUF",
    "GT": "SUF",
    "SUV": "SUF",
    "YPR": "SUF",
    "VNDB": "VNDB",
    "VNDM": "VNDB",
    "VNDS": "VNDB",
    "RAJ": "RAJ",
    "SHT": "SHT",
    "JSH": "SHT",
    "GBR": "GBR",
}


def _extract_running_days(sched: Dict[str, Any]) -> str:
    dates = sched.get("vStartDateList") or []
    seen = set()
    for d in dates:
        try:
            seen.add(datetime.strptime(d, "%d-%b-%Y").weekday())
        except ValueError:
            continue
    if len(seen) >= 7:
        return "Daily"
    if seen:
        return ",".join(WEEKDAYS[i] for i in range(7) if i in seen)
    raw = (sched.get("DaysOfRun") or "").strip()
    return raw if raw else "Unknown"


def run_stage_refdb(
    cfg: Dict[str, Any],
    paths: RunPaths,
    ckpt: CheckpointManager,
) -> Dict[str, Any]:
    """Stage 4b: Create local SQLite & Parquet railway reference database.

    Stores separate timetable versions without merging conflicting versions:
      1. RailPull/NTES current schedules (is_historical=0, version_id='ntes_current:<ValidFrom>')
      2. Parent-dataset observed historical route variants (is_historical=1, version_id='parent_obs:<train>:<variant>')
      3. DataMeet + NTES station directory (station_code, station_name, zone, state)
    """
    t0 = time.time()
    ckpt.mark_started("refdb")
    logger.info("=== STAGE 4b: Local Railway Reference Database Creation ===")

    try:
        db_dir = paths.reference_db_dir
        db_dir.mkdir(parents=True, exist_ok=True)
        db_path = db_dir / "railway_reference.sqlite"
        tmp_db = db_dir / "railway_reference.sqlite.tmp"
        if tmp_db.exists():
            tmp_db.unlink()

        db = sqlite3.connect(tmp_db)
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.executescript(
            """
            CREATE TABLE timetable_versions (
                version_id TEXT PRIMARY KEY,
                source_name TEXT NOT NULL,
                is_historical INTEGER NOT NULL,
                timetable_effective_date TEXT,
                source_retrieval_date TEXT,
                validation_status TEXT,
                notes TEXT
            );

            CREATE TABLE trains (
                version_id TEXT NOT NULL,
                train_number TEXT NOT NULL,
                train_name TEXT,
                train_type_raw TEXT,
                category_norm TEXT,
                running_days TEXT,
                source_station TEXT,
                dest_station TEXT,
                num_stops INTEGER,
                route_signature TEXT,
                timetable_effective_date TEXT,
                source_name TEXT,
                source_retrieval_date TEXT,
                validation_status TEXT,
                PRIMARY KEY (version_id, train_number)
            );

            CREATE TABLE stops (
                version_id TEXT NOT NULL,
                train_number TEXT NOT NULL,
                seq INTEGER NOT NULL,
                station_code TEXT NOT NULL,
                station_name TEXT,
                day_offset INTEGER,
                scheduled_arrival TEXT,
                scheduled_departure TEXT,
                halt_min INTEGER,
                distance_km TEXT,
                PRIMARY KEY (version_id, train_number, seq)
            );

            CREATE TABLE stations (
                station_code TEXT PRIMARY KEY,
                station_name TEXT,
                zone TEXT,
                state TEXT,
                source_name TEXT
            );
            """
        )

        # 1. Load DataMeet stations directory
        station_rows: Dict[str, Tuple[str, str, str, str, str]] = {}
        if paths.datameet_stations_json.exists():
            try:
                dm = json.loads(paths.datameet_stations_json.read_text(encoding="utf-8"))
                for feat in dm.get("features") or []:
                    props = feat.get("properties") or {}
                    code = (props.get("code") or "").strip().upper()
                    if code:
                        station_rows[code] = (
                            code,
                            (props.get("name") or "").strip(),
                            (props.get("zone") or "").strip(),
                            (props.get("state") or "").strip(),
                            "datameet_stations",
                        )
                logger.info("Loaded %d stations from DataMeet", len(station_rows))
            except Exception as e:
                logger.warning("Could not parse DataMeet stations JSON: %s", e)

        # 2. Load RailPull/NTES current schedules (preserving ValidFrom version per schedule)
        ntes_trains = 0
        ntes_stops = 0
        seen_versions = set()
        train_batch: List[Tuple[Any, ...]] = []
        stop_batch: List[Tuple[Any, ...]] = []

        if paths.railpull_schedules_dir.exists():
            sched_files = sorted(paths.railpull_schedules_dir.glob("*.json"))
            for jf in sched_files:
                try:
                    data = json.loads(jf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                stops = data.get("stations") or []
                if len(stops) < 2:
                    continue

                train_no = str(data.get("TrainNumber") or jf.stem).strip()
                valid_from = str(data.get("ValidFrom") or "unknown").strip()
                retrieval_dt = datetime.fromtimestamp(jf.stat().st_mtime).strftime("%Y-%m-%d")
                version_id = f"ntes_current:{valid_from}"

                if version_id not in seen_versions:
                    seen_versions.add(version_id)
                    db.execute(
                        "INSERT OR IGNORE INTO timetable_versions VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            version_id,
                            "railpull_ntes",
                            0,
                            valid_from,
                            retrieval_dt,
                            "CURRENT_TIMETABLE_ONLY",
                            "NTES current timetable snapshot via RailPull; NOT historical 2025-2026 ground truth.",
                        ),
                    )

                ttype = (data.get("TrainType") or "").strip().upper()
                cat_norm = NTES_TYPE_TO_CATEGORY.get(ttype, "")
                tname = (data.get("TrainName") or "").strip()
                rdays = _extract_running_days(data)

                ordered_stops = sorted(stops, key=lambda x: int(x.get("Sr") or 0))
                codes = [(st.get("StationCode") or "").strip().upper() for st in ordered_stops]
                route_sig = ">".join(codes)

                train_batch.append(
                    (
                        version_id,
                        train_no,
                        tname,
                        ttype,
                        cat_norm,
                        rdays,
                        (data.get("Source") or (codes[0] if codes else "")).strip().upper(),
                        (data.get("Destination") or (codes[-1] if codes else "")).strip().upper(),
                        len(ordered_stops),
                        route_sig,
                        valid_from,
                        "railpull_ntes",
                        retrieval_dt,
                        "VALID_CURRENT_SNAPSHOT",
                    )
                )
                ntes_trains += 1

                for st in ordered_stops:
                    sc = (st.get("StationCode") or "").strip().upper()
                    sn = (st.get("StationName") or "").strip()
                    sr = int(st.get("Sr") or 0)
                    day_off = int(st.get("Day") or 1)
                    sta = (st.get("STA") or "").strip()
                    std = (st.get("STD") or "").strip()
                    halt = int(st.get("Halt") or 0) if str(st.get("Halt") or "").isdigit() else 0
                    dist = str(st.get("Distance") or "").strip()
                    stop_batch.append((version_id, train_no, sr, sc, sn, day_off, sta, std, halt, dist))
                    ntes_stops += 1
                    if sc and sc not in station_rows:
                        station_rows[sc] = (sc, sn, "", "", "railpull_ntes")

            db.executemany("INSERT OR REPLACE INTO trains VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", train_batch)
            db.executemany("INSERT OR REPLACE INTO stops VALUES (?,?,?,?,?,?,?,?,?,?)", stop_batch)
            logger.info("Indexed %d NTES trains and %d stops across %d ValidFrom versions", ntes_trains, ntes_stops, len(seen_versions))

        db.executemany("INSERT OR REPLACE INTO stations VALUES (?,?,?,?,?)", list(station_rows.values()))

        # 3. Index observed historical route variants from the parent dataset (read-only)
        con = get_duckdb_connection(cfg, paths.working_dir)
        con.execute(f"CREATE VIEW parent AS SELECT * FROM read_parquet('{paths.parent_parquet.as_posix()}')")
        obs_variants = con.execute(
            """
            WITH j_routes AS (
                SELECT
                    CAST(train_number AS VARCHAR) AS train_number,
                    start_date,
                    any_value(NULLIF(TRIM(CAST(train_name AS VARCHAR)), '')) AS train_name,
                    any_value(NULLIF(TRIM(CAST(category AS VARCHAR)), '')) AS category,
                    count(*) AS n_stops,
                    string_agg(CAST(station_code AS VARCHAR), '>' ORDER BY seq) AS route_sig
                FROM parent
                GROUP BY train_number, start_date
            ),
            v_agg AS (
                SELECT
                    train_number,
                    route_sig,
                    count(*) AS run_count,
                    min(start_date) AS eff_from,
                    max(start_date) AS eff_to,
                    any_value(train_name) AS train_name,
                    any_value(category) AS category,
                    max(n_stops) AS n_stops,
                    row_number() OVER (PARTITION BY train_number ORDER BY count(*) DESC, min(start_date)) AS v_idx
                FROM j_routes
                GROUP BY train_number, route_sig
            )
            SELECT train_number, v_idx, route_sig, run_count, eff_from, eff_to, train_name, category, n_stops
            FROM v_agg
            """
        ).fetchall()

        db.execute(
            "INSERT OR IGNORE INTO timetable_versions VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "parent_observed_2025_2026",
                "parent_dataset_observed",
                1,
                "2025-02-08..2026-02-07",
                datetime.now().strftime("%Y-%m-%d"),
                "HISTORICAL_OBSERVED",
                "Distinct historical route variants directly observed in parent dataset; separate variants preserved.",
            ),
        )
        obs_batch = []
        for tn, v_idx, rsig, runs, efrom, eto, tname, cat, nstops in obs_variants:
            codes = rsig.split(">") if rsig else []
            vid = f"parent_obs:v{v_idx}"
            obs_batch.append(
                (
                    vid,
                    tn,
                    tname or "",
                    "",
                    cat or "",
                    f"observed_{runs}_runs",
                    codes[0] if codes else "",
                    codes[-1] if codes else "",
                    int(nstops),
                    rsig,
                    f"{efrom}..{eto}",
                    "parent_dataset_observed",
                    datetime.now().strftime("%Y-%m-%d"),
                    "HISTORICAL_OBSERVED",
                )
            )
        db.executemany("INSERT OR REPLACE INTO trains VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", obs_batch)

        # Create indexes for fast lookup by train_number, seq, station_code
        db.executescript(
            """
            CREATE INDEX idx_trains_tn ON trains(train_number);
            CREATE INDEX idx_trains_source ON trains(source_name, train_number);
            CREATE INDEX idx_stops_tn_seq ON stops(train_number, seq);
            CREATE INDEX idx_stops_tn_station ON stops(train_number, station_code);
            CREATE INDEX idx_stations_code ON stations(station_code);
            """
        )
        db.commit()
        db.close()
        os.replace(tmp_db, db_path)

        # 4. Also export Parquet mirrors in reference_db_dir using pure PyArrow (offline, no DuckDB sqlite extension needed)
        trains_pq = db_dir / "trains_reference.parquet"
        stops_pq = db_dir / "stops_reference.parquet"
        stations_pq = db_dir / "stations_reference.parquet"

        def _sqlite_table_to_parquet(sqlite_path: Path, table: str, dest: Path) -> int:
            scon = sqlite3.connect(sqlite_path)
            cur = scon.execute(f"SELECT * FROM {table}")
            col_names = [d[0] for d in cur.description]
            rows = cur.fetchall()
            scon.close()
            cols_dict = {c: [r[i] for r in rows] for i, c in enumerate(col_names)}
            tbl = pa.table(cols_dict)
            tmp_p = dest.with_suffix(".parquet.tmp")
            pq.write_table(tbl, tmp_p, compression="zstd")
            os.replace(tmp_p, dest)
            return len(rows)

        n_tr_pq = _sqlite_table_to_parquet(db_path, "trains", trains_pq)
        n_st_pq = _sqlite_table_to_parquet(db_path, "stops", stops_pq)
        n_sta_pq = _sqlite_table_to_parquet(db_path, "stations", stations_pq)
        con.close()

        summary = {
            "sqlite_db": str(db_path),
            "trains_parquet": str(trains_pq),
            "stops_parquet": str(stops_pq),
            "stations_parquet": str(stations_pq),
            "ntes_trains_indexed": ntes_trains,
            "ntes_stops_indexed": ntes_stops,
            "ntes_distinct_valid_from_versions": len(seen_versions),
            "parent_observed_route_variants": len(obs_variants),
            "total_trains_rows": n_tr_pq,
            "total_stops_rows": n_st_pq,
            "total_stations_rows": n_sta_pq,
        }
        summary_json = paths.reports_dir / "reference_database_summary.json"
        atomic_write_json(summary_json, summary)

        duration = time.time() - t0
        ckpt.mark_completed(
            "refdb",
            outputs=[db_path, trains_pq, stops_pq, stations_pq, summary_json],
            metrics={"ntes_trains": ntes_trains, "stations": n_sta_pq},
            duration_sec=duration,
        )
        logger.info(
            "Stage 4b completed in %.2fs (NTES trains=%d, observed variants=%d, stations=%d)",
            duration,
            ntes_trains,
            len(obs_variants),
            n_sta_pq,
        )
        return summary
    except Exception as e:
        ckpt.mark_failed("refdb", str(e))
        raise
