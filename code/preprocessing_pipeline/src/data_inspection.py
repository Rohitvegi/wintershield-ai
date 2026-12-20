"""Stage 1: Comprehensive read-only inspection of the parent Parquet dataset + sample extractor."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List

import pyarrow.parquet as pq

from .utils import (
    CheckpointManager,
    RunPaths,
    atomic_copy_query_to_parquet,
    atomic_write_json,
    atomic_write_text,
    get_active_input_parquet,
    get_duckdb_connection,
    verify_parent_parquet,
    write_parquet_exact_schema,
)

logger = logging.getLogger("railway_prep.inspect")


def extract_representative_sample(
    cfg: Dict[str, Any],
    paths: RunPaths,
) -> Path:
    """Select 50-100 representative train journeys covering diverse edge cases from the parent Parquet.
    Does NOT modify the parent Parquet. Writes exact-17-column sample to working/sample_input.parquet.
    """
    expected_cols = cfg["dataset"]["expected_columns"]
    parent_schema = verify_parent_parquet(paths.parent_parquet, expected_cols)
    target_n = int(cfg.get("sample", {}).get("target_journeys", 80))
    selected_months = tuple(cfg["dataset"]["selected_months"])

    logger.info("Extracting representative sample (~%d journeys) from parent Parquet...", target_n)
    con = get_duckdb_connection(cfg, paths.working_dir)
    con.execute(f"CREATE VIEW src AS SELECT * FROM read_parquet('{paths.parent_parquet.as_posix()}')")
    con.execute(
        """
        CREATE TEMP VIEW jstats AS
        SELECT
            train_number,
            start_date,
            count(*) AS n_stops,
            min(seq) AS min_seq,
            max(seq) AS max_seq,
            max(seq) - min(seq) + 1 AS expected_span,
            sum((actual_arrival IS NULL AND seq > min_seq_w)::INT) AS missing_inter_arr,
            sum((actual_arrival IS NULL AND seq = max_seq_w)::INT) AS missing_term_arr,
            sum((actual_departure IS NULL AND seq = min_seq_w)::INT) AS missing_orig_dep,
            sum((train_name = '')::INT) AS blank_name_rows,
            sum((category = '')::INT) AS blank_cat_rows,
            max(arrival_delay_min) AS max_arr_del,
            min(arrival_delay_min) AS min_arr_del,
            count(DISTINCT source_date) AS n_source_dates,
            month(start_date) AS start_month
        FROM (
            SELECT *,
                   min(seq) OVER (PARTITION BY train_number, start_date) AS min_seq_w,
                   max(seq) OVER (PARTITION BY train_number, start_date) AS max_seq_w
            FROM src
        )
        GROUP BY train_number, start_date
        """
    )

    # Identify trains present in RailPull vs missing from RailPull
    crawled_trains = sorted(
        p.stem for p in paths.railpull_schedules_dir.glob("*.json")
    ) if paths.railpull_schedules_dir.exists() else []
    con.execute("CREATE TEMP TABLE crawled_t (tn VARCHAR)")
    if crawled_trains:
        con.executemany("INSERT INTO crawled_t VALUES (?)", [(t,) for t in crawled_trains])

    buckets = [
        (
            "complete_normal",
            15,
            """
            SELECT j.train_number, j.start_date FROM jstats j
            JOIN crawled_t c ON CAST(j.train_number AS VARCHAR) = c.tn
            WHERE j.n_stops >= 8 AND j.missing_inter_arr = 0 AND j.missing_orig_dep = 0
              AND j.blank_name_rows = 0 AND j.blank_cat_rows = 0 AND j.n_stops = j.expected_span
            ORDER BY hash(CAST(j.train_number AS VARCHAR) || '|' || CAST(j.start_date AS VARCHAR))
            LIMIT 15
            """,
        ),
        (
            "missing_intermediate_actual_arrival",
            15,
            """
            SELECT j.train_number, j.start_date FROM jstats j
            WHERE j.missing_inter_arr > 0 AND j.n_stops >= 5
            ORDER BY hash(CAST(j.train_number AS VARCHAR) || '|' || CAST(j.start_date AS VARCHAR))
            LIMIT 15
            """,
        ),
        (
            "missing_origin_actual_departure",
            10,
            """
            SELECT j.train_number, j.start_date FROM jstats j
            WHERE j.missing_orig_dep > 0
            ORDER BY hash(CAST(j.train_number AS VARCHAR) || '|' || CAST(j.start_date AS VARCHAR))
            LIMIT 10
            """,
        ),
        (
            "blank_name_with_railpull",
            12,
            """
            SELECT j.train_number, min(j.start_date) AS start_date FROM jstats j
            JOIN crawled_t c ON CAST(j.train_number AS VARCHAR) = c.tn
            WHERE j.blank_name_rows > 0
            GROUP BY j.train_number
            ORDER BY j.train_number
            LIMIT 12
            """,
        ),
        (
            "blank_name_without_railpull",
            8,
            """
            SELECT j.train_number, min(j.start_date) AS start_date FROM jstats j
            LEFT JOIN crawled_t c ON CAST(j.train_number AS VARCHAR) = c.tn
            WHERE j.blank_name_rows > 0 AND c.tn IS NULL
            GROUP BY j.train_number
            ORDER BY j.train_number
            LIMIT 8
            """,
        ),
        (
            "seq_gap_journeys",
            8,
            """
            SELECT j.train_number, j.start_date FROM jstats j
            WHERE j.n_stops < j.expected_span
            ORDER BY hash(CAST(j.train_number AS VARCHAR) || '|' || CAST(j.start_date AS VARCHAR))
            LIMIT 8
            """,
        ),
        (
            "extreme_or_negative_delay",
            8,
            """
            SELECT j.train_number, j.start_date FROM jstats j
            WHERE j.max_arr_del >= 600 OR j.min_arr_del <= -60
            ORDER BY hash(CAST(j.train_number AS VARCHAR) || '|' || CAST(j.start_date AS VARCHAR))
            LIMIT 8
            """,
        ),
        (
            "outside_selected_months",
            4,
            f"""
            SELECT j.train_number, j.start_date FROM jstats j
            WHERE j.start_month NOT IN {selected_months}
            ORDER BY hash(CAST(j.train_number AS VARCHAR) || '|' || CAST(j.start_date AS VARCHAR))
            LIMIT 4
            """,
        ),
    ]

    picked = {}
    bucket_counts = {}
    for bname, _lim, sql in buckets:
        rows = con.execute(sql).fetchall()
        added = 0
        for tn, sd in rows:
            key = (str(tn), sd)
            if key not in picked and len(picked) < target_n:
                picked[key] = bname
                added += 1
        bucket_counts[bname] = added

    con.execute("CREATE TEMP TABLE sample_keys (train_number VARCHAR, start_date DATE)")
    con.executemany(
        "INSERT INTO sample_keys VALUES (?, ?)",
        [(tn, sd) for tn, sd in picked.keys()],
    )

    tmp_sample = paths.working_dir / "sample_input_raw.parquet"
    final_sample = paths.working_dir / "sample_input.parquet"
    cols_sql = ", ".join(f"s.{c}" for c in expected_cols)
    atomic_copy_query_to_parquet(
        con,
        f"""
        SELECT {cols_sql}
        FROM src s
        JOIN sample_keys k
          ON CAST(s.train_number AS VARCHAR) = k.train_number
         AND s.start_date = k.start_date
        ORDER BY s.train_number, s.start_date, s.seq
        """,
        tmp_sample,
        compression=cfg["runtime"]["parquet_compression"],
        row_group_size=cfg["runtime"]["parquet_row_group_size"],
    )
    n_rows = write_parquet_exact_schema(
        tmp_sample,
        final_sample,
        parent_schema,
        compression=cfg["runtime"]["parquet_compression"],
        row_group_size=cfg["runtime"]["parquet_row_group_size"],
    )
    tmp_sample.unlink(missing_ok=True)
    con.close()

    meta = {
        "total_journeys": len(picked),
        "total_rows": n_rows,
        "bucket_counts": bucket_counts,
        "sample_parquet": str(final_sample),
    }
    atomic_write_json(paths.reports_dir / "sample_selection_summary.json", meta)
    logger.info(
        "Sample extracted: %d journeys, %d rows -> %s",
        len(picked),
        n_rows,
        final_sample,
    )
    return final_sample


def run_stage_inspect(
    cfg: Dict[str, Any],
    paths: RunPaths,
    ckpt: CheckpointManager,
) -> Dict[str, Any]:
    """Stage 1: Comprehensive baseline inspection of the input Parquet."""
    t0 = time.time()
    ckpt.mark_started("inspect")
    logger.info("=== STAGE 1: Data Inspection ===")

    try:
        expected_cols = cfg["dataset"]["expected_columns"]
        input_parquet = get_active_input_parquet(paths)
        schema = verify_parent_parquet(input_parquet, expected_cols)
        pf = pq.ParquetFile(input_parquet)

        con = get_duckdb_connection(cfg, paths.working_dir)
        con.execute(f"CREATE VIEW t AS SELECT * FROM read_parquet('{input_parquet.as_posix()}')")

        total_rows, unique_trains, unique_journeys, min_sd, max_sd, min_src, max_src = con.execute(
            """
            SELECT count(*),
                   count(DISTINCT train_number),
                   count(DISTINCT (train_number, start_date)),
                   min(start_date), max(start_date),
                   min(source_date), max(source_date)
            FROM t
            """
        ).fetchone()

        # Missing counts (NULL + empty-string for string/dictionary columns)
        str_cols = {"train_number", "train_name", "category", "status", "station_code"}
        missing_table = []
        for col in expected_cols:
            n_null = int(con.execute(f"SELECT count(*) - count({col}) FROM t").fetchone()[0])
            n_blank = (
                int(con.execute(f"SELECT sum((TRIM(CAST({col} AS VARCHAR)) = '')::INT) FROM t").fetchone()[0] or 0)
                if col in str_cols
                else 0
            )
            missing_table.append(
                {
                    "column": col,
                    "arrow_type": str(schema.field(col).type),
                    "null_count": n_null,
                    "null_pct": round(n_null / max(1, total_rows) * 100.0, 4),
                    "blank_string_count": n_blank,
                    "blank_pct": round(n_blank / max(1, total_rows) * 100.0, 4),
                    "effective_missing_count": n_null + n_blank,
                    "effective_missing_pct": round((n_null + n_blank) / max(1, total_rows) * 100.0, 4),
                }
            )

        # Duplicate checks
        dup_exact = int(
            con.execute(
                "SELECT count(*) - (SELECT count(*) FROM (SELECT DISTINCT * FROM t)) FROM t"
            ).fetchone()[0]
        )
        dup_key_groups = int(
            con.execute(
                """
                SELECT count(*) FROM (
                    SELECT train_number, start_date, seq, station_code
                    FROM t GROUP BY 1,2,3,4 HAVING count(*) > 1
                )
                """
            ).fetchone()[0]
        )
        dup_seq_groups = int(
            con.execute(
                """
                SELECT count(*) FROM (
                    SELECT train_number, start_date, seq
                    FROM t GROUP BY 1,2,3 HAVING count(*) > 1
                )
                """
            ).fetchone()[0]
        )
        multi_source_journeys = int(
            con.execute(
                """
                SELECT count(*) FROM (
                    SELECT train_number, start_date
                    FROM t GROUP BY 1,2 HAVING count(DISTINCT source_date) > 1
                )
                """
            ).fetchone()[0]
        )

        # Timestamp inconsistencies & delay checks
        ts_checks = con.execute(
            """
            SELECT
                sum((scheduled_arrival IS NOT NULL AND scheduled_departure IS NOT NULL
                     AND scheduled_departure < scheduled_arrival)::INT) AS sched_dep_before_arr,
                sum((actual_arrival IS NOT NULL AND actual_departure IS NOT NULL
                     AND actual_departure < actual_arrival)::INT) AS act_dep_before_arr,
                sum((arrival_delay_min < 0)::INT) AS neg_arr_delay,
                sum((departure_delay_min < 0)::INT) AS neg_dep_delay,
                min(arrival_delay_min) AS min_arr_delay,
                max(arrival_delay_min) AS max_arr_delay,
                min(departure_delay_min) AS min_dep_delay,
                max(departure_delay_min) AS max_dep_delay
            FROM t
            """
        ).fetchone()

        # Journey-level completeness
        j_comp = con.execute(
            """
            WITH w AS (
                SELECT train_number, start_date, seq,
                       min(seq) OVER (PARTITION BY train_number, start_date) AS min_seq,
                       max(seq) OVER (PARTITION BY train_number, start_date) AS max_seq,
                       scheduled_arrival, scheduled_departure, actual_arrival, actual_departure
                FROM t
            ),
            g AS (
                SELECT train_number, start_date,
                       count(*) AS n_stops,
                       max(seq) - min(seq) + 1 AS seq_span,
                       sum((actual_arrival IS NULL AND seq > min_seq)::INT) AS miss_act_arr,
                       sum((actual_departure IS NULL AND seq = min_seq)::INT) AS miss_orig_dep
                FROM w GROUP BY 1,2
            )
            SELECT
                count(*) AS total_journeys,
                sum((n_stops = seq_span)::INT) AS contiguous_seq_journeys,
                sum((n_stops < seq_span)::INT) AS seq_gap_journeys,
                sum((miss_act_arr = 0 AND miss_orig_dep = 0)::INT) AS fully_reported_journeys,
                sum((miss_act_arr > 0 OR miss_orig_dep > 0)::INT) AS partially_incomplete_journeys,
                sum((n_stops < 2)::INT) AS single_station_journeys
            FROM g
            """
        ).fetchone()

        # Month distribution & source_date distribution
        month_dist = [
            {"year_month": r[0], "rows": int(r[1]), "journeys": int(r[2])}
            for r in con.execute(
                """
                SELECT strftime(start_date, '%Y-%m') AS ym,
                       count(*) AS rows,
                       count(DISTINCT (train_number, start_date)) AS journeys
                FROM t GROUP BY 1 ORDER BY 1
                """
            ).fetchall()
        ]
        source_date_count = int(con.execute("SELECT count(DISTINCT source_date) FROM t").fetchone()[0])

        selected_months = set(cfg["dataset"]["selected_months"])
        in_selected_rows = sum(
            m["rows"] for m in month_dist if int(m["year_month"].split("-")[1]) in selected_months
        )

        con.close()

        report = {
            "input_file": str(input_parquet),
            "file_size_bytes": input_parquet.stat().st_size,
            "num_row_groups": pf.metadata.num_row_groups,
            "total_rows": int(total_rows),
            "num_columns": len(expected_cols),
            "columns": expected_cols,
            "unique_train_numbers": int(unique_trains),
            "unique_journeys": int(unique_journeys),
            "start_date_range": [str(min_sd), str(max_sd)],
            "source_date_range": [str(min_src), str(max_src)],
            "unique_source_dates": source_date_count,
            "multi_source_date_journeys": multi_source_journeys,
            "journey_identity_note": (
                "(train_number, start_date) uniquely identifies journeys with seq ordering; "
                f"{multi_source_journeys} journeys span multiple source_date snapshots (normal for multi-day trains)."
            ),
            "duplicates": {
                "exact_duplicate_rows": dup_exact,
                "duplicate_train_date_seq_station_groups": dup_key_groups,
                "duplicate_train_date_seq_groups": dup_seq_groups,
            },
            "timestamp_and_delay_checks": {
                "scheduled_departure_before_arrival": int(ts_checks[0] or 0),
                "actual_departure_before_arrival": int(ts_checks[1] or 0),
                "negative_arrival_delays": int(ts_checks[2] or 0),
                "negative_departure_delays": int(ts_checks[3] or 0),
                "min_arrival_delay_min": ts_checks[4],
                "max_arrival_delay_min": ts_checks[5],
                "min_departure_delay_min": ts_checks[6],
                "max_departure_delay_min": ts_checks[7],
            },
            "journey_completeness": {
                "total_journeys": int(j_comp[0]),
                "contiguous_seq_journeys": int(j_comp[1] or 0),
                "seq_gap_journeys": int(j_comp[2] or 0),
                "fully_reported_journeys": int(j_comp[3] or 0),
                "partially_incomplete_journeys": int(j_comp[4] or 0),
                "single_station_journeys": int(j_comp[5] or 0),
            },
            "selected_months": sorted(selected_months),
            "rows_in_selected_months": in_selected_rows,
            "rows_outside_selected_months": int(total_rows) - in_selected_rows,
            "month_distribution": month_dist,
            "missing_values": missing_table,
        }

        json_path = paths.reports_dir / "initial_inspection_report.json"
        txt_path = paths.reports_dir / "initial_inspection_report.txt"
        atomic_write_json(json_path, report)

        lines = [
            "=== INITIAL DATASET INSPECTION REPORT (STAGE 1) ===",
            f"Input file       : {input_parquet}",
            f"File size        : {report['file_size_bytes']:,} bytes ({pf.metadata.num_row_groups} row groups)",
            f"Total rows       : {total_rows:,}",
            f"Columns          : {len(expected_cols)}",
            f"Unique trains    : {unique_trains:,}",
            f"Unique journeys  : {unique_journeys:,}  [key: (train_number, start_date)]",
            f"Start date range : {min_sd} -> {max_sd}",
            f"Source date range: {min_src} -> {max_src} ({source_date_count} unique dates)",
            f"Exact duplicates : {dup_exact:,} | Key dups: {dup_key_groups:,} | Seq dups: {dup_seq_groups:,}",
            "",
            "--- Column Schema & Missing Values (NULL + Blank Strings) ---",
            f"{'Column':22s} {'Arrow Type':44s} {'Nulls':>10s} {'Blanks':>10s} {'Eff.Miss%':>10s}",
        ]
        for row in missing_table:
            lines.append(
                f"{row['column']:22s} {row['arrow_type']:44s} "
                f"{row['null_count']:10,d} {row['blank_string_count']:10,d} "
                f"{row['effective_missing_pct']:9.3f}%"
            )
        lines += [
            "",
            "--- Journey Completeness ---",
            f"Contiguous seq journeys      : {report['journey_completeness']['contiguous_seq_journeys']:,}",
            f"Sequence-gap journeys        : {report['journey_completeness']['seq_gap_journeys']:,}",
            f"Fully reported journeys      : {report['journey_completeness']['fully_reported_journeys']:,}",
            f"Partially incomplete journeys: {report['journey_completeness']['partially_incomplete_journeys']:,}",
            f"Single-station journeys      : {report['journey_completeness']['single_station_journeys']:,}",
            "",
            "--- Start-Date Month Distribution ---",
        ]
        for m in month_dist:
            lines.append(f"  {m['year_month']}: {m['rows']:10,d} rows | {m['journeys']:8,d} journeys")

        atomic_write_text(txt_path, "\n".join(lines) + "\n")

        duration = time.time() - t0
        ckpt.mark_completed(
            "inspect",
            outputs=[json_path, txt_path],
            metrics={"total_rows": int(total_rows), "unique_journeys": int(unique_journeys)},
            duration_sec=duration,
        )
        logger.info("Stage 1 completed in %.2fs -> %s", duration, txt_path)
        return report
    except Exception as e:
        ckpt.mark_failed("inspect", str(e))
        raise
