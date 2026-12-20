"""Stage 7b: Journey validation & anomaly detection (flags suspicious records without silent deletion)."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict

from .duplicate_detection import run_duplicate_detection
from .utils import (
    CheckpointManager,
    RunPaths,
    atomic_copy_query_to_csv,
    atomic_write_json,
    get_duckdb_connection,
)

logger = logging.getLogger("railway_prep.validate")


def run_stage_validate(
    cfg: Dict[str, Any],
    paths: RunPaths,
    ckpt: CheckpointManager,
) -> Dict[str, Any]:
    """Stage 7: Execute duplicate detection followed by comprehensive journey & anomaly validation."""
    t0 = time.time()
    ckpt.mark_started("validate")
    logger.info("=== STAGE 7: Duplicate Detection & Journey Validation ===")

    try:
        dup_stats = run_duplicate_detection(cfg, paths)
        deduped_pq = paths.working_dir / "stage7_deduped.parquet"
        stations_ref = paths.reference_db_dir / "stations_reference.parquet"

        vcfg = cfg.get("validation", {})
        min_delay = int(vcfg.get("min_plausible_delay_min", -120))
        max_delay = int(vcfg.get("max_plausible_delay_min", 720))
        max_halt = int(vcfg.get("max_plausible_halt_min", 360))

        con = get_duckdb_connection(cfg, paths.working_dir)
        con.execute(f"CREATE VIEW t AS SELECT * FROM read_parquet('{deduped_pq.as_posix()}')")
        con.execute(f"CREATE VIEW ref_st AS SELECT DISTINCT station_code FROM read_parquet('{stations_ref.as_posix()}')")

        anomaly_csv = paths.reports_dir / "anomaly_records.csv"
        n_anomalies = atomic_copy_query_to_csv(
            con,
            f"""
            WITH w AS (
                SELECT
                    CAST(t.train_number AS VARCHAR) AS train_number,
                    t.start_date,
                    t.seq,
                    CAST(t.station_code AS VARCHAR) AS station_code,
                    t.scheduled_arrival,
                    t.scheduled_departure,
                    t.actual_arrival,
                    t.actual_departure,
                    t.arrival_delay_min,
                    t.departure_delay_min,
                    count(*) OVER (PARTITION BY t.train_number, t.start_date, t.seq) AS same_seq_cnt,
                    lag(t.seq) OVER (PARTITION BY t.train_number, t.start_date ORDER BY t.seq) AS prev_seq,
                    lag(t.scheduled_departure) OVER (PARTITION BY t.train_number, t.start_date ORDER BY t.seq) AS prev_sched_dep,
                    lag(t.actual_arrival) OVER (PARTITION BY t.train_number, t.start_date ORDER BY t.seq) AS prev_act_arr,
                    (rs.station_code IS NOT NULL) AS known_station_code
                FROM t
                LEFT JOIN ref_st rs ON UPPER(TRIM(CAST(t.station_code AS VARCHAR))) = rs.station_code
            ),
            flagged AS (
                SELECT
                    train_number,
                    start_date,
                    seq,
                    station_code,
                    (same_seq_cnt > 1) AS f_dup_seq,
                    (prev_seq IS NOT NULL AND seq > prev_seq + 1) AS f_seq_gap,
                    (scheduled_arrival IS NOT NULL AND scheduled_departure IS NOT NULL AND scheduled_departure < scheduled_arrival) AS f_sched_inversion,
                    (scheduled_arrival IS NOT NULL AND scheduled_departure IS NOT NULL AND date_diff('minute', scheduled_arrival, scheduled_departure) > {max_halt}) AS f_long_halt,
                    (actual_arrival IS NOT NULL AND actual_departure IS NOT NULL AND actual_departure < actual_arrival) AS f_act_inversion,
                    (prev_sched_dep IS NOT NULL AND scheduled_arrival IS NOT NULL AND scheduled_arrival < prev_sched_dep) AS f_inter_sched_inversion,
                    (prev_act_arr IS NOT NULL AND actual_arrival IS NOT NULL AND actual_arrival < prev_act_arr) AS f_inter_act_inversion,
                    (arrival_delay_min IS NOT NULL AND (arrival_delay_min < {min_delay} OR arrival_delay_min > {max_delay})) AS f_extreme_arr_delay,
                    (departure_delay_min IS NOT NULL AND (departure_delay_min < {min_delay} OR departure_delay_min > {max_delay})) AS f_extreme_dep_delay,
                    (arrival_delay_min IS NOT NULL AND arrival_delay_min < 0) AS f_early_arrival,
                    (NOT known_station_code) AS f_unknown_station,
                    arrival_delay_min,
                    departure_delay_min
                FROM w
            )
            SELECT
                train_number,
                start_date,
                seq,
                station_code,
                trim(both ';' from
                    (CASE WHEN f_dup_seq THEN 'DUPLICATE_SEQ;' ELSE '' END) ||
                    (CASE WHEN f_seq_gap THEN 'MISSING_INTERMEDIATE_SEQ;' ELSE '' END) ||
                    (CASE WHEN f_sched_inversion THEN 'SCHED_DEP_BEFORE_ARR;' ELSE '' END) ||
                    (CASE WHEN f_long_halt THEN 'UNUSUALLY_LONG_HALT;' ELSE '' END) ||
                    (CASE WHEN f_act_inversion THEN 'ACT_DEP_BEFORE_ARR;' ELSE '' END) ||
                    (CASE WHEN f_inter_sched_inversion THEN 'INTER_STATION_SCHED_BACKWARD;' ELSE '' END) ||
                    (CASE WHEN f_inter_act_inversion THEN 'INTER_STATION_ACTUAL_BACKWARD;' ELSE '' END) ||
                    (CASE WHEN f_extreme_arr_delay THEN 'EXTREME_ARRIVAL_DELAY;' ELSE '' END) ||
                    (CASE WHEN f_extreme_dep_delay THEN 'EXTREME_DEPARTURE_DELAY;' ELSE '' END) ||
                    (CASE WHEN f_unknown_station THEN 'STATION_NOT_IN_REF_DIR;' ELSE '' END)
                ) AS anomaly_flags,
                arrival_delay_min,
                departure_delay_min,
                'FLAGGED_NOT_DELETED' AS treatment
            FROM flagged
            WHERE f_dup_seq OR f_seq_gap OR f_sched_inversion OR f_long_halt
               OR f_act_inversion OR f_inter_sched_inversion OR f_inter_act_inversion
               OR f_extreme_arr_delay OR f_extreme_dep_delay OR f_unknown_station
            ORDER BY train_number, start_date, seq
            """,
            anomaly_csv,
        )

        # Breakdown by anomaly type
        flag_counts = {}
        if n_anomalies > 0:
            rows = con.execute(
                f"""
                SELECT flag, count(*) FROM (
                    SELECT unnest(string_split(anomaly_flags, ';')) AS flag
                    FROM read_csv_auto('{anomaly_csv.as_posix()}', header=true, all_varchar=true)
                )
                WHERE flag <> ''
                GROUP BY 1 ORDER BY 2 DESC
                """
            ).fetchall()
            flag_counts = {str(r[0]): int(r[1]) for r in rows}

        con.close()

        summary = {
            "duplicate_detection": dup_stats,
            "total_flagged_anomaly_rows": n_anomalies,
            "anomaly_flag_counts": flag_counts,
            "anomaly_records_csv": str(anomaly_csv),
        }
        summary_json = paths.reports_dir / "stage7_validation_summary.json"
        atomic_write_json(summary_json, summary)

        duration = time.time() - t0
        ckpt.mark_completed(
            "validate",
            outputs=[
                paths.reports_dir / "duplicate_records.csv",
                deduped_pq,
                anomaly_csv,
                summary_json,
            ],
            metrics={"anomalies": n_anomalies, "exact_dups_removed": dup_stats["exact_duplicates_removed"]},
            duration_sec=duration,
        )
        logger.info("Stage 7 completed in %.2fs (flagged_anomalies=%d)", duration, n_anomalies)
        return summary
    except Exception as e:
        ckpt.mark_failed("validate", str(e))
        raise
