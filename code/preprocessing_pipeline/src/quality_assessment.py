"""Stage 8a: Separate station-record quality & complete-journey reconstruction quality assessment."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict

from .utils import (
    RunPaths,
    atomic_copy_query_to_csv,
    atomic_copy_query_to_parquet,
    get_duckdb_connection,
)

logger = logging.getLogger("railway_prep.quality")


def run_quality_assessment(cfg: Dict[str, Any], paths: RunPaths) -> Dict[str, Any]:
    """Evaluate station-record quality and complete-journey reconstruction quality separately.

    Policy:
      - NEVER discard an entire journey simply because one station has missing values.
      - Exclude a journey ONLY if it has < min_journey_stations (default 2) OR 0 valid station_codes
        OR 0 usable timestamps (scheduled or actual).
      - Produces reports/journey_quality_report.csv and working/stage8_journey_decisions.parquet.
    """
    t0 = time.time()
    deduped_pq = paths.working_dir / "stage7_deduped.parquet"
    matches_pq = paths.working_dir / "stage5_external_matches.parquet"
    ext_rec_csv = paths.reports_dir / "external_recovery_report.csv"
    int_rec_csv = paths.reports_dir / "reconstructed_values.csv"

    vcfg = cfg.get("validation", {})
    min_stops = int(vcfg.get("min_journey_stations", 2))
    excl_single = bool(vcfg.get("exclude_single_station_journeys", True))
    excl_zero_ts = bool(vcfg.get("exclude_zero_timestamp_journeys", True))

    con = get_duckdb_connection(cfg, paths.working_dir)
    con.execute(f"CREATE VIEW t AS SELECT * FROM read_parquet('{deduped_pq.as_posix()}')")
    con.execute(f"CREATE VIEW pm AS SELECT * FROM read_parquet('{matches_pq.as_posix()}')")

    # Track which journeys had internal or external recoveries
    con.execute("CREATE TEMP TABLE rec_j (train_number VARCHAR, start_date DATE, has_int INT, has_ext INT)")
    con.execute(
        f"""
        INSERT INTO rec_j
        SELECT train_number, CAST(start_date AS DATE), 1, 0
        FROM read_csv_auto('{int_rec_csv.as_posix()}', header=true, all_varchar=true)
        GROUP BY 1,2
        """
    )
    con.execute(
        f"""
        INSERT INTO rec_j
        SELECT train_number, CAST(start_date AS DATE), 0, 1
        FROM read_csv_auto('{ext_rec_csv.as_posix()}', header=true, all_varchar=true)
        GROUP BY 1,2
        """
    )

    decisions_pq = paths.working_dir / "stage8_journey_decisions.parquet"
    n_journeys = atomic_copy_query_to_parquet(
        con,
        f"""
        WITH row_eval AS (
            SELECT
                CAST(train_number AS VARCHAR) AS train_number,
                start_date,
                seq,
                TRIM(CAST(station_code AS VARCHAR)) AS st_code,
                min(seq) OVER (PARTITION BY train_number, start_date) AS min_seq,
                max(seq) OVER (PARTITION BY train_number, start_date) AS max_seq,
                scheduled_arrival,
                scheduled_departure,
                actual_arrival,
                actual_departure
            FROM t
        ),
        row_class AS (
            SELECT
                *,
                (st_code IS NOT NULL AND st_code <> '') AS has_station_id,
                (scheduled_arrival IS NOT NULL OR scheduled_departure IS NOT NULL
                 OR actual_arrival IS NOT NULL OR actual_departure IS NOT NULL) AS has_any_ts,
                CASE
                    WHEN st_code IS NULL OR st_code = '' THEN false
                    WHEN seq = min_seq THEN (scheduled_departure IS NOT NULL AND actual_departure IS NOT NULL)
                    WHEN seq = max_seq THEN (scheduled_arrival IS NOT NULL AND actual_arrival IS NOT NULL)
                    ELSE (scheduled_arrival IS NOT NULL AND scheduled_departure IS NOT NULL AND actual_arrival IS NOT NULL)
                END AS is_complete_station_record
            FROM row_eval
        ),
        j_agg AS (
            SELECT
                train_number,
                start_date,
                count(*) AS total_available_station_records,
                sum(is_complete_station_record::INT) AS complete_station_records,
                sum((NOT is_complete_station_record AND has_station_id AND has_any_ts)::INT) AS partially_incomplete_records,
                sum((NOT has_station_id)::INT) AS unresolved_station_information,
                sum(has_any_ts::INT) AS rows_with_timestamps,
                min(seq) AS min_seq,
                max(seq) AS max_seq,
                (count(*) = (max(seq) - min(seq) + 1)) AS contiguous_sequence,
                string_agg(st_code, '>' ORDER BY seq) AS obs_route_sig
            FROM row_class
            GROUP BY train_number, start_date
        ),
        rec_agg AS (
            SELECT train_number, start_date, max(has_int) AS has_int, max(has_ext) AS has_ext
            FROM rec_j
            GROUP BY 1,2
        )
        SELECT
            j.train_number,
            j.start_date,
            j.total_available_station_records,
            j.complete_station_records,
            j.partially_incomplete_records,
            j.unresolved_station_information,
            j.contiguous_sequence,
            COALESCE(pm.match_classification, 'UNRESOLVED_MATCH') AS external_match_status,
            CASE
                WHEN COALESCE(r.has_int, 0) = 1 AND COALESCE(r.has_ext, 0) = 1 THEN 'INTERNAL_AND_EXTERNAL_RECOVERED'
                WHEN COALESCE(r.has_int, 0) = 1 THEN 'INTERNAL_RECOVERED'
                WHEN COALESCE(r.has_ext, 0) = 1 THEN 'EXTERNAL_RECOVERED'
                ELSE 'NO_RECOVERY_NEEDED_OR_APPLIED'
            END AS recovery_status,
            CASE
                WHEN j.complete_station_records = j.total_available_station_records THEN 'ALL_STATIONS_COMPLETE'
                WHEN j.complete_station_records > 0 OR j.partially_incomplete_records > 0 THEN 'MIXED_STATION_QUALITY'
                ELSE 'POOR_STATION_QUALITY'
            END AS station_record_quality,
            CASE
                WHEN j.total_available_station_records < {min_stops} THEN 'INSUFFICIENT_STATIONS'
                WHEN j.rows_with_timestamps = 0 THEN 'NO_TIMESTAMPS'
                WHEN j.contiguous_sequence AND j.complete_station_records = j.total_available_station_records
                     AND j.unresolved_station_information = 0 THEN 'COMPLETE_GPS_RECONSTRUCTION_READY'
                WHEN j.contiguous_sequence AND j.unresolved_station_information = 0 THEN 'CONTIGUOUS_PARTIAL_TIMESTAMPS'
                ELSE 'PARTIAL_ROUTE_GAPS_PRESERVED'
            END AS complete_journey_reconstruction_quality,
            CASE
                WHEN {str(excl_single).lower()} AND j.total_available_station_records < {min_stops} THEN 'EXCLUDE'
                WHEN {str(excl_zero_ts).lower()} AND j.rows_with_timestamps = 0 THEN 'EXCLUDE'
                WHEN j.unresolved_station_information = j.total_available_station_records THEN 'EXCLUDE'
                ELSE 'RETAIN'
            END AS retention_decision,
            CASE
                WHEN {str(excl_single).lower()} AND j.total_available_station_records < {min_stops}
                    THEN 'Fewer than {min_stops} station records (cannot form a railway segment)'
                WHEN {str(excl_zero_ts).lower()} AND j.rows_with_timestamps = 0
                    THEN 'Zero valid scheduled or actual timestamps across entire journey'
                WHEN j.unresolved_station_information = j.total_available_station_records
                    THEN 'Zero identifiable station codes across entire journey'
                ELSE ''
            END AS exclusion_reason
        FROM j_agg j
        LEFT JOIN rec_agg r ON j.train_number = r.train_number AND j.start_date = r.start_date
        LEFT JOIN pm ON j.train_number = pm.train_number AND j.obs_route_sig = pm.obs_route_sig
        ORDER BY j.train_number, j.start_date
        """,
        decisions_pq,
        compression=cfg["runtime"]["parquet_compression"],
        row_group_size=cfg["runtime"]["parquet_row_group_size"],
    )

    quality_csv = paths.reports_dir / "journey_quality_report.csv"
    atomic_copy_query_to_csv(
        con,
        f"""
        SELECT
            train_number,
            start_date,
            total_available_station_records,
            complete_station_records,
            partially_incomplete_records,
            unresolved_station_information,
            recovery_status,
            station_record_quality,
            complete_journey_reconstruction_quality,
            retention_decision,
            exclusion_reason
        FROM read_parquet('{decisions_pq.as_posix()}')
        ORDER BY train_number, start_date
        """,
        quality_csv,
    )

    retained, excluded, gps_ready, contiguous = con.execute(
        f"""
        SELECT
            sum((retention_decision = 'RETAIN')::INT),
            sum((retention_decision = 'EXCLUDE')::INT),
            sum((complete_journey_reconstruction_quality = 'COMPLETE_GPS_RECONSTRUCTION_READY')::INT),
            sum((contiguous_sequence)::INT)
        FROM read_parquet('{decisions_pq.as_posix()}')
        """
    ).fetchone()
    con.close()

    logger.info(
        "Quality assessment finished in %.2fs (journeys=%d, retained=%d, excluded=%d, gps_ready=%d)",
        time.time() - t0,
        n_journeys,
        retained or 0,
        excluded or 0,
        gps_ready or 0,
    )
    return {
        "total_journeys": n_journeys,
        "retained_journeys": int(retained or 0),
        "excluded_journeys": int(excluded or 0),
        "gps_ready_journeys": int(gps_ready or 0),
        "contiguous_sequence_journeys": int(contiguous or 0),
        "journey_quality_report_csv": str(quality_csv),
        "decisions_parquet": str(decisions_pq),
    }
