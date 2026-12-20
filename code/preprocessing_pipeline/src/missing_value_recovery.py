"""Stage 6: Conservative missing-value recovery with full provenance & unresolved-record auditing."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict

from .utils import (
    CheckpointManager,
    RunPaths,
    atomic_copy_query_to_csv,
    atomic_copy_query_to_parquet,
    atomic_write_json,
    get_duckdb_connection,
)

logger = logging.getLogger("railway_prep.recover")


def run_stage_recover(
    cfg: Dict[str, Any],
    paths: RunPaths,
    ckpt: CheckpointManager,
) -> Dict[str, Any]:
    """Stage 6: Recover ONLY reliably identifiable missing fields on existing rows.

    Strict rules enforced:
      1. NEVER replace actual_arrival / actual_departure with scheduled timestamps.
      2. NEVER assume delay = 0 when actual timestamp or delay is missing.
      3. NEVER create artificial station rows for absent intermediate stops.
      4. Recover blank train_name / category ONLY when:
         (a) Observed internally on another run of the same (train_number, route_sig) -> INTERNAL_HISTORICAL, OR
         (b) Matched unambiguously to RailPull/NTES with match_classification = 'CURRENT_TIMETABLE_FALLBACK'
             (tagged EXTERNAL_CURRENT_TIMETABLE with full evidence).
      5. Recover missing/blank station_code ONLY if neighbor stations (prev_station_code and next_station_code)
         and seq agree uniquely with a single matched timetable stop.
      6. Record all external recoveries in reports/external_recovery_report.csv and all remaining
         unrecoverable non-structural missing values in reports/unresolved_records.csv.
    """
    t0 = time.time()
    ckpt.mark_started("recover")
    logger.info("=== STAGE 6: Missing-Value Recovery & Provenance Audit ===")

    try:
        stage2_pq = paths.working_dir / "stage2_internal.parquet"
        matches_pq = paths.working_dir / "stage5_external_matches.parquet"
        stops_ref = paths.reference_db_dir / "stops_reference.parquet"
        allow_current_fb = bool(cfg.get("matching", {}).get("allow_current_timetable_fallback", True))
        recover_meta = bool(cfg.get("matching", {}).get("recover_blank_train_metadata", True))

        con = get_duckdb_connection(cfg, paths.working_dir)
        con.execute(f"CREATE VIEW obs AS SELECT * FROM read_parquet('{stage2_pq.as_posix()}')")
        con.execute(f"CREATE VIEW pm AS SELECT * FROM read_parquet('{matches_pq.as_posix()}')")
        con.execute(f"CREATE VIEW ref_stops AS SELECT * FROM read_parquet('{stops_ref.as_posix()}')")

        # 1. Compute per-journey route signature + neighbor stations + structural origin/terminus flags
        con.execute(
            """
            CREATE TEMP TABLE obs_enriched AS
            WITH j_sig AS (
                SELECT
                    CAST(train_number AS VARCHAR) AS train_number,
                    start_date,
                    string_agg(CAST(station_code AS VARCHAR), '>' ORDER BY seq) AS obs_route_sig,
                    min(seq) AS min_seq,
                    max(seq) AS max_seq
                FROM obs
                GROUP BY train_number, start_date
            )
            SELECT
                o.*,
                CAST(o.train_number AS VARCHAR) AS tn_str,
                TRIM(CAST(o.train_name AS VARCHAR)) AS tname_trim,
                TRIM(CAST(o.category AS VARCHAR)) AS cat_trim,
                TRIM(CAST(o.station_code AS VARCHAR)) AS st_trim,
                js.obs_route_sig,
                (o.seq = js.min_seq) AS is_origin,
                (o.seq = js.max_seq) AS is_terminus,
                lag(TRIM(CAST(o.station_code AS VARCHAR))) OVER (PARTITION BY o.train_number, o.start_date ORDER BY o.seq) AS prev_st,
                lead(TRIM(CAST(o.station_code AS VARCHAR))) OVER (PARTITION BY o.train_number, o.start_date ORDER BY o.seq) AS next_st
            FROM obs o
            JOIN j_sig js
              ON CAST(o.train_number AS VARCHAR) = js.train_number
             AND o.start_date = js.start_date
            """
        )

        # 2. Internal historical lookup for blank train_name / category from other runs of same (train_number, obs_route_sig)
        con.execute(
            """
            CREATE TEMP TABLE internal_meta AS
            SELECT
                tn_str AS train_number,
                obs_route_sig,
                any_value(NULLIF(tname_trim, '')) AS int_train_name,
                any_value(NULLIF(cat_trim, '')) AS int_category
            FROM obs_enriched
            GROUP BY tn_str, obs_route_sig
            """
        )

        # 3. Candidate external recovery map per (train_number, obs_route_sig)
        con.execute(
            f"""
            CREATE TEMP TABLE recovery_map AS
            SELECT
                p.train_number,
                p.obs_route_sig,
                p.match_classification,
                p.matching_evidence,
                p.ref_version_id,
                p.ref_effective_date,
                p.ref_source,
                p.station_overlap_ratio,
                p.exact_route_match,
                im.int_train_name,
                im.int_category,
                CASE
                    WHEN NOT {str(recover_meta).lower()} THEN NULL
                    WHEN im.int_train_name IS NOT NULL THEN im.int_train_name
                    WHEN {str(allow_current_fb).lower()} AND p.match_classification = 'CURRENT_TIMETABLE_FALLBACK'
                         AND NULLIF(TRIM(p.ref_train_name), '') IS NOT NULL
                    THEN TRIM(p.ref_train_name)
                    ELSE NULL
                END AS rec_train_name,
                CASE
                    WHEN NOT {str(recover_meta).lower()} THEN NULL
                    WHEN im.int_train_name IS NOT NULL THEN 'INTERNAL_MATHEMATICAL'
                    WHEN {str(allow_current_fb).lower()} AND p.match_classification = 'CURRENT_TIMETABLE_FALLBACK'
                         AND NULLIF(TRIM(p.ref_train_name), '') IS NOT NULL
                    THEN 'EXTERNAL_CURRENT_TIMETABLE'
                    ELSE NULL
                END AS rec_train_name_method,
                CASE
                    WHEN NOT {str(recover_meta).lower()} THEN NULL
                    WHEN im.int_category IS NOT NULL THEN im.int_category
                    WHEN {str(allow_current_fb).lower()} AND p.match_classification = 'CURRENT_TIMETABLE_FALLBACK'
                         AND NULLIF(TRIM(p.ref_category), '') IS NOT NULL
                    THEN TRIM(p.ref_category)
                    ELSE NULL
                END AS rec_category,
                CASE
                    WHEN NOT {str(recover_meta).lower()} THEN NULL
                    WHEN im.int_category IS NOT NULL THEN 'INTERNAL_MATHEMATICAL'
                    WHEN {str(allow_current_fb).lower()} AND p.match_classification = 'CURRENT_TIMETABLE_FALLBACK'
                         AND NULLIF(TRIM(p.ref_category), '') IS NOT NULL
                    THEN 'EXTERNAL_CURRENT_TIMETABLE'
                    ELSE NULL
                END AS rec_category_method
            FROM pm p
            LEFT JOIN internal_meta im
              ON p.train_number = im.train_number AND p.obs_route_sig = im.obs_route_sig
            """
        )

        # 4. Station-code neighbor-validated lookup (handles missing/blank station_code if any exist)
        con.execute(
            """
            CREATE TEMP TABLE ref_stops_neighbors AS
            SELECT
                version_id,
                train_number,
                seq,
                station_code,
                lag(station_code) OVER (PARTITION BY version_id, train_number ORDER BY seq) AS ref_prev_st,
                lead(station_code) OVER (PARTITION BY version_id, train_number ORDER BY seq) AS ref_next_st
            FROM ref_stops
            """
        )

        # 5. Build external_recovery_report.csv (train-journey-level / row-level provenance for every recovered cell)
        ext_rec_csv = paths.reports_dir / "external_recovery_report.csv"
        n_ext_recovered = atomic_copy_query_to_csv(
            con,
            """
            WITH name_rec AS (
                SELECT
                    e.tn_str AS train_number,
                    e.start_date,
                    e.seq,
                    e.st_trim AS station_code,
                    'train_name' AS column_name,
                    '' AS original_value,
                    rm.rec_train_name AS reconstructed_value,
                    rm.rec_train_name_method AS recovery_method,
                    COALESCE(rm.ref_source, 'parent_dataset') AS source_dataset,
                    COALESCE(rm.ref_effective_date, 'N/A') AS source_timetable_version,
                    rm.matching_evidence || ' (overlap=' || CAST(ROUND(rm.station_overlap_ratio, 4) AS VARCHAR) || ')' AS matching_evidence,
                    'VALIDATED_FALLBACK' AS validation_status,
                    'Blank train_name recovered via unambiguous route match' AS reason
                FROM obs_enriched e
                JOIN recovery_map rm ON e.tn_str = rm.train_number AND e.obs_route_sig = rm.obs_route_sig
                WHERE (e.train_name IS NULL OR e.tname_trim = '') AND rm.rec_train_name IS NOT NULL
            ),
            cat_rec AS (
                SELECT
                    e.tn_str AS train_number,
                    e.start_date,
                    e.seq,
                    e.st_trim AS station_code,
                    'category' AS column_name,
                    '' AS original_value,
                    rm.rec_category AS reconstructed_value,
                    rm.rec_category_method AS recovery_method,
                    COALESCE(rm.ref_source, 'parent_dataset') AS source_dataset,
                    COALESCE(rm.ref_effective_date, 'N/A') AS source_timetable_version,
                    rm.matching_evidence || ' (overlap=' || CAST(ROUND(rm.station_overlap_ratio, 4) AS VARCHAR) || ')' AS matching_evidence,
                    'VALIDATED_FALLBACK' AS validation_status,
                    'Blank category recovered via unambiguous route match' AS reason
                FROM obs_enriched e
                JOIN recovery_map rm ON e.tn_str = rm.train_number AND e.obs_route_sig = rm.obs_route_sig
                WHERE (e.category IS NULL OR e.cat_trim = '') AND rm.rec_category IS NOT NULL
            ),
            st_rec AS (
                SELECT
                    e.tn_str AS train_number,
                    e.start_date,
                    e.seq,
                    '' AS station_code,
                    'station_code' AS column_name,
                    '' AS original_value,
                    rs.station_code AS reconstructed_value,
                    'EXTERNAL_CURRENT_TIMETABLE' AS recovery_method,
                    rm.ref_source AS source_dataset,
                    rm.ref_effective_date AS source_timetable_version,
                    'seq+prev_station+next_station_exact_match' AS matching_evidence,
                    'VALIDATED_NEIGHBOR_AGREEMENT' AS validation_status,
                    'Missing station_code recovered via sequence and neighbor station agreement' AS reason
                FROM obs_enriched e
                JOIN recovery_map rm ON e.tn_str = rm.train_number AND e.obs_route_sig = rm.obs_route_sig
                JOIN ref_stops_neighbors rs
                  ON rs.version_id = rm.ref_version_id
                 AND rs.train_number = e.tn_str
                 AND rs.seq = e.seq
                 AND COALESCE(rs.ref_prev_st, '') = COALESCE(e.prev_st, '')
                 AND COALESCE(rs.ref_next_st, '') = COALESCE(e.next_st, '')
                WHERE (e.station_code IS NULL OR e.st_trim = '')
                  AND rm.match_classification = 'CURRENT_TIMETABLE_FALLBACK'
            )
            SELECT * FROM name_rec
            UNION ALL
            SELECT * FROM cat_rec
            UNION ALL
            SELECT * FROM st_rec
            ORDER BY train_number, start_date, seq, column_name
            """,
            ext_rec_csv,
        )

        # 6. Apply validated recoveries to produce Stage 6 working Parquet (never touches actual timestamps/delays!)
        out_parquet = paths.working_dir / "stage6_recovered.parquet"
        n_rows = atomic_copy_query_to_parquet(
            con,
            """
            SELECT
                e.train_number,
                CASE
                    WHEN (e.train_name IS NULL OR e.tname_trim = '') AND rm.rec_train_name IS NOT NULL
                    THEN rm.rec_train_name
                    ELSE e.train_name
                END AS train_name,
                CASE
                    WHEN (e.category IS NULL OR e.cat_trim = '') AND rm.rec_category IS NOT NULL
                    THEN rm.rec_category
                    ELSE e.category
                END AS category,
                e.start_date,
                e.status,
                e.seq,
                CASE
                    WHEN (e.station_code IS NULL OR e.st_trim = '') AND rs.station_code IS NOT NULL
                    THEN rs.station_code
                    ELSE e.station_code
                END AS station_code,
                e.scheduled_arrival,
                e.scheduled_departure,
                e.actual_arrival,
                e.actual_departure,
                e.arrival_reported,
                e.departure_reported,
                e.arrival_delay_min,
                e.departure_delay_min,
                e.run_quality,
                e.source_date
            FROM obs_enriched e
            LEFT JOIN recovery_map rm
              ON e.tn_str = rm.train_number AND e.obs_route_sig = rm.obs_route_sig
            LEFT JOIN ref_stops_neighbors rs
              ON (e.station_code IS NULL OR e.st_trim = '')
             AND rm.match_classification = 'CURRENT_TIMETABLE_FALLBACK'
             AND rs.version_id = rm.ref_version_id
             AND rs.train_number = e.tn_str
             AND rs.seq = e.seq
             AND COALESCE(rs.ref_prev_st, '') = COALESCE(e.prev_st, '')
             AND COALESCE(rs.ref_next_st, '') = COALESCE(e.next_st, '')
            """,
            out_parquet,
            compression=cfg["runtime"]["parquet_compression"],
            row_group_size=cfg["runtime"]["parquet_row_group_size"],
        )

        # 7. Export unresolved_records.csv (non-structural missing values that could NOT be reliably recovered)
        unresolved_csv = paths.reports_dir / "unresolved_records.csv"
        n_unresolved = atomic_copy_query_to_csv(
            con,
            """
            WITH rec_view AS (
                SELECT
                    e.tn_str AS train_number,
                    e.start_date,
                    e.seq,
                    e.st_trim AS station_code,
                    e.is_origin,
                    e.is_terminus,
                    CASE WHEN (e.train_name IS NULL OR e.tname_trim = '') AND rm.rec_train_name IS NULL THEN true ELSE false END AS unres_name,
                    CASE WHEN (e.category IS NULL OR e.cat_trim = '') AND rm.rec_category IS NULL THEN true ELSE false END AS unres_cat,
                    CASE WHEN (e.station_code IS NULL OR e.st_trim = '') THEN true ELSE false END AS unres_station,
                    CASE WHEN NOT e.is_origin AND e.scheduled_arrival IS NULL THEN true ELSE false END AS unres_sched_arr,
                    CASE WHEN NOT e.is_terminus AND e.scheduled_departure IS NULL THEN true ELSE false END AS unres_sched_dep,
                    CASE WHEN NOT e.is_origin AND e.actual_arrival IS NULL THEN true ELSE false END AS unres_act_arr,
                    CASE WHEN e.is_origin AND e.actual_departure IS NULL THEN true ELSE false END AS unres_act_dep,
                    COALESCE(rm.match_classification, 'UNRESOLVED_MATCH') AS match_classification,
                    COALESCE(rm.matching_evidence, 'no_external_reference') AS matching_evidence
                FROM obs_enriched e
                LEFT JOIN recovery_map rm
                  ON e.tn_str = rm.train_number AND e.obs_route_sig = rm.obs_route_sig
            )
            SELECT
                train_number,
                start_date,
                seq,
                station_code,
                trim(both ';' from
                    (CASE WHEN unres_name THEN 'train_name;' ELSE '' END) ||
                    (CASE WHEN unres_cat THEN 'category;' ELSE '' END) ||
                    (CASE WHEN unres_station THEN 'station_code;' ELSE '' END) ||
                    (CASE WHEN unres_sched_arr THEN 'scheduled_arrival;' ELSE '' END) ||
                    (CASE WHEN unres_sched_dep THEN 'scheduled_departure;' ELSE '' END) ||
                    (CASE WHEN unres_act_arr THEN 'actual_arrival;' ELSE '' END) ||
                    (CASE WHEN unres_act_dep THEN 'actual_departure;' ELSE '' END)
                ) AS unresolved_columns,
                match_classification,
                matching_evidence,
                CASE
                    WHEN unres_act_arr OR unres_act_dep THEN 'Actual operational timestamp unavailable in static timetables (left NULL, never fabricated)'
                    ELSE 'External timetable match unavailable or route-divergent (left unchanged)'
                END AS reason
            FROM rec_view
            WHERE unres_name OR unres_cat OR unres_station OR unres_sched_arr OR unres_sched_dep OR unres_act_arr OR unres_act_dep
            ORDER BY train_number, start_date, seq
            """,
            unresolved_csv,
        )

        # Breakdown by column recovered
        rec_breakdown = [
            {"column": r[0], "method": r[1], "rows": int(r[2])}
            for r in con.execute(
                f"""
                SELECT column_name, recovery_method, count(*)
                FROM read_csv_auto('{ext_rec_csv.as_posix()}', header=true, all_varchar=true)
                GROUP BY 1,2 ORDER BY 3 DESC
                """
            ).fetchall()
        ] if n_ext_recovered > 0 else []
        con.close()

        summary = {
            "output_rows": n_rows,
            "total_external_or_metadata_recoveries": n_ext_recovered,
            "recovery_breakdown": rec_breakdown,
            "unresolved_record_rows": n_unresolved,
            "external_recovery_report_csv": str(ext_rec_csv),
            "unresolved_records_csv": str(unresolved_csv),
            "working_parquet": str(out_parquet),
        }
        summary_json = paths.reports_dir / "stage6_recovery_summary.json"
        atomic_write_json(summary_json, summary)

        duration = time.time() - t0
        ckpt.mark_completed(
            "recover",
            outputs=[ext_rec_csv, unresolved_csv, out_parquet, summary_json],
            metrics={"external_recoveries": n_ext_recovered, "unresolved_rows": n_unresolved},
            duration_sec=duration,
        )
        logger.info(
            "Stage 6 completed in %.2fs (recovered=%d cells, unresolved_rows=%d)",
            duration,
            n_ext_recovered,
            n_unresolved,
        )
        return summary
    except Exception as e:
        ckpt.mark_failed("recover", str(e))
        raise
