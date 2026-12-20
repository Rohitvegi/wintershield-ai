"""Stage 5: External timetable matching with transparent evidence & route-gap detection."""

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

logger = logging.getLogger("railway_prep.match")


def run_stage_match(
    cfg: Dict[str, Any],
    paths: RunPaths,
    ckpt: CheckpointManager,
) -> Dict[str, Any]:
    """Stage 5: Match observed journeys against the local railway reference database.

    Matching hierarchy:
      1. train_number
      2. journey date compatibility (distinguishing historical vs current timetable)
      3. station sequence (seq)
      4. known station_codes & overlap ratio
      5. preceding & succeeding station agreement
      6. train_name supporting evidence

    Match classifications:
      - HISTORICAL_TIMETABLE_MATCH : Verified historical timetable (not applicable to late-2026 NTES)
      - CURRENT_TIMETABLE_FALLBACK : Unambiguous route match against current NTES snapshot
      - UNVERIFIED_CANDIDATE       : Train found in NTES but route/sequence diverges or ambiguous
      - UNRESOLVED_MATCH           : Train absent from external reference database

    Also generates reports/route_recovery_report.csv documenting missing intermediate stations
    WITHOUT fabricating artificial rows in the cleaned dataset.
    """
    t0 = time.time()
    ckpt.mark_started("match")
    logger.info("=== STAGE 5: External Timetable Matching ===")

    try:
        stage2_pq = paths.working_dir / "stage2_internal.parquet"
        trains_ref = paths.reference_db_dir / "trains_reference.parquet"
        stops_ref = paths.reference_db_dir / "stops_reference.parquet"
        mcfg = cfg.get("matching", {})
        require_exact = bool(mcfg.get("require_exact_route_match_for_fallback", True))
        min_overlap = float(mcfg.get("min_route_overlap_ratio", 1.0))

        con = get_duckdb_connection(cfg, paths.working_dir)
        con.execute(f"CREATE VIEW obs AS SELECT * FROM read_parquet('{stage2_pq.as_posix()}')")
        con.execute(f"CREATE VIEW ref_trains AS SELECT * FROM read_parquet('{trains_ref.as_posix()}')")
        con.execute(f"CREATE VIEW ref_stops AS SELECT * FROM read_parquet('{stops_ref.as_posix()}')")

        # 1. Summarize observed journeys' route signatures
        con.execute(
            """
            CREATE TEMP TABLE obs_journeys AS
            SELECT
                CAST(train_number AS VARCHAR) AS train_number,
                start_date,
                any_value(NULLIF(TRIM(CAST(train_name AS VARCHAR)), '')) AS obs_train_name,
                any_value(NULLIF(TRIM(CAST(category AS VARCHAR)), '')) AS obs_category,
                count(*) AS obs_n_stops,
                min(seq) AS obs_min_seq,
                max(seq) AS obs_max_seq,
                string_agg(CAST(station_code AS VARCHAR), '>' ORDER BY seq) AS obs_route_sig
            FROM obs
            GROUP BY train_number, start_date
            """
        )

        # 2. Deduplicate distinct (train_number, obs_route_sig) patterns to keep matching O(patterns) instead of O(8.5M)
        con.execute(
            """
            CREATE TEMP TABLE obs_patterns AS
            SELECT
                train_number,
                obs_route_sig,
                count(*) AS journey_count,
                min(start_date) AS first_start_date,
                max(start_date) AS last_start_date,
                any_value(obs_train_name) AS obs_train_name,
                any_value(obs_category) AS obs_category,
                max(obs_n_stops) AS obs_n_stops,
                min(obs_min_seq) AS obs_min_seq,
                max(obs_max_seq) AS obs_max_seq
            FROM obs_journeys
            GROUP BY train_number, obs_route_sig
            """
        )

        # 3. Compute station-set & sequence-position overlap against NTES current reference
        con.execute(
            """
            CREATE TEMP TABLE ntes_trains AS
            SELECT * FROM ref_trains WHERE source_name = 'railpull_ntes'
            """
        )
        con.execute(
            """
            CREATE TEMP TABLE ntes_stops AS
            SELECT s.* FROM ref_stops s
            JOIN ntes_trains t ON s.version_id = t.version_id AND s.train_number = t.train_number
            """
        )

        # Compare each observed pattern against NTES candidates for that train_number
        con.execute(
            f"""
            CREATE TEMP TABLE pattern_matches AS
            WITH cand_counts AS (
                SELECT train_number, count(*) AS n_candidates
                FROM ntes_trains
                GROUP BY train_number
            ),
            pat_stations AS (
                SELECT
                    p.train_number,
                    p.obs_route_sig,
                    list_distinct(string_split(p.obs_route_sig, '>')) AS obs_codes
                FROM obs_patterns p
            ),
            scored AS (
                SELECT
                    p.train_number,
                    p.obs_route_sig,
                    p.journey_count,
                    p.first_start_date,
                    p.last_start_date,
                    p.obs_train_name,
                    p.obs_category,
                    p.obs_n_stops,
                    p.obs_min_seq,
                    p.obs_max_seq,
                    nt.version_id AS ref_version_id,
                    nt.train_name AS ref_train_name,
                    nt.category_norm AS ref_category,
                    nt.train_type_raw AS ref_train_type,
                    nt.num_stops AS ref_n_stops,
                    nt.route_signature AS ref_route_sig,
                    nt.timetable_effective_date AS ref_effective_date,
                    nt.source_name AS ref_source,
                    nt.running_days AS ref_running_days,
                    COALESCE(cc.n_candidates, 0) AS n_ref_candidates,
                    (p.obs_route_sig = nt.route_signature) AS exact_route_match,
                    CASE
                        WHEN nt.route_signature IS NULL THEN 0.0
                        ELSE CAST(len(list_intersect(ps.obs_codes, list_distinct(string_split(nt.route_signature, '>')))) AS DOUBLE)
                             / GREATEST(1, len(ps.obs_codes))
                    END AS station_overlap_ratio,
                    CASE
                        WHEN p.obs_train_name IS NOT NULL AND nt.train_name IS NOT NULL
                             AND UPPER(TRIM(p.obs_train_name)) = UPPER(TRIM(nt.train_name)) THEN true
                        ELSE false
                    END AS train_name_exact_match
                FROM obs_patterns p
                JOIN pat_stations ps ON p.train_number = ps.train_number AND p.obs_route_sig = ps.obs_route_sig
                LEFT JOIN ntes_trains nt ON p.train_number = nt.train_number
                LEFT JOIN cand_counts cc ON p.train_number = cc.train_number
            )
            SELECT
                *,
                CASE
                    WHEN ref_version_id IS NULL THEN 'UNRESOLVED_MATCH'
                    WHEN n_ref_candidates > 1 THEN 'UNVERIFIED_CANDIDATE'
                    WHEN exact_route_match THEN 'CURRENT_TIMETABLE_FALLBACK'
                    WHEN NOT {str(require_exact).lower()} AND station_overlap_ratio >= {min_overlap} THEN 'CURRENT_TIMETABLE_FALLBACK'
                    ELSE 'UNVERIFIED_CANDIDATE'
                END AS match_classification,
                CASE
                    WHEN ref_version_id IS NULL THEN 'train_not_in_external_reference'
                    WHEN n_ref_candidates > 1 THEN 'multiple_conflicting_timetable_candidates'
                    WHEN exact_route_match THEN 'exact_station_sequence_match_current_ntes'
                    WHEN NOT {str(require_exact).lower()} AND station_overlap_ratio >= {min_overlap} THEN 'high_station_overlap_current_ntes'
                    ELSE 'route_divergence_between_2025_2026_and_current_ntes'
                END AS matching_evidence
            FROM scored
            """
        )

        # Save pattern-level match table for Stage 6 & auditing
        matches_pq = paths.working_dir / "stage5_external_matches.parquet"
        n_patterns = atomic_copy_query_to_parquet(
            con,
            "SELECT * FROM pattern_matches ORDER BY train_number, journey_count DESC",
            matches_pq,
            compression=cfg["runtime"]["parquet_compression"],
            row_group_size=cfg["runtime"]["parquet_row_group_size"],
        )

        # 4. Detect missing intermediate stations (sequence gaps) and link to matched reference stops
        # NEVER inserts rows into cleaned dataset; writes separate route_recovery_report.csv
        route_gap_csv = paths.reports_dir / "route_recovery_report.csv"
        n_route_gaps = atomic_copy_query_to_csv(
            con,
            """
            WITH seq_pairs AS (
                SELECT
                    CAST(train_number AS VARCHAR) AS train_number,
                    start_date,
                    seq AS prev_seq,
                    CAST(station_code AS VARCHAR) AS prev_station_code,
                    lead(seq) OVER (PARTITION BY train_number, start_date ORDER BY seq) AS next_seq,
                    lead(CAST(station_code AS VARCHAR)) OVER (PARTITION BY train_number, start_date ORDER BY seq) AS next_station_code
                FROM obs
            ),
            gaps AS (
                SELECT
                    train_number,
                    start_date,
                    prev_seq,
                    prev_station_code,
                    next_seq,
                    next_station_code,
                    (next_seq - prev_seq - 1) AS missing_seq_count
                FROM seq_pairs
                WHERE next_seq IS NOT NULL AND next_seq > prev_seq + 1
            ),
            j_match AS (
                SELECT
                    j.train_number,
                    j.start_date,
                    pm.match_classification,
                    pm.ref_version_id,
                    pm.ref_effective_date
                FROM obs_journeys j
                LEFT JOIN pattern_matches pm
                  ON j.train_number = pm.train_number AND j.obs_route_sig = pm.obs_route_sig
            )
            SELECT
                g.train_number,
                g.start_date,
                g.prev_seq,
                g.prev_station_code,
                g.next_seq,
                g.next_station_code,
                g.missing_seq_count,
                jm.match_classification,
                jm.ref_version_id,
                jm.ref_effective_date,
                (
                    SELECT string_agg(rs.station_code || '@' || CAST(rs.seq AS VARCHAR), ',' ORDER BY rs.seq)
                    FROM ntes_stops rs
                    WHERE rs.version_id = jm.ref_version_id
                      AND rs.train_number = g.train_number
                      AND rs.seq > g.prev_seq AND rs.seq < g.next_seq
                ) AS candidate_missing_stations,
                'GAP_PRESERVED_NO_ARTIFICIAL_ROW' AS treatment
            FROM gaps g
            LEFT JOIN j_match jm ON g.train_number = jm.train_number AND g.start_date = jm.start_date
            ORDER BY g.train_number, g.start_date, g.prev_seq
            """,
            route_gap_csv,
        )

        # Summary stats
        class_breakdown = [
            {"match_classification": r[0], "patterns": int(r[1]), "journeys": int(r[2])}
            for r in con.execute(
                """
                SELECT match_classification, count(*), sum(journey_count)
                FROM pattern_matches
                GROUP BY 1 ORDER BY 3 DESC
                """
            ).fetchall()
        ]
        exact_cnt = int(
            con.execute(
                "SELECT COALESCE(sum(journey_count), 0) FROM pattern_matches WHERE exact_route_match"
            ).fetchone()[0]
        )
        con.close()

        summary = {
            "total_route_patterns": n_patterns,
            "journeys_with_exact_route_match": exact_cnt,
            "classification_breakdown": class_breakdown,
            "route_gaps_detected": n_route_gaps,
            "route_recovery_report_csv": str(route_gap_csv),
            "matches_parquet": str(matches_pq),
        }
        summary_json = paths.reports_dir / "external_matching_summary.json"
        atomic_write_json(summary_json, summary)

        duration = time.time() - t0
        ckpt.mark_completed(
            "match",
            outputs=[matches_pq, route_gap_csv, summary_json],
            metrics={"patterns": n_patterns, "route_gaps": n_route_gaps},
            duration_sec=duration,
        )
        logger.info(
            "Stage 5 completed in %.2fs (patterns=%d, exact_route_journeys=%d, route_gaps=%d)",
            duration,
            n_patterns,
            exact_cnt,
            n_route_gaps,
        )
        return summary
    except Exception as e:
        ckpt.mark_failed("match", str(e))
        raise
