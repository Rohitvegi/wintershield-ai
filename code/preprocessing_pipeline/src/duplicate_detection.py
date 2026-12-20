"""Stage 7a: Duplicate detection and conservative treatment (preserve conflicts, remove only exact duplicates)."""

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

logger = logging.getLogger("railway_prep.duplicates")


def run_duplicate_detection(cfg: Dict[str, Any], paths: RunPaths) -> Dict[str, Any]:
    """Identify exact duplicates, key duplicates, multi-source-date observations, and conflicting records.

    Treatment policy:
      - Exact 17-column duplicate rows -> deduplicate (keep 1 copy) and audit in duplicate_records.csv.
      - Same (train_number, start_date, seq, station_code) with differing values or differing source_date
        -> PRESERVED for investigation (NOT arbitrarily deleted), logged in duplicate_records.csv.
    """
    t0 = time.time()
    stage6_pq = paths.working_dir / "stage6_recovered.parquet"
    expected_cols = cfg["dataset"]["expected_columns"]
    all_cols_sql = ", ".join(expected_cols)

    con = get_duckdb_connection(cfg, paths.working_dir)
    con.execute(f"CREATE VIEW src AS SELECT * FROM read_parquet('{stage6_pq.as_posix()}')")

    # Classify duplicate rows
    dup_csv = paths.reports_dir / "duplicate_records.csv"
    n_dup_audit = atomic_copy_query_to_csv(
        con,
        f"""
        WITH ranked AS (
            SELECT
                *,
                count(*) OVER (PARTITION BY {all_cols_sql}) AS exact_cnt,
                row_number() OVER (PARTITION BY {all_cols_sql}) AS exact_rn,
                count(*) OVER (PARTITION BY train_number, start_date, seq, station_code) AS key_cnt,
                count(DISTINCT source_date) OVER (PARTITION BY train_number, start_date, seq, station_code) AS key_src_cnt
            FROM src
        )
        SELECT
            CAST(train_number AS VARCHAR) AS train_number,
            start_date,
            seq,
            CAST(station_code AS VARCHAR) AS station_code,
            source_date,
            exact_cnt,
            key_cnt,
            key_src_cnt,
            CASE
                WHEN exact_cnt > 1 AND exact_rn > 1 THEN 'EXACT_DUPLICATE'
                WHEN exact_cnt > 1 AND exact_rn = 1 THEN 'EXACT_DUPLICATE_RETAINED_CANONICAL'
                WHEN key_cnt > 1 AND key_src_cnt > 1 THEN 'MULTI_SOURCE_DATE_OBSERVATION'
                WHEN key_cnt > 1 THEN 'CONFLICTING_SAME_KEY_RECORD'
            END AS duplicate_type,
            CASE
                WHEN exact_cnt > 1 AND exact_rn > 1 THEN 'REMOVED_EXACT_DUPLICATE'
                WHEN exact_cnt > 1 AND exact_rn = 1 THEN 'RETAINED_CANONICAL_ROW'
                ELSE 'PRESERVED_FOR_INVESTIGATION'
            END AS treatment,
            CASE
                WHEN exact_cnt > 1 AND exact_rn > 1 THEN 'Identical across all 17 columns'
                WHEN exact_cnt > 1 AND exact_rn = 1 THEN 'Canonical copy of identical 17-column duplicate'
                WHEN key_cnt > 1 AND key_src_cnt > 1 THEN 'Different source_date snapshots preserved without arbitrary drop'
                ELSE 'Conflicting field values for same (train, date, seq, station) preserved for investigation'
            END AS reason
        FROM ranked
        WHERE exact_cnt > 1 OR key_cnt > 1
        ORDER BY train_number, start_date, seq, station_code, source_date
        """,
        dup_csv,
    )

    exact_removed = int(
        con.execute(
            f"""
            SELECT count(*) FROM (
                SELECT row_number() OVER (PARTITION BY {all_cols_sql}) AS rn
                FROM src
            ) WHERE rn > 1
            """
        ).fetchone()[0]
    )
    key_conflicts = int(
        con.execute(
            """
            SELECT count(*) FROM (
                SELECT train_number, start_date, seq, station_code
                FROM src GROUP BY 1,2,3,4 HAVING count(*) > 1
            )
            """
        ).fetchone()[0]
    )

    # Write deduplicated working Parquet (removes ONLY exact 17-column duplicate copies)
    out_pq = paths.working_dir / "stage7_deduped.parquet"
    n_out = atomic_copy_query_to_parquet(
        con,
        f"""
        SELECT {all_cols_sql}
        FROM (
            SELECT *, row_number() OVER (PARTITION BY {all_cols_sql}) AS _exact_rn
            FROM src
        )
        WHERE _exact_rn = 1
        """,
        out_pq,
        compression=cfg["runtime"]["parquet_compression"],
        row_group_size=cfg["runtime"]["parquet_row_group_size"],
    )
    con.close()

    logger.info(
        "Duplicate detection finished in %.2fs (audit_rows=%d, exact_removed=%d, key_dup_groups=%d, out_rows=%d)",
        time.time() - t0,
        n_dup_audit,
        exact_removed,
        key_conflicts,
        n_out,
    )
    return {
        "duplicate_audit_rows": n_dup_audit,
        "exact_duplicates_removed": exact_removed,
        "key_duplicate_groups": key_conflicts,
        "output_rows": n_out,
        "duplicate_records_csv": str(dup_csv),
        "deduped_parquet": str(out_pq),
    }
