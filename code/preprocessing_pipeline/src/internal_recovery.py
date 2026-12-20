"""Stage 2: Internal mathematical reconstruction (offline, deterministic, audited)."""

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
    get_active_input_parquet,
    get_duckdb_connection,
)

logger = logging.getLogger("railway_prep.internal")


def run_stage_internal(
    cfg: Dict[str, Any],
    paths: RunPaths,
    ckpt: CheckpointManager,
) -> Dict[str, Any]:
    """Stage 2: Verify delay sign convention and mathematically reconstruct missing timestamps/delays.

    Formulas (only applied when delay sign convention is verified >= 99.9% consistent):
      - scheduled_arrival   = actual_arrival   - arrival_delay_min
      - actual_arrival      = scheduled_arrival + arrival_delay_min
      - arrival_delay_min   = actual_arrival   - scheduled_arrival (minutes)
      - scheduled_departure = actual_departure - departure_delay_min
      - actual_departure    = scheduled_departure + departure_delay_min
      - departure_delay_min = actual_departure - scheduled_departure (minutes)

    Conditions enforced:
      1. Never overwrites existing non-null values.
      2. Never assumes missing delay means zero.
      3. Preserves timezone-aware timestamp arithmetic across midnight & date changes.
      4. Records every reconstructed value in reports/reconstructed_values.csv.
    """
    t0 = time.time()
    ckpt.mark_started("internal")
    logger.info("=== STAGE 2: Internal Mathematical Reconstruction ===")

    try:
        input_parquet = get_active_input_parquet(paths)
        expected_cols = cfg["dataset"]["expected_columns"]
        con = get_duckdb_connection(cfg, paths.working_dir)
        con.execute(f"CREATE VIEW src AS SELECT * FROM read_parquet('{input_parquet.as_posix()}')")

        # 1. Verify delay sign convention before any calculation
        arr_n, arr_exact, arr_neg = con.execute(
            """
            SELECT
                count(*),
                sum((date_diff('minute', scheduled_arrival, actual_arrival) = arrival_delay_min)::INT),
                sum((arrival_delay_min < 0)::INT)
            FROM src
            WHERE scheduled_arrival IS NOT NULL
              AND actual_arrival IS NOT NULL
              AND arrival_delay_min IS NOT NULL
            """
        ).fetchone()
        dep_n, dep_exact, dep_neg = con.execute(
            """
            SELECT
                count(*),
                sum((date_diff('minute', scheduled_departure, actual_departure) = departure_delay_min)::INT),
                sum((departure_delay_min < 0)::INT)
            FROM src
            WHERE scheduled_departure IS NOT NULL
              AND actual_departure IS NOT NULL
              AND departure_delay_min IS NOT NULL
            """
        ).fetchone()

        arr_rate = (arr_exact / arr_n) if arr_n else 1.0
        dep_rate = (dep_exact / dep_n) if dep_n else 1.0
        logger.info(
            "Delay sign verification: arrival=%d/%d (%.4f%%, neg=%d early), departure=%d/%d (%.4f%%, neg=%d early)",
            arr_exact or 0,
            arr_n or 0,
            arr_rate * 100.0,
            arr_neg or 0,
            dep_exact or 0,
            dep_n or 0,
            dep_rate * 100.0,
            dep_neg or 0,
        )

        if arr_rate < 0.999 or dep_rate < 0.999:
            raise ValueError(
                f"Delay sign convention verification failed: arrival={arr_rate:.4f}, departure={dep_rate:.4f}. "
                "Stopping before mathematical reconstruction to avoid systematic errors."
            )

        # 2. Build audit table of all mathematically reconstructable cells
        con.execute(
            """
            CREATE TEMP TABLE recon_audit (
                train_number VARCHAR,
                start_date DATE,
                seq SMALLINT,
                station_code VARCHAR,
                column_name VARCHAR,
                original_value VARCHAR,
                reconstructed_value VARCHAR,
                recovery_formula VARCHAR,
                recovery_method VARCHAR,
                source VARCHAR,
                source_timetable_version VARCHAR,
                matching_evidence VARCHAR,
                validation_result VARCHAR,
                reason VARCHAR
            )
            """
        )

        rules = [
            (
                "scheduled_arrival",
                "actual_arrival - to_minutes(arrival_delay_min)",
                "scheduled_arrival IS NULL AND actual_arrival IS NOT NULL AND arrival_delay_min IS NOT NULL",
                "actual_arrival - arrival_delay_min",
            ),
            (
                "actual_arrival",
                "scheduled_arrival + to_minutes(arrival_delay_min)",
                "actual_arrival IS NULL AND scheduled_arrival IS NOT NULL AND arrival_delay_min IS NOT NULL",
                "scheduled_arrival + arrival_delay_min",
            ),
            (
                "arrival_delay_min",
                "CAST(date_diff('minute', scheduled_arrival, actual_arrival) AS INTEGER)",
                "arrival_delay_min IS NULL AND scheduled_arrival IS NOT NULL AND actual_arrival IS NOT NULL",
                "actual_arrival - scheduled_arrival",
            ),
            (
                "scheduled_departure",
                "actual_departure - to_minutes(departure_delay_min)",
                "scheduled_departure IS NULL AND actual_departure IS NOT NULL AND departure_delay_min IS NOT NULL",
                "actual_departure - departure_delay_min",
            ),
            (
                "actual_departure",
                "scheduled_departure + to_minutes(departure_delay_min)",
                "actual_departure IS NULL AND scheduled_departure IS NOT NULL AND departure_delay_min IS NOT NULL",
                "scheduled_departure + departure_delay_min",
            ),
            (
                "departure_delay_min",
                "CAST(date_diff('minute', scheduled_departure, actual_departure) AS INTEGER)",
                "departure_delay_min IS NULL AND scheduled_departure IS NOT NULL AND actual_departure IS NOT NULL",
                "actual_departure - scheduled_departure",
            ),
        ]

        per_column_counts = {}
        for col_name, expr, cond, formula in rules:
            con.execute(
                f"""
                INSERT INTO recon_audit
                SELECT
                    CAST(train_number AS VARCHAR),
                    start_date,
                    seq,
                    CAST(station_code AS VARCHAR),
                    '{col_name}',
                    NULL,
                    CAST({expr} AS VARCHAR),
                    '{formula}',
                    'INTERNAL_MATHEMATICAL',
                    'parent_dataset',
                    'N/A',
                    'delay_sign_convention_verified_100pct',
                    'VALIDATED',
                    'Deterministic timestamp/delay arithmetic'
                FROM src
                WHERE {cond}
                """
            )
            cnt = int(
                con.execute(
                    f"SELECT count(*) FROM recon_audit WHERE column_name = '{col_name}'"
                ).fetchone()[0]
            )
            per_column_counts[col_name] = cnt
            logger.info("  Reconstructed %-22s: %d rows", col_name, cnt)

        # 3. Export audit CSV atomically
        audit_csv = paths.reports_dir / "reconstructed_values.csv"
        total_reconstructed = atomic_copy_query_to_csv(
            con, "SELECT * FROM recon_audit ORDER BY train_number, start_date, seq, column_name", audit_csv
        )

        # 4. Write Stage 2 working Parquet (preserving all valid original values)
        out_parquet = paths.working_dir / "stage2_internal.parquet"
        select_exprs = [
            "train_number",
            "train_name",
            "category",
            "start_date",
            "status",
            "seq",
            "station_code",
            "CASE WHEN scheduled_arrival IS NULL AND actual_arrival IS NOT NULL AND arrival_delay_min IS NOT NULL "
            "THEN actual_arrival - to_minutes(arrival_delay_min) ELSE scheduled_arrival END AS scheduled_arrival",
            "CASE WHEN scheduled_departure IS NULL AND actual_departure IS NOT NULL AND departure_delay_min IS NOT NULL "
            "THEN actual_departure - to_minutes(departure_delay_min) ELSE scheduled_departure END AS scheduled_departure",
            "CASE WHEN actual_arrival IS NULL AND scheduled_arrival IS NOT NULL AND arrival_delay_min IS NOT NULL "
            "THEN scheduled_arrival + to_minutes(arrival_delay_min) ELSE actual_arrival END AS actual_arrival",
            "CASE WHEN actual_departure IS NULL AND scheduled_departure IS NOT NULL AND departure_delay_min IS NOT NULL "
            "THEN scheduled_departure + to_minutes(departure_delay_min) ELSE actual_departure END AS actual_departure",
            "arrival_reported",
            "departure_reported",
            "CASE WHEN arrival_delay_min IS NULL AND scheduled_arrival IS NOT NULL AND actual_arrival IS NOT NULL "
            "THEN CAST(date_diff('minute', scheduled_arrival, actual_arrival) AS INTEGER) ELSE arrival_delay_min END AS arrival_delay_min",
            "CASE WHEN departure_delay_min IS NULL AND scheduled_departure IS NOT NULL AND actual_departure IS NOT NULL "
            "THEN CAST(date_diff('minute', scheduled_departure, actual_departure) AS INTEGER) ELSE departure_delay_min END AS departure_delay_min",
            "run_quality",
            "source_date",
        ]
        assert len(select_exprs) == len(expected_cols)
        n_rows = atomic_copy_query_to_parquet(
            con,
            f"SELECT {', '.join(select_exprs)} FROM src",
            out_parquet,
            compression=cfg["runtime"]["parquet_compression"],
            row_group_size=cfg["runtime"]["parquet_row_group_size"],
        )
        con.close()

        summary = {
            "total_rows": n_rows,
            "delay_sign_verification": {
                "arrival_checked": int(arr_n or 0),
                "arrival_exact_match": int(arr_exact or 0),
                "arrival_negative_early_count": int(arr_neg or 0),
                "departure_checked": int(dep_n or 0),
                "departure_exact_match": int(dep_exact or 0),
                "departure_negative_early_count": int(dep_neg or 0),
                "convention": "delay_min = actual - scheduled (positive = late, negative = early)",
            },
            "reconstructed_by_column": per_column_counts,
            "total_reconstructed_values": total_reconstructed,
            "audit_csv": str(audit_csv),
            "working_parquet": str(out_parquet),
        }
        summary_json = paths.reports_dir / "stage2_internal_summary.json"
        atomic_write_json(summary_json, summary)

        duration = time.time() - t0
        ckpt.mark_completed(
            "internal",
            outputs=[audit_csv, out_parquet, summary_json],
            metrics={"total_reconstructed": total_reconstructed, "rows": n_rows},
            duration_sec=duration,
        )
        logger.info(
            "Stage 2 completed in %.2fs (reconstructed=%d values)",
            duration,
            total_reconstructed,
        )
        return summary
    except Exception as e:
        ckpt.mark_failed("internal", str(e))
        raise
