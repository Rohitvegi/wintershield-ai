"""Standalone validation script to verify final Parquet schema, integrity, and required outputs.

Usage (Windows PowerShell):
  python validate_pipeline.py --sample   # Validate sample_run outputs
  python validate_pipeline.py            # Validate full run outputs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

from src.utils import CheckpointManager, load_config, resolve_paths


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate preprocessing pipeline outputs.")
    ap.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "config.yaml",
    )
    ap.add_argument("--sample", action="store_true", help="Validate sample_run/ outputs.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = resolve_paths(cfg, is_sample=args.sample)
    expected_cols = cfg["dataset"]["expected_columns"]

    clean_pq = paths.final_output_dir / "cleaned_train_dataset.parquet"
    excl_pq = paths.final_output_dir / "excluded_train_journeys.parquet"

    required_files = [
        clean_pq,
        excl_pq,
        paths.reports_dir / "missing_value_report.csv",
        paths.reports_dir / "reconstructed_values.csv",
        paths.reports_dir / "external_recovery_report.csv",
        paths.reports_dir / "unresolved_records.csv",
        paths.reports_dir / "duplicate_records.csv",
        paths.reports_dir / "anomaly_records.csv",
        paths.reports_dir / "journey_quality_report.csv",
        paths.reports_dir / "execution_summary.txt",
        paths.logs_dir / "preprocessing.log",
        paths.reference_db_dir / "railway_reference.sqlite",
    ]

    failed = False
    print(f"=== Validating {'SAMPLE' if args.sample else 'FULL'} Outputs ===")
    for f in required_files:
        ok = f.exists()
        print(f"  [{'PASS' if ok else 'FAIL'}] Exists: {f}")
        if not ok:
            failed = True

    if clean_pq.exists():
        pf_parent = pq.ParquetFile(paths.parent_parquet)
        pf_clean = pq.ParquetFile(clean_pq)
        cols_match = list(pf_clean.schema_arrow.names) == expected_cols
        types_match = pf_clean.schema_arrow.equals(pf_parent.schema_arrow)
        print(f"  [{'PASS' if cols_match else 'FAIL'}] Exact 17 columns: {len(pf_clean.schema_arrow.names)} cols")
        print(f"  [{'PASS' if types_match else 'FAIL'}] Exact PyArrow schema match with parent Parquet")
        print(f"  [INFO] Cleaned rows: {pf_clean.metadata.num_rows:,}")
        if not (cols_match and types_match):
            failed = True

    ckpt = CheckpointManager(paths.checkpoints_dir)
    print("\n" + ckpt.summary_text())

    val_json = paths.reports_dir / "final_validation.json"
    if val_json.exists():
        v = json.loads(val_json.read_text(encoding="utf-8"))
        print(f"\nFinal validation JSON status: {v.get('status')}")
        if v.get("status") != "PASSED":
            failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
