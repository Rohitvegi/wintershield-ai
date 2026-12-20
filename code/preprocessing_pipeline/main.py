"""Main CLI entrypoint for the Indian Railways Dataset Preprocessing & Missing-Information Recovery Pipeline.

Examples (Windows PowerShell):
  python main.py --sample --all              # Run complete pipeline on 50-100 representative journeys
  python main.py --stage inspect             # Run Stage 1 inspection on full parent dataset
  python main.py --stage ntes --resume-crawl # Politely resume missing NTES trains
  python main.py --all --resume              # Run full pipeline, skipping completed checkpoints
  python main.py --status                    # Show checkpoint status
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from src.data_inspection import extract_representative_sample, run_stage_inspect
from src.export_results import run_stage_export
from src.external_matching import run_stage_match
from src.internal_recovery import run_stage_internal
from src.journey_validation import run_stage_validate
from src.missing_value_recovery import run_stage_recover
from src.ntes_crawler import run_stage_ntes
from src.reference_database import run_stage_refdb
from src.timetable_research import run_stage_research
from src.utils import (
    PIPELINE_STAGES,
    CheckpointManager,
    load_config,
    resolve_paths,
    setup_logging,
    verify_parent_parquet,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Intelligent Indian Railways Dataset Preprocessing & Missing-Information Recovery Pipeline"
    )
    ap.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "config.yaml",
        help="Path to config.yaml",
    )
    ap.add_argument(
        "--stage",
        choices=PIPELINE_STAGES,
        action="append",
        help="Run one or more specific stages (can be repeated).",
    )
    ap.add_argument(
        "--all",
        action="store_true",
        help="Run all pipeline stages in order.",
    )
    ap.add_argument(
        "--sample",
        action="store_true",
        help="Run on a representative sample of 50-100 journeys in sample_run/ instead of the full 8.5M dataset.",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Skip stages that already have validated completed checkpoints.",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Force re-execution of stages even if already completed.",
    )
    ap.add_argument(
        "--status",
        action="store_true",
        help="Print current checkpoint status and exit.",
    )
    ap.add_argument(
        "--resume-crawl",
        action="store_true",
        help="In Stage 'ntes', politely fetch pending dataset trains from NTES.",
    )
    ap.add_argument(
        "--max-crawl-trains",
        type=int,
        default=0,
        help="Optional cap on number of pending trains to fetch when --resume-crawl is set (0 = all pending).",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    paths = resolve_paths(cfg, is_sample=args.sample)
    ckpt = CheckpointManager(paths.checkpoints_dir)

    if args.status:
        print(ckpt.summary_text())
        return 0

    logger = setup_logging(paths.logs_dir, cfg.get("runtime", {}).get("log_level", "INFO"))

    # Always verify parent Parquet exists & is readable before doing anything
    verify_parent_parquet(paths.parent_parquet, cfg["dataset"]["expected_columns"])

    stages_to_run = PIPELINE_STAGES if args.all else (args.stage or [])
    if not stages_to_run:
        print("Specify --all, --stage <name>, or --status. Use -h for help.")
        return 1

    # In sample mode, ensure the representative sample Parquet exists before running stages
    if args.sample:
        sample_in = paths.working_dir / "sample_input.parquet"
        if args.force or not sample_in.exists():
            extract_representative_sample(cfg, paths)

    pipeline_t0 = time.time()
    logger.info(
        "Starting pipeline | mode=%s | stages=%s | resume=%s | force=%s",
        "SAMPLE" if args.sample else "FULL",
        ",".join(stages_to_run),
        args.resume,
        args.force,
    )

    for stage in stages_to_run:
        if args.resume and not args.force and ckpt.is_completed(stage):
            logger.info("Skipping stage '%s' (already completed and validated in checkpoint).", stage)
            continue

        if stage == "inspect":
            run_stage_inspect(cfg, paths, ckpt)
        elif stage == "internal":
            run_stage_internal(cfg, paths, ckpt)
        elif stage == "research":
            run_stage_research(cfg, paths, ckpt)
        elif stage == "ntes":
            run_stage_ntes(
                cfg,
                paths,
                ckpt,
                resume_crawl=args.resume_crawl,
                max_trains=args.max_crawl_trains,
            )
        elif stage == "refdb":
            run_stage_refdb(cfg, paths, ckpt)
        elif stage == "match":
            run_stage_match(cfg, paths, ckpt)
        elif stage == "recover":
            run_stage_recover(cfg, paths, ckpt)
        elif stage == "validate":
            run_stage_validate(cfg, paths, ckpt)
        elif stage == "export":
            run_stage_export(cfg, paths, ckpt, pipeline_start_time=pipeline_t0)

    logger.info("Requested stages finished in %.2fs.", time.time() - pipeline_t0)
    print("\n" + ckpt.summary_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
