"""Stage 4a: Inspect existing RailPull/NTES crawl and optionally resume missing trains politely."""

from __future__ import annotations

import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set

from .utils import (
    CheckpointManager,
    RunPaths,
    atomic_write_json,
    get_duckdb_connection,
)

logger = logging.getLogger("railway_prep.ntes")


def _load_dataset_trains(cfg: Dict[str, Any], paths: RunPaths) -> Set[str]:
    con = get_duckdb_connection(cfg, paths.working_dir)
    rows = con.execute(
        f"SELECT DISTINCT CAST(train_number AS VARCHAR) FROM read_parquet('{paths.parent_parquet.as_posix()}')"
    ).fetchall()
    con.close()
    return {str(r[0]).strip() for r in rows if r[0] is not None and str(r[0]).strip()}


def inspect_existing_crawl(cfg: Dict[str, Any], paths: RunPaths) -> Dict[str, Any]:
    """Audit existing RailPull/NTES schedules, errors, and pending trains without making network calls."""
    dataset_trains = _load_dataset_trains(cfg, paths)
    sched_dir = paths.railpull_schedules_dir

    valid_fetched: Set[str] = set()
    corrupt_files: List[str] = []
    valid_from_dates: Set[str] = set()
    sample_schema_keys: List[str] = []

    if sched_dir.exists():
        for jf in sched_dir.glob("*.json"):
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
                stations = data.get("stations") or []
                if isinstance(stations, list) and len(stations) >= 2:
                    valid_fetched.add(jf.stem)
                    vf = data.get("ValidFrom")
                    if vf:
                        valid_from_dates.add(str(vf))
                    if not sample_schema_keys:
                        sample_schema_keys = sorted(data.keys())
                else:
                    corrupt_files.append(jf.name)
            except Exception:
                corrupt_files.append(jf.name)

    errors_map: Dict[str, str] = {}
    if paths.railpull_errors_file.exists():
        try:
            errors_map = json.loads(paths.railpull_errors_file.read_text(encoding="utf-8"))
        except Exception:
            errors_map = {}

    crawl_status = {}
    if paths.railpull_status_file.exists():
        try:
            crawl_status = json.loads(paths.railpull_status_file.read_text(encoding="utf-8"))
        except Exception:
            crawl_status = {}

    fetched_in_dataset = dataset_trains & valid_fetched
    failed_in_dataset = (dataset_trains - valid_fetched) & set(errors_map.keys())
    pending_trains = sorted(dataset_trains - valid_fetched - set(errors_map.keys()))

    return {
        "railpull_root": str(paths.railpull_root),
        "schedules_dir": str(sched_dir),
        "crawl_status_file": crawl_status,
        "dataset_unique_trains": len(dataset_trains),
        "schedules_on_disk_valid": len(valid_fetched),
        "schedules_corrupt_or_incomplete": len(corrupt_files),
        "dataset_trains_fetched": len(fetched_in_dataset),
        "dataset_coverage_pct": round(len(fetched_in_dataset) / max(1, len(dataset_trains)) * 100.0, 2),
        "dataset_trains_previously_failed": len(failed_in_dataset),
        "dataset_trains_pending": len(pending_trains),
        "pending_trains_list": pending_trains,
        "observed_valid_from_dates_sample": sorted(valid_from_dates)[:15],
        "historical_timetable_available": False,
        "historical_note": (
            "NTES via RailPull returns CURRENT timetable (ValidFrom late 2026), NOT 2025-02..2026-02 "
            "historical timetables. Use strictly as EXTERNAL_CURRENT_TIMETABLE fallback."
        ),
        "safe_resumption_supported": True,
    }


def resume_missing_ntes_trains(
    cfg: Dict[str, Any],
    paths: RunPaths,
    pending_trains: List[str],
    max_trains: int = 0,
) -> Dict[str, Any]:
    """Politely resume fetching ONLY pending dataset trains using RailPull's NTESClient.
    Saves every response atomically and updates errors.json and crawl-status.json in batches.
    """
    if not pending_trains:
        logger.info("No pending NTES trains to fetch.")
        return {"fetched_now": 0, "failed_now": 0, "remaining": 0}

    # Add railpull root to sys.path so we reuse its documented NTES client without duplicating code
    rp_str = str(paths.railpull_root)
    if rp_str not in sys.path:
        sys.path.insert(0, rp_str)

    try:
        import functools
        from ntes import NTESClient
        from ntes.exceptions import NTESError
    except ImportError as e:
        raise ImportError(
            f"Cannot import NTESClient from {paths.railpull_root}. "
            "Install railpull requirements or run without --resume-crawl to use existing 4,094 schedules."
        ) from e

    ncfg = cfg.get("ntes_crawler", {})
    pause = max(0.6, float(ncfg.get("pause_seconds", 1.2)))
    jitter = float(ncfg.get("jitter_seconds", 0.4))
    connect_to = int(ncfg.get("connect_timeout_seconds", 10))
    read_to = int(ncfg.get("read_timeout_seconds", 30))
    max_retries = int(ncfg.get("max_retries", 4))
    max_consec_fail = int(ncfg.get("max_consecutive_failures", 12))
    batch_size = int(ncfg.get("batch_checkpoint_size", 25))

    client = NTESClient()
    client.session.request = functools.partial(
        client.session.request, timeout=(connect_to, read_to)
    )

    paths.railpull_schedules_dir.mkdir(parents=True, exist_ok=True)
    errors_map: Dict[str, str] = {}
    if paths.railpull_errors_file.exists():
        errors_map = json.loads(paths.railpull_errors_file.read_text(encoding="utf-8"))

    todo = pending_trains[:max_trains] if max_trains > 0 else pending_trains
    logger.info("Resuming polite NTES crawl for %d pending trains (pause=%.1fs)...", len(todo), pause)

    fetched_now = 0
    failed_now = 0
    consec_net_fail = 0

    for idx, train_no in enumerate(todo, start=1):
        out_file = paths.railpull_schedules_dir / f"{train_no}.json"
        if out_file.exists():
            continue

        result = None
        for attempt in range(max_retries):
            try:
                result = client.schedule(train_no)
                consec_net_fail = 0
                break
            except NTESError:
                consec_net_fail = 0
                result = None
                break
            except Exception as e:
                wait = [5, 25, 60, 0][min(attempt, 3)]
                logger.warning("Network error for train %s (attempt %d/%d): %s", train_no, attempt + 1, max_retries, e)
                if attempt == max_retries - 1:
                    consec_net_fail += 1
                    if consec_net_fail >= max_consec_fail:
                        atomic_write_json(paths.railpull_errors_file, errors_map)
                        logger.error("Stopping politely after %d consecutive network failures.", consec_net_fail)
                        return {
                            "fetched_now": fetched_now,
                            "failed_now": failed_now,
                            "remaining": len(todo) - idx + 1,
                            "stopped_early": "consecutive_network_failures",
                        }
                else:
                    time.sleep(wait)

        if result and result.get("stations"):
            atomic_write_json(out_file, result)
            fetched_now += 1
        else:
            errors_map[train_no] = "empty-or-error"
            failed_now += 1

        time.sleep(pause + random.uniform(0, jitter))

        if idx % batch_size == 0 or idx == len(todo):
            atomic_write_json(paths.railpull_errors_file, errors_map)
            status_obj = {
                "phase": "DONE" if idx == len(todo) else "resuming",
                "fetchedThisRun": fetched_now,
                "failedThisRun": failed_now,
                "remaining": len(todo) - idx,
                "schedulesOnDisk": len(list(paths.railpull_schedules_dir.glob("*.json"))),
                "failed": len(errors_map),
                "updatedAt": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            atomic_write_json(paths.railpull_status_file, status_obj)
            logger.info("NTES resume progress: %d/%d (ok=%d, fail=%d)", idx, len(todo), fetched_now, failed_now)

    return {"fetched_now": fetched_now, "failed_now": failed_now, "remaining": 0}


def run_stage_ntes(
    cfg: Dict[str, Any],
    paths: RunPaths,
    ckpt: CheckpointManager,
    resume_crawl: bool = False,
    max_trains: int = 0,
) -> Dict[str, Any]:
    """Stage 4a: Inspect existing NTES crawl status and optionally resume missing trains."""
    t0 = time.time()
    ckpt.mark_started("ntes")
    logger.info("=== STAGE 4a: NTES Crawl Audit & Acquisition ===")

    try:
        audit = inspect_existing_crawl(cfg, paths)
        logger.info(
            "Existing NTES crawl: %d/%d dataset trains fetched (%.2f%%), %d failed, %d pending",
            audit["dataset_trains_fetched"],
            audit["dataset_unique_trains"],
            audit["dataset_coverage_pct"],
            audit["dataset_trains_previously_failed"],
            audit["dataset_trains_pending"],
        )

        if resume_crawl and audit["dataset_trains_pending"] > 0:
            resume_stats = resume_missing_ntes_trains(
                cfg, paths, audit["pending_trains_list"], max_trains=max_trains
            )
            audit = inspect_existing_crawl(cfg, paths)
            audit["resume_run_stats"] = resume_stats
        else:
            audit["resume_run_stats"] = {
                "skipped": True,
                "reason": "Using existing local NTES crawl output (pass --resume-crawl to fetch pending trains).",
            }

        # Persist pending trains list separately and save compact summary report
        pending_file = paths.checkpoints_dir / "ntes_pending_trains.json"
        atomic_write_json(pending_file, audit["pending_trains_list"])
        audit_summary = {k: v for k, v in audit.items() if k != "pending_trains_list"}
        audit_summary["pending_trains_file"] = str(pending_file)

        out_json = paths.reports_dir / "ntes_crawl_status.json"
        atomic_write_json(out_json, audit_summary)

        duration = time.time() - t0
        ckpt.mark_completed(
            "ntes",
            outputs=[out_json, pending_file],
            metrics={
                "fetched": audit_summary["dataset_trains_fetched"],
                "pending": audit_summary["dataset_trains_pending"],
            },
            duration_sec=duration,
        )
        logger.info("Stage 4a completed in %.2fs -> %s", duration, out_json)
        return audit_summary
    except Exception as e:
        ckpt.mark_failed("ntes", str(e))
        raise
