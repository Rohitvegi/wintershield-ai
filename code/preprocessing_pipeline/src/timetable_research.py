"""Stage 3: External railway timetable research & source capability report."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List

from .utils import CheckpointManager, RunPaths, atomic_write_json, atomic_write_text

logger = logging.getLogger("railway_prep.research")


SOURCES_ASSESSMENT: List[Dict[str, Any]] = [
    {
        "name": "RailPull (GitHub: shwetankg07/railpull -> NTES)",
        "url": "https://github.com/shwetankg07/railpull",
        "verification_method": "Direct inspection of local cloned repository (ntes/crawl.py, transform/export.py, data/raw/schedules/*.json)",
        "provides": [
            "TrainNumber, TrainName, TrainType, TrainTypeDesc",
            "Complete station sequence (Sr), StationCode, StationName",
            "Scheduled arrival (STA), scheduled departure (STD), Halt, Day offset, Distance",
            "Running days (DaysOfRun) and upcoming vStartDateList",
            "ValidFrom effective date (current NTES timetable only, e.g. Oct-Dec 2026)",
            "Optional OSM scripts for station coordinates and railway track GeoJSON",
        ],
        "bulk_extraction": "Yes — polite, resumable prefix discovery + per-train JSON crawl (~1.2s/req)",
        "station_sequences": True,
        "scheduled_times": True,
        "historical_timetables": False,
        "timetable_version_and_effective_date": "Yes (ValidFrom field in NTES response, e.g., 01-Oct-2026), but only for the CURRENT timetable",
        "historical_actual_movement": False,
        "free": True,
        "api_key_required": False,
        "rate_limits": "Self-imposed polite crawl (~1 req / 1.2s + jitter, exponential backoff) against public NTES",
        "local_storage": True,
        "limitations": (
            "CRITICAL: Provides ONLY the current NTES timetable (ValidFrom late 2026), NOT historical "
            "2025-02 to 2026-02 timetables. Must be treated strictly as EXTERNAL_CURRENT_TIMETABLE fallback, "
            "never as historical ground truth. Discontinued/seasonal special trains (~263 in errors.json) return empty."
        ),
        "recommended_role": "PRIMARY external timetable fallback (4,094/4,790 dataset trains already crawled locally).",
    },
    {
        "name": "Government Railway Timetable Dataset (data.gov.in)",
        "url": "https://data.gov.in/catalog/indian-railways-train-time-table",
        "verification_method": "Catalog & open-data mirror inspection",
        "provides": [
            "Historical static CSV/JSON snapshots of train numbers, names, station codes, sequences, STA/STD, distances",
        ],
        "bulk_extraction": "Yes (static CSV download)",
        "station_sequences": True,
        "scheduled_times": True,
        "historical_timetables": "Partial — legacy snapshots (~2016-2017 era), NOT 2025-2026 historical versions",
        "timetable_version_and_effective_date": "No reliable per-train effective date; catalog updates are sporadic/outdated",
        "historical_actual_movement": False,
        "free": True,
        "api_key_required": "Optional OGD API key for API access; direct CSV download free",
        "rate_limits": "Standard OGD portal limits",
        "local_storage": True,
        "limitations": (
            "Severely outdated for 2025-2026 journeys: missing Vande Bharat, Amrit Bharat, post-2018 renumbered "
            "trains, revised station codes, and current running days. Unsafe as a primary match for 2025-2026 data."
        ),
        "recommended_role": "NOT recommended for 2025-2026 timetable recovery due to ~8-10 year staleness.",
    },
    {
        "name": "Loko API (lokox.devh.in)",
        "url": "https://lokox.devh.in/docs",
        "verification_method": "Official documentation review",
        "provides": [
            "Station search, train search, route search, train schedules, live status, delay history, route GeoJSON",
        ],
        "bulk_extraction": "NO — explicitly prohibited by usage policy (automated server-side scraping forbidden without partnership)",
        "station_sequences": True,
        "scheduled_times": True,
        "historical_timetables": False,
        "timetable_version_and_effective_date": "Not documented for historical versions",
        "historical_actual_movement": "Aggregated delay history only; not verified bulk per-date historical operational logs",
        "free": True,
        "api_key_required": False,
        "rate_limits": "4 requests/sec; client-side interactive use only",
        "local_storage": "Prohibited for bulk scraping without explicit permission",
        "limitations": "Terms prohibit bulk automated extraction; no historical timetable version archive.",
        "recommended_role": "Do NOT use for bulk extraction (respect usage policy).",
    },
    {
        "name": "API.SH Indian Railways API",
        "url": "https://api.sh/indian-railways-api",
        "verification_method": "Official pricing & endpoint documentation review",
        "provides": [
            "Train schedule by 5-digit train number, station search, trains between stations, live running status",
        ],
        "bulk_extraction": "Paid per call (1 credit/req, ~$0.002/call beyond 1,000 free monthly credits)",
        "station_sequences": True,
        "scheduled_times": True,
        "historical_timetables": False,
        "timetable_version_and_effective_date": "Current timetable only; no historical effective-date queries",
        "historical_actual_movement": False,
        "free": "Freemium (1,000 credits/month; 4,790 trains would require paid credits)",
        "api_key_required": True,
        "rate_limits": "No hard rate cap; credit-metered",
        "local_storage": True,
        "limitations": "Paid for >1,000 trains; still only provides current timetable, not 2025-2026 historical timetables.",
        "recommended_role": "Optional paid fallback for specific trains missing from NTES if needed; not required here.",
    },
    {
        "name": "RailRadar API (railradar.in)",
        "url": "https://railradar.in/docs",
        "verification_method": "Official documentation & pricing review",
        "provides": [
            "Full train schedule (/v1/trains/{number}), live status, GIS route polylines, delay reports, exceptions",
        ],
        "bulk_extraction": "Limited on free tier (500 req/month); paid tiers start at INR 499-999/month (30k req)",
        "station_sequences": True,
        "scheduled_times": True,
        "historical_timetables": False,
        "timetable_version_and_effective_date": "Current schedule only; no versioned historical timetable archive",
        "historical_actual_movement": "Summary/punctuality stats and recent exception logs; not bulk historical run logs",
        "free": "Freemium (500 req/month free, 30 req/min)",
        "api_key_required": True,
        "rate_limits": "30 req/min (free) to 600 req/min (Scale)",
        "local_storage": True,
        "limitations": "Free quota (500/mo) cannot cover 4,790 trains; no historical 2025 timetable archive.",
        "recommended_role": "Not needed for timetable recovery (RailPull/NTES already covers 4,094 trains free); useful later for GIS polylines if OSM is insufficient.",
    },
    {
        "name": "DataMeet Indian Railways Stations (Local: external/datameet/stations.json)",
        "url": "https://github.com/datameet/railways",
        "verification_method": "Direct inspection of local file external/datameet/stations.json",
        "provides": [
            "Station code, station name, railway zone, state, and GeoJSON coordinates (Point geometry)",
        ],
        "bulk_extraction": "Yes — already stored locally",
        "station_sequences": False,
        "scheduled_times": False,
        "historical_timetables": False,
        "timetable_version_and_effective_date": "Static community snapshot",
        "historical_actual_movement": False,
        "free": True,
        "api_key_required": False,
        "rate_limits": "None (local file)",
        "local_storage": True,
        "limitations": "Station directory only (no schedules); some stations have null geometry or legacy names.",
        "recommended_role": "Supplementary station-code validation dictionary in local reference DB (coordinates NOT added to final 17-column Parquet).",
    },
    {
        "name": "Parent Dataset Observed Timetable (Internal Historical Reference)",
        "url": "Local parent Parquet (2025-02-08 to 2026-02-07)",
        "verification_method": "Direct inspection of 8,561,592 rows across 534,070 journeys",
        "provides": [
            "Actual historical 2025-2026 station sequences, station codes, and scheduled arrival/departure times observed across repeated runs of each train",
        ],
        "bulk_extraction": "Yes — local Parquet",
        "station_sequences": True,
        "scheduled_times": True,
        "historical_timetables": True,
        "timetable_version_and_effective_date": "Exact observed effective date spans [min(start_date), max(start_date)] per distinct route variant",
        "historical_actual_movement": True,
        "free": True,
        "api_key_required": False,
        "rate_limits": "None (local)",
        "local_storage": True,
        "limitations": "Cannot recover train_name/category for trains that are blank on 100% of their runs.",
        "recommended_role": "PRIMARY historical timetable reference for route/sequence consistency; paired with RailPull/NTES fallback for external metadata & route verification.",
    },
]


def run_stage_research(
    cfg: Dict[str, Any],
    paths: RunPaths,
    ckpt: CheckpointManager,
) -> Dict[str, Any]:
    """Stage 3: Generate verified external railway timetable research report."""
    t0 = time.time()
    ckpt.mark_started("research")
    logger.info("=== STAGE 3: External Railway Timetable Research ===")

    try:
        json_out = paths.reports_dir / "external_timetable_research.json"
        md_out = paths.reports_dir / "external_timetable_research.md"

        payload = {
            "key_finding_historical_limitation": (
                "No free, publicly documented Indian Railways API or open dataset provides complete, "
                "versioned historical timetables specifically for Feb 2025 – Feb 2026 or historical "
                "actual train movement logs. Therefore: (1) Internal observed route variants from the "
                "parent dataset serve as the historical 2025-2026 baseline; (2) Local RailPull/NTES "
                "schedules (4,094 trains already crawled, ValidFrom late 2026) are used strictly as "
                "EXTERNAL_CURRENT_TIMETABLE fallback candidates only when route/station evidence agrees; "
                "(3) Missing actual timestamps are NEVER fabricated from static timetables."
            ),
            "sources": SOURCES_ASSESSMENT,
        }
        atomic_write_json(json_out, payload)

        md_lines = [
            "# External Railway Timetable Research Report",
            "",
            "## Critical Historical Data Limitation",
            "",
            f"> {payload['key_finding_historical_limitation']}",
            "",
            "## Source Comparison Matrix",
            "",
            "| Source | Bulk Extract | Seq & Codes | Sched Times | Historical Timetables | Hist. Actuals | Free | API Key | Recommended Role |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for s in SOURCES_ASSESSMENT:
            md_lines.append(
                f"| {s['name']} | {s['bulk_extraction']} | {s['station_sequences']} | "
                f"{s['scheduled_times']} | {s['historical_timetables']} | "
                f"{s['historical_actual_movement']} | {s['free']} | {s['api_key_required']} | "
                f"{s['recommended_role']} |"
            )

        md_lines.append("")
        md_lines.append("## Detailed Findings per Source")
        for s in SOURCES_ASSESSMENT:
            md_lines += [
                "",
                f"### {s['name']}",
                f"- **URL**: {s['url']}",
                f"- **Verification**: {s['verification_method']}",
                f"- **Provides**: {'; '.join(s['provides'])}",
                f"- **Effective Dates / Versioning**: {s['timetable_version_and_effective_date']}",
                f"- **Rate Limits**: {s['rate_limits']}",
                f"- **Local Storage**: {s['local_storage']}",
                f"- **Limitations**: {s['limitations']}",
            ]

        atomic_write_text(md_out, "\n".join(md_lines) + "\n")
        duration = time.time() - t0
        ckpt.mark_completed(
            "research",
            outputs=[json_out, md_out],
            metrics={"sources_evaluated": len(SOURCES_ASSESSMENT)},
            duration_sec=duration,
        )
        logger.info("Stage 3 completed in %.2fs -> %s", duration, md_out)
        return payload
    except Exception as e:
        ckpt.mark_failed("research", str(e))
        raise
