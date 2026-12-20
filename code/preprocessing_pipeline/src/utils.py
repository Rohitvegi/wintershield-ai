"""Shared utilities: config loading, logging, atomic I/O, DuckDB setup, and checkpoint management."""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import yaml


PIPELINE_STAGES: List[str] = [
    "inspect",
    "internal",
    "research",
    "ntes",
    "refdb",
    "match",
    "recover",
    "validate",
    "export",
]


@dataclass
class RunPaths:
    """Resolved paths for either a full run or a sample run."""

    parent_parquet: Path
    output_root: Path
    run_root: Path
    working_dir: Path
    cache_dir: Path
    reference_db_dir: Path
    checkpoints_dir: Path
    logs_dir: Path
    reports_dir: Path
    final_output_dir: Path
    railpull_root: Path
    railpull_schedules_dir: Path
    railpull_status_file: Path
    railpull_errors_file: Path
    datameet_stations_json: Path
    is_sample: bool = False

    def ensure_dirs(self) -> None:
        for d in [
            self.run_root,
            self.working_dir,
            self.cache_dir,
            self.reference_db_dir,
            self.checkpoints_dir,
            self.logs_dir,
            self.reports_dir,
            self.final_output_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)


def load_config(config_path: Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_paths(cfg: Dict[str, Any], is_sample: bool = False) -> RunPaths:
    p = cfg["paths"]
    output_root = Path(p["output_root"])
    run_root = (
        output_root / cfg.get("sample", {}).get("output_subdir", "sample_run")
        if is_sample
        else output_root
    )
    # Reference DB and cache are shared so sample & full runs reuse the same local reference DB
    paths = RunPaths(
        parent_parquet=Path(p["parent_parquet"]),
        output_root=output_root,
        run_root=run_root,
        working_dir=run_root / p.get("working_dir", "data/working"),
        cache_dir=output_root / p.get("cache_dir", "data/cache"),
        reference_db_dir=output_root / p.get("reference_db_dir", "data/railway_reference_database"),
        checkpoints_dir=run_root / p.get("checkpoints_dir", "checkpoints"),
        logs_dir=run_root / p.get("logs_dir", "logs"),
        reports_dir=run_root / p.get("reports_dir", "reports"),
        final_output_dir=run_root / p.get("final_output_dir", "final_output"),
        railpull_root=Path(p["railpull_root"]),
        railpull_schedules_dir=Path(p["railpull_schedules_dir"]),
        railpull_status_file=Path(p["railpull_status_file"]),
        railpull_errors_file=Path(p["railpull_errors_file"]),
        datameet_stations_json=Path(p["datameet_stations_json"]),
        is_sample=is_sample,
    )
    paths.ensure_dirs()
    return paths


def setup_logging(logs_dir: Path, level: str = "INFO") -> logging.Logger:
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / "preprocessing.log"
    logger = logging.getLogger("railway_prep")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def verify_parent_parquet(parent_parquet: Path, expected_columns: List[str]) -> pa.Schema:
    """Verify parent Parquet exists, is readable, and matches expected 17 columns.
    Never modifies the parent Parquet file.
    """
    if not parent_parquet.exists():
        raise FileNotFoundError(
            f"CRITICAL: Parent Parquet file not found at: {parent_parquet}. "
            "Do not download or substitute another dataset."
        )
    if not parent_parquet.is_file():
        raise IOError(f"Parent Parquet path is not a file: {parent_parquet}")
    pf = pq.ParquetFile(parent_parquet)
    schema = pf.schema_arrow
    actual_cols = list(schema.names)
    if actual_cols != expected_columns:
        raise ValueError(
            f"Parent Parquet schema mismatch.\nExpected: {expected_columns}\nActual:   {actual_cols}"
        )
    return schema


def get_duckdb_connection(cfg: Dict[str, Any], working_dir: Path) -> duckdb.DuckDBPyConnection:
    """Create a memory-bounded DuckDB connection configured for 16 GB RAM Windows machines."""
    rt = cfg.get("runtime", {})
    tmp_dir = working_dir / "duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET memory_limit='{rt.get('duckdb_memory_limit', '6GB')}'")
    con.execute(f"SET threads={int(rt.get('duckdb_threads', 4))}")
    con.execute(f"SET temp_directory='{tmp_dir.as_posix()}'")
    con.execute("SET preserve_insertion_order=false")
    return con


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, default=str, ensure_ascii=False))


def atomic_copy_query_to_csv(con: duckdb.DuckDBPyConnection, sql: str, dest: Path) -> int:
    """Execute a DuckDB COPY to CSV atomically via a temp file and return row count."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    try:
        con.execute(f"COPY ({sql}) TO '{tmp.as_posix()}' (HEADER, DELIMITER ',')")
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    # Fast count without re-executing heavy query
    cnt = con.execute(
        f"SELECT count(*) FROM read_csv_auto('{dest.as_posix()}', header=true, all_varchar=true)"
    ).fetchone()[0]
    return int(cnt)


def atomic_copy_query_to_parquet(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    dest: Path,
    compression: str = "zstd",
    row_group_size: int = 100000,
) -> int:
    """Execute a DuckDB COPY to Parquet atomically via a temp file and return row count."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    try:
        con.execute(
            f"COPY ({sql}) TO '{tmp.as_posix()}' "
            f"(FORMAT PARQUET, COMPRESSION '{compression}', ROW_GROUP_SIZE {int(row_group_size)})"
        )
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    pf = pq.ParquetFile(dest)
    return int(pf.metadata.num_rows)


def write_parquet_exact_schema(
    src_parquet: Path,
    dest_parquet: Path,
    target_schema: pa.Schema,
    compression: str = "zstd",
    row_group_size: int = 100000,
) -> int:
    """Stream-cast a Parquet file to the exact original 17-column Arrow schema and write atomically."""
    dest_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest_parquet.with_suffix(dest_parquet.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()

    pf = pq.ParquetFile(src_parquet)
    total_rows = 0
    try:
        with pq.ParquetWriter(tmp, schema=target_schema, compression=compression) as writer:
            for batch in pf.iter_batches(batch_size=row_group_size):
                arrays = []
                for field in target_schema:
                    col = batch.column(field.name)
                    if col.type != field.type:
                        if pa.types.is_dictionary(field.type):
                            # Cast to value type first, then dictionary-encode
                            col = col.cast(field.type.value_type).dictionary_encode()
                            if col.type != field.type:
                                col = col.cast(field.type)
                        else:
                            col = col.cast(field.type)
                    arrays.append(col)
                out_batch = pa.RecordBatch.from_arrays(arrays, schema=target_schema)
                writer.write_batch(out_batch)
                total_rows += out_batch.num_rows
        os.replace(tmp, dest_parquet)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return total_rows


class CheckpointManager:
    """Stage-level checkpointing and restartability manager."""

    def __init__(self, checkpoints_dir: Path):
        self.checkpoints_dir = checkpoints_dir
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.checkpoints_dir / "pipeline_state.json"
        self.state: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        if self.state_file.exists():
            try:
                return json.loads(self.state_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "created_at": self._now(),
            "updated_at": self._now(),
            "stages": {s: {"status": "pending"} for s in PIPELINE_STAGES},
        }

    def _now(self) -> str:
        return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    def _save(self) -> None:
        self.state["updated_at"] = self._now()
        atomic_write_json(self.state_file, self.state)

    def is_completed(self, stage: str) -> bool:
        info = self.state.get("stages", {}).get(stage, {})
        if info.get("status") != "completed":
            return False
        # Verify declared output files still exist
        for p_str in info.get("outputs", []):
            if not Path(p_str).exists():
                return False
        return True

    def mark_started(self, stage: str) -> None:
        self.state.setdefault("stages", {})[stage] = {
            "status": "in_progress",
            "started_at": self._now(),
        }
        self._save()

    def mark_completed(
        self,
        stage: str,
        outputs: List[Path],
        metrics: Optional[Dict[str, Any]] = None,
        duration_sec: Optional[float] = None,
    ) -> None:
        # Validate all declared outputs exist before marking completed
        missing = [str(p) for p in outputs if not Path(p).exists()]
        if missing:
            self.mark_failed(stage, f"Output validation failed; missing files: {missing}")
            raise FileNotFoundError(f"Stage '{stage}' outputs missing: {missing}")
        self.state.setdefault("stages", {})[stage] = {
            "status": "completed",
            "completed_at": self._now(),
            "duration_sec": round(duration_sec, 2) if duration_sec is not None else None,
            "outputs": [str(p) for p in outputs],
            "metrics": metrics or {},
        }
        self._save()

    def mark_failed(self, stage: str, error: str) -> None:
        self.state.setdefault("stages", {})[stage] = {
            "status": "failed",
            "failed_at": self._now(),
            "error": error,
        }
        self._save()

    def last_successful_stage(self) -> Optional[str]:
        last = None
        for s in PIPELINE_STAGES:
            if self.is_completed(s):
                last = s
        return last

    def summary_text(self) -> str:
        lines = [
            "=== Pipeline Checkpoint Status ===",
            f"State file : {self.state_file}",
            f"Updated at : {self.state.get('updated_at')}",
            f"Last OK    : {self.last_successful_stage() or 'None'}",
            "",
        ]
        for s in PIPELINE_STAGES:
            info = self.state.get("stages", {}).get(s, {"status": "pending"})
            st = info.get("status", "pending")
            extra = ""
            if st == "completed" and info.get("duration_sec") is not None:
                extra = f" ({info['duration_sec']}s)"
            elif st == "failed":
                extra = f" — {info.get('error', '')}"
            lines.append(f"  {s:10s}: {st.upper()}{extra}")
        return "\n".join(lines)


def get_active_input_parquet(paths: RunPaths) -> Path:
    """Return the sample input parquet if running in sample mode, else the parent parquet."""
    if paths.is_sample:
        sample_in = paths.working_dir / "sample_input.parquet"
        if not sample_in.exists():
            raise FileNotFoundError(
                f"Sample input parquet not yet created at {sample_in}. Run sample extraction first."
            )
        return sample_in
    return paths.parent_parquet
