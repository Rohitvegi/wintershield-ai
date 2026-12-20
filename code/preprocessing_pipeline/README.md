# Indian Railways Dataset Preprocessing & Missing-Information Recovery Pipeline

Modular, restartable, Windows-compatible Python pipeline for cleaning, validating, and recovering missing information in the 8.56M-row Indian Railways station-level dataset (`indian_railways_fog_normal.parquet`) in preparation for downstream railway GPS reconstruction and fog-related delay prediction.

## Key Guarantees

- **Parent Dataset Untouched**: Reads `indian_railways_fog_normal.parquet` strictly read-only. Never modifies, overwrites, renames, or deletes it.
- **Exact 17-Column Output Schema**: `final_output/cleaned_train_dataset.parquet` preserves the exact 17 original columns and PyArrow data types. No GPS coordinates, weather features, ML features, artificial rows, or metadata columns are added.
- **Historical Honesty**: Distinguishes `INTERNAL_MATHEMATICAL`, `EXTERNAL_HISTORICAL_TIMETABLE`, and `EXTERNAL_CURRENT_TIMETABLE`. RailPull/NTES schedules (`ValidFrom` late 2026) are strictly tagged `EXTERNAL_CURRENT_TIMETABLE` and never treated as 2025–2026 historical ground truth.
- **No Fabricated Actuals**: Never replaces missing `actual_arrival` / `actual_departure` with scheduled timestamps or assumes missing delay equals zero.
- **Preserve Useful Partial Journeys**: Evaluates station-record quality and complete-journey reconstruction quality separately. Never discards an entire journey because one intermediate station is incomplete; preserves sequence gaps in `reports/route_recovery_report.csv` without fabricating rows.
- **Memory-Safe & Restartable**: Tuned for Windows 11 / AMD Ryzen 7 5825U / 16 GB RAM using bounded-memory DuckDB (`6GB` limit with disk spilling), streaming PyArrow writers, atomic file writes, and stage-level + train-level checkpoints.

---

## Directory Structure

```text
preprocessing_output/
├── config.yaml
├── requirements.txt
├── README.md
├── main.py
├── src/
│   ├── __init__.py
│   ├── utils.py
│   ├── data_inspection.py
│   ├── internal_recovery.py
│   ├── timetable_research.py
│   ├── ntes_crawler.py
│   ├── reference_database.py
│   ├── external_matching.py
│   ├── missing_value_recovery.py
│   ├── duplicate_detection.py
│   ├── journey_validation.py
│   ├── quality_assessment.py
│   └── export_results.py
├── data/
│   ├── working/
│   ├── cache/
│   └── railway_reference_database/
├── checkpoints/
├── logs/
├── reports/
└── final_output/
```

---

## Windows PowerShell Execution Commands

All commands below are for **Windows PowerShell** from the pipeline directory:

```powershell
Set-Location "C:\Users\k.Namruth\Downloads\hackathon_amazon\datasets\preprocessing_output"
```

### 1. Create a Virtual Environment

```powershell
python -m venv .venv
```

### 2. Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.)*

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run Baseline Inspection Only (Stage 1, Read-Only)

```powershell
python main.py --stage inspect
```

### 5. Run Sample Test (50–100 Representative Journeys)

```powershell
python main.py --sample --all
```

Inspect sample outputs in `sample_run\reports\execution_summary.txt` and `sample_run\final_output\cleaned_train_dataset.parquet`.

### 6. Audit or Politely Resume Existing NTES Crawl (Stage 4a)

Audit existing 4,094 crawled schedules (no network requests):

```powershell
python main.py --stage ntes
```

Politely resume ONLY the pending trains (skips already crawled & failed trains):

```powershell
python main.py --stage ntes --resume-crawl
```

### 7. Run the Full 8.56M-Row Preprocessing Pipeline

*(Run only after reviewing and approving sample test results.)*

```powershell
python main.py --all
```

### 8. Check Status & Resume Interrupted Processing

View completed, pending, and failed stages:

```powershell
python main.py --status
```

Resume from the last validated checkpoint (skips completed stages automatically):

```powershell
python main.py --all --resume
```

Run a single stage independently:

```powershell
python main.py --stage internal
python main.py --stage refdb
python main.py --stage match
python main.py --stage recover
python main.py --stage validate
python main.py --stage export
```
