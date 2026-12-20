<#
.SYNOPSIS
    One-command Windows PowerShell runner for the full 8.56M-row Indian Railways preprocessing pipeline.
.DESCRIPTION
    1. Optionally resumes the polite NTES crawl for the 433 pending dataset trains (skips already-fetched 4,094 trains).
    2. Runs all 8 preprocessing stages with checkpoint/resume support.
    3. Runs standalone final validation (exact 17-column Arrow schema + all required reports).
.EXAMPLE
    .\run_full_pipeline.ps1                  # Resume 433 pending NTES trains, then run full pipeline & validate
    .\run_full_pipeline.ps1 -SkipCrawl       # Use existing 4,094 NTES schedules immediately, then run full pipeline
#>
param(
    [switch]$SkipCrawl
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "=== Indian Railways Full Preprocessing Pipeline ===" -ForegroundColor Cyan

if (-not $SkipCrawl) {
    Write-Host "`n[1/3] Resuming polite NTES crawl for pending dataset trains..." -ForegroundColor Yellow
    python -u main.py --stage ntes --resume-crawl --force
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "NTES resume exited with code $LASTEXITCODE. Continuing with schedules already on disk."
    }
} else {
    Write-Host "`n[1/3] Skipping NTES network crawl (-SkipCrawl). Using existing local schedules." -ForegroundColor Yellow
}

Write-Host "`n[2/3] Running full preprocessing pipeline (checkpoint-resumable)..." -ForegroundColor Yellow
python -u main.py --all --resume
if ($LASTEXITCODE -ne 0) {
    Write-Error "Pipeline failed with exit code $LASTEXITCODE. Fix the issue and re-run with --all --resume."
    exit $LASTEXITCODE
}

Write-Host "`n[3/3] Running final schema and deliverable validation..." -ForegroundColor Yellow
python -u validate_pipeline.py
if ($LASTEXITCODE -ne 0) {
    Write-Error "Validation failed with exit code $LASTEXITCODE."
    exit $LASTEXITCODE
}

Write-Host "`n=== ALL STAGES AND VALIDATION PASSED ===" -ForegroundColor Green
Write-Host "Cleaned Parquet : $PSScriptRoot\final_output\cleaned_train_dataset.parquet"
Write-Host "Summary Report  : $PSScriptRoot\reports\execution_summary.txt"
