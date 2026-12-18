# Runs the validated pipeline in order. Stages that already passed are skipped, and completed runs inside a stage
# are skipped (results/<dataset>/runs/*.json), so rerunning this script resumes after an interruption.
#   .\scripts\run_pipeline.ps1                 # full research configuration
#   .\scripts\run_pipeline.ps1 -Profile smoke  # tiny budget, writes to results/_smoke
param([ValidateSet("smoke","dev","full")][string]$Profile = "full", [ValidateSet("heart","isic","both")][string]$Dataset = "both")
$ErrorActionPreference = "Stop"
$env:PYTHONWARNINGS = "ignore"
$py = ".\.venv\Scripts\python.exe"
$running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "main.py" }
if ($running) { Write-Host "main.py is already running (PID $($running.ProcessId)); not starting a duplicate."; exit 1 }
& $py -m pytest tests -q -p no:cacheprovider
if ($LASTEXITCODE -ne 0) { Write-Host "Tests failed; pipeline not started."; exit 1 }
& $py main.py all --dataset $Dataset --profile $Profile
