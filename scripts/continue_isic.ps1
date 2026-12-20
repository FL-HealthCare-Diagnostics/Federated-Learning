# Continues the ISIC pipeline unattended. Safe to rerun at any time (after a restart, crash or usage limit):
#   - waits while a feature-extraction process is running (never starts a duplicate)
#   - resumes feature extraction if it is incomplete (resumes from .progress.json)
#   - runs the stages in priority order: mandatory stages first, optional ones (LOCO, post-hoc mu
#     sensitivity) last, then refreshes the tables, figures and report
#   - completed runs are skipped inside every stage (results/isic2019/runs/*.json)
# Started detached (Start-Process), so it does not depend on the interactive session that launched it.
# Usage (repository root):  powershell -ExecutionPolicy Bypass -File scripts\continue_isic.ps1
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONWARNINGS = "ignore"
$py = ".\.venv\Scripts\python.exe"
$log = "logs\continue_isic.log"
function Write-Log($m) {
  $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m"; Write-Host $line
  # retry: a reader (e.g. tail -f) can briefly lock the file on Windows
  for ($i = 0; $i -lt 20; $i++) { try { Add-Content $log $line -ErrorAction Stop; return } catch { Start-Sleep 3 } }
}
function Get-MainPy { Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "main\.py" } }

$others = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "continue_isic" -and $_.ProcessId -ne $PID }
if ($others) { Write-Log "another continue_isic.ps1 is running (PID $($others.ProcessId)); exiting"; exit 0 }

Write-Log "continue_isic started"
while (Get-MainPy | Where-Object { $_.CommandLine -match "features" }) { Start-Sleep 30 }

function Test-FeaturesComplete {
  $files = @("train_clean","test") + (0..9 | ForEach-Object { "train_aug_{0:D2}" -f $_ })
  foreach ($f in $files) {
    $p = "data\processed\isic2019\features\$f.progress.json"
    if (-not (Test-Path $p)) { return $false }
    if (-not (Get-Content $p -Raw | ConvertFrom-Json).complete) { return $false }
  }
  return $true
}
for ($i = 1; $i -le 3 -and -not (Test-FeaturesComplete); $i++) {
  Write-Log "features incomplete; resuming extraction (attempt $i)"
  & $py -u main.py features --dataset isic *>> logs\isic_features.log
}
if (-not (Test-FeaturesComplete)) { Write-Log "BLOCKED: feature extraction still incomplete"; exit 1 }
# record the features stage as passed if the extraction process finished without doing so
& $py main.py features --dataset isic *>> logs\isic_features.log

function Invoke-Stage($stage) {
  if (Get-MainPy) { Write-Log "another main.py is running; waiting"; while (Get-MainPy) { Start-Sleep 30 } }
  Write-Log "stage ${stage}: start"
  & $py -u main.py $stage --dataset isic *>> logs\pipeline_isic_continue.log
  $ok = ($LASTEXITCODE -eq 0)
  Write-Log "stage ${stage}: $(if ($ok) {'passed'} else {"FAILED (exit $LASTEXITCODE)"})"
  return $ok
}

# 1. smoke pass on ISIC (minutes): exercises every stage on the real features before the long runs.
#    Smoke outputs go to results\_smoke and are never reported as results.
if (-not (Invoke-Stage "verify_features")) { Write-Log "BLOCKED: feature verification failed"; exit 1 }
if (Get-MainPy) { while (Get-MainPy) { Start-Sleep 30 } }
Write-Log "smoke pass: start"
& $py -u main.py all --dataset isic --profile smoke *>> logs\pipeline_isic_smoke.log
if ($LASTEXITCODE -ne 0) { Write-Log "BLOCKED: ISIC smoke pass failed (see logs\pipeline_isic_smoke.log)"; exit 1 }
Write-Log "smoke pass: passed"

# 2. full profile
$mandatory = "verify_features","heterogeneity","baselines","select_mu","federated","evaluate","communication","compare","lesion_sensitivity","figures","privacy"
foreach ($s in $mandatory) { if (-not (Invoke-Stage $s)) { Write-Log "BLOCKED at mandatory stage $s"; exit 1 } }
& $py -m src.evaluation.report *>> $log

$optional = "sensitivity","loco"
foreach ($s in $optional) { if (-not (Invoke-Stage $s)) { Write-Log "optional stage $s failed; continuing" } }
foreach ($s in "evaluate","compare","figures") { Invoke-Stage $s | Out-Null }   # refresh with optional results
& $py -m src.evaluation.report *>> $log
& $py -m pytest tests -q -p no:cacheprovider *>> $log
Write-Log "continue_isic finished"
