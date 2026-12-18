# Quick end-to-end check of every training stage at a tiny budget (outputs in results/_smoke).
$env:PYTHONWARNINGS = "ignore"
$py = ".\.venv\Scripts\python.exe"
foreach ($s in "heterogeneity","baselines","select_mu","federated","loco","sensitivity","evaluate","communication","compare","privacy","figures") {
  & $py main.py $s --dataset heart --profile smoke; if ($LASTEXITCODE -ne 0) { exit 1 }
}
