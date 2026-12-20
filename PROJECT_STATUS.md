# PROJECT_STATUS

_Last updated: 2026-12-18 14:55 (session 2)_

## Completed (verified)
- **Phases 0-2:**
  - Environment: Python 3.12.4 `.venv`, torch 2.16.0+cpu, albumentations 1.3.1, FLamby edacf54.
    Pins are in requirements.txt and requirements.lock.txt.
  - Hardware: i5-1335U, 7.7 GB RAM, CPU only.
- **Phase 3:**
  - Heart: 740 records, train [199, 172, 30, 85], test [104, 89, 16, 45]. Passed with 4 warnings.
  - ISIC: 25,331 raw images; split of 23,247; train [9930, 3163, 2691, 1807, 655, 351],
    test [2483, 791, 672, 452, 164, 88]. Centres reproduced one-to-one. Passed with 2 warnings
    (lesion overlap and 98 duplicate files).
  - Report: `results/data_integrity_report.json`.
- **Heart Phases 4-10:** heterogeneity, baselines (5 seeds), μ selection (selected μ = 0.001; validation scores are
  flat for μ ≤ 0.1), FedAvg/FedProx with 5 seeds plus extended 100 rounds, LOCO, post-hoc μ sensitivity,
  evaluation tables, communication cost, convergence, statistics, membership inference, figures.
- **Tests:** 23 pass (`python -m pytest tests -q`). The smoke pipeline passes for both datasets.

## ISIC (complete, full profile, 2026-12-18)
- Features (12 files) extracted and verified.
- Heterogeneity, baselines, μ selection (μ = 1, validation, lesion-grouped split), FedAvg/FedProx with 5 seeds
  plus extended 50 rounds, evaluation, communication, statistics, lesion-disjoint sensitivity, membership
  inference, post-hoc μ sensitivity, LOCO, figures.
- Run unattended by `scripts/continue_isic.ps1`, 12:30–14:47.

## Post-hoc audit follow-up (2026-12-20)
- Read-only audit done. Step 1: ISIC client-SD claim qualified in FINAL_PROJECT_REPORT §6.2/§6.5 and the checklist.
- Step 2: `python -m src.evaluation.stability` writes `results/stability/` (no training). Tests: 28 pass.
- Step 3: `python -m src.evaluation.stability validation` writes `results/stability/validation_mu/` (246 runs, no training).
- Step 4: `python -m src.evaluation.heterogeneity_association` writes `results/heterogeneity_association/` (no training). Tests: 31 pass.
- Step 5: `python -m src.evaluation.client_uncertainty` writes `results/client_uncertainty/` (inference only). Tests: 34 pass.
- Steps 1-5 of the audit plan are done. FINAL_PROJECT_REPORT.md updated (section 6.8; H1/H2 answers in section 7). Not yet committed. Optional
  retraining (R1/R3) only with user approval.

## Current phase
**Complete.** Results and interpretation: `FINAL_PROJECT_REPORT.md`. Status per requirement:
`FINAL_COMPLETION_CHECKLIST.md`. Tests: 23 passed. Nothing has been pushed or published.

## Next action
None required. Optional future work is listed in FINAL_PROJECT_REPORT.md section 10.

## Blockers
None.

## Failed tasks
None outstanding. All errors were resolved; see `docs/error_log.md`.

## Resume commands
**After a restart, crash or usage limit:** run `powershell -ExecutionPolicy Bypass -File scripts\continue_isic.ps1`. It is
idempotent: it skips completed runs, resumes extraction and refuses to start if another copy is running.
Check first that no `main.py` process is running:
`Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Select ProcessId,CommandLine`
- If features are incomplete, run `.\.venv\Scripts\python.exe -u main.py features --dataset isic *> logs\isic_features.log`.
  It resumes from the `.progress.json` files.
- Then run `.\scripts\run_pipeline.ps1 -Dataset isic`. It skips stages that already passed and completed runs.
