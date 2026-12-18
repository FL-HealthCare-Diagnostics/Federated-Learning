# PROJECT_STATUS

_Last updated: 2026-12-18 (session 2)_

## Current phase
Fed-HeartDisease has completed every phase (0-11). Fed-ISIC2019 has passed Phase 3. Frozen-backbone feature
extraction is running in the background (log: `logs/isic_features.log`). After it finishes, the ISIC phases
4-10 run with the same code.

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
- **Tests:** 19 pass and 1 skips until ISIC features exist (`python -m pytest tests -q`). The smoke pipeline passes.

## In progress (unattended)
- `main.py features --dataset isic` was resumed at 11:00 on 2026-12-18 with 1 DataLoader worker. At 11:31,
  train_clean, test and train_aug_00..02 were complete.
- `scripts/continue_isic.ps1` runs detached (started 11:32). It waits for extraction, then runs:
  1. verify_features
  2. the ISIC smoke pass
  3. the full mandatory stages (heterogeneity, baselines, select_mu, federated, evaluate, communication, compare,
     lesion_sensitivity, figures, privacy)
  4. the optional stages (post-hoc μ sensitivity, LOCO), then refreshes the tables, runs pytest and writes
     `docs/results_tables.md`.

  Progress is logged in `logs/continue_isic.log`, with stage output in `logs/pipeline_isic_continue.log`.

## Pending
- ISIC stages: heterogeneity, baselines, select_mu, federated, loco, sensitivity, evaluate, communication,
  compare, privacy, figures.
- `docs/final_report.md` covering both datasets. Final git commit.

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
