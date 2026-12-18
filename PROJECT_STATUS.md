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

## In progress: paused
- At 10:54 on 2026-12-18, The assistant session stopped `main.py features --dataset isic` because the system was critically
  low on memory. The process itself was not at fault.
  - Done: train_clean (18,597) and test (4,650).
  - train_aug_00: 12,832 of 18,597 rows, resumable from that row.
  - train_aug_01..09: not started.
- Awaiting the user's go-ahead to resume. Option to lower memory: set `"num_workers": 1` in configs/isic_config.json
  (features). It does not change the features, because augmentation is seeded per image.

## Pending
- ISIC stages: heterogeneity, baselines, select_mu, federated, loco, sensitivity, evaluate, communication,
  compare, privacy, figures.
- `docs/final_report.md` covering both datasets. Final git commit.

## Blockers
- ISIC feature extraction is paused after a low-memory stop. The user's decision is needed before restarting.

## Failed tasks
None outstanding. All errors were resolved; see `docs/error_log.md`.

## Resume commands
Check first that no `main.py` process is running:
`Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Select ProcessId,CommandLine`
- If features are incomplete, run `.\.venv\Scripts\python.exe -u main.py features --dataset isic *> logs\isic_features.log`.
  It resumes from the `.progress.json` files.
- Then run `.\scripts\run_pipeline.ps1 -Dataset isic`. It skips stages that already passed and completed runs.
