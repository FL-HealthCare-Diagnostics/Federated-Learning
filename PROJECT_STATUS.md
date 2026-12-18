# PROJECT_STATUS

_Last updated: 2026-12-18_

## Current phase
Stage A, environment and data acquisition. Everything that does not depend on the methodology is done or in progress.

## BLOCKER: master specification missing
`MASTER_IMPLEMENTATION_PROMPT.md` was not found in the workspace or anywhere on C:\Users\myagn or D:\.
It defines Phases 0 to 11, the models, the algorithms beyond FedAvg and FedProx, the hyperparameters, the seeds,
the heterogeneity measures and the deliverables. Work that depends on it (Stage C onward) is on hold until the
user supplies the file or approves a fallback protocol.

## Completed (verified)
- Workspace structure created and `git init` run.
- `.venv`: Python 3.12.4, torch 2.16.0+cpu, torchvision, numpy 2.5.5, pandas, scikit-learn, scipy, matplotlib, seaborn,
  albumentations, efficientnet-pytorch and pytest. All imports pass.
- FLamby cloned at commit edacf54 and installed `--no-deps -e`. One NumPy-2 fix is logged in `docs/flamby_modifications.md`.
- Fed-HeartDisease: 4 UCI files downloaded, all MD5s match FLamby's published hashes, manifest written.
  The FLamby loader reports 740 samples. Train per centre: [199, 172, 30, 85]. Test per centre: [104, 89, 16, 45].

## In progress
- ISIC 2019 download and extraction (9.77 GB zip, resumable). Log: `logs/download_isic2019.log`.

## Pending
- ISIC preprocessing (FLamby color constancy and resize), building `ISIC_2019_Training_Metadata_FL.csv`, loader validation (expect 23,247 images over 6 centres).
- Stages B to H, once the spec is available.

## Environment differences from the specification
- RAM is 7.7 GB, not 16 GB. CPU is an i5-1335U, not an i5-1135G7.
- Old dataset folders under C:\Users\venki\... do not exist, so all data was downloaded fresh.

## Failed tasks
None.

## Next action and resume command
If the ISIC download was interrupted, rerun it. It resumes from the `.part` file:
`.\.venv\Scripts\python.exe -u scripts\download_isic2019.py *> logs\download_isic2019.log`
