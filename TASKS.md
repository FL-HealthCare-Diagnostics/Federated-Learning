# TASKS

Provisional checklist based on the automation prompt. The phase-by-phase list from
`MASTER_IMPLEMENTATION_PROMPT.md` (Phases 0 to 11) is merged in once that file is available.

## Stage A: Environment and data
- [x] Inspect hardware, OS, Python, disk
- [x] Project structure and git init
- [x] .venv with CPU PyTorch and dependencies
- [x] FLamby clone (edacf54), install, import check
- [x] Heart download script with MD5/SHA-256 and manifest
- [x] Fed-HeartDisease loader validated (740 samples, 4 centres)
- [ ] ISIC 2019 download, verification, extraction
- [ ] ISIC preprocessing (FLamby resize and color constancy) and FL metadata CSV
- [ ] Fed-ISIC2019 loader validated (23,247 images, 6 centres, 8 classes)
- [ ] Dependency lock (`requirements.lock.txt`)

## Stage B: Dataset preparation and validation
- [ ] Client assignment and train/test split checks against FLamby
- [ ] Missing values, duplicates, leakage, unreadable images
- [ ] Dataset statistics (CSV/JSON)

## Stage C: Heterogeneity analysis (measures per spec)
## Stage D: Baselines (local-only per centre, pooled/centralized)
## Stage E: FedAvg, FedProx, other algorithms in the spec, with checkpoint and resume
## Stage F: Experiments (smoke, dev, full configs; seeds per spec)
## Stage G: Evaluation metrics
## Stage H: Figures, tables, reports, final completion report
## Cross-cutting: tests, orchestration script, reproducibility records
