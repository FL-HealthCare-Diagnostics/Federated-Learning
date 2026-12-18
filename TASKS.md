# TASKS: checklist mapped to MASTER_IMPLEMENTATION_PROMPT.md phases

Legend: [x] done and verified, [~] in progress, [ ] pending. H = Fed-HeartDisease, I = Fed-ISIC2019.

## Phase 0: Environment and dataset inspection
- [x] Python, OS, CPU, RAM, disk checked (i5-1335U, 7.7 GB, CPU only)
- [x] Old dataset paths checked (absent), so data downloaded fresh from official sources
- [x] Installation approach chosen: venv rather than Conda; FLamby installed `--no-deps` with pinned compatible versions

## Phase 1: Project folders
- [x] Structure following the spec (src/common, heart_disease, isic2019, evaluation, visualization; results/*; configs JSON; main.py)
- [x] git repository, .gitignore (no data, venv, checkpoints or credentials)

## Phase 2: Environment
- [x] CPU PyTorch check (CUDA False, as expected)
- [x] Core imports; FLamby API inspected; Windows-compatible fixes recorded (docs/flamby_modifications.md)

## Phase 3: Data integrity and preprocessing
- [x] H: records, features, target, missing values, duplicates, dtypes, class distribution, centres, split, scaling
- [x] H: training-only per-client standardisation (matches FLamby exactly)
- [x] I: image count, ground truth, IDs, missing or duplicate IDs, corrupted images, labels, classes, centre metadata, split, dimensions, extensions
- [x] I: FLamby resize and colour constancy; train augmentation; no test augmentation
- [x] results/data_integrity_report.json (both passed)

## Phase 4: Heterogeneity
- [x] H: label JSD, feature SMD and MMD; heterogeneity_report.csv; heart_heterogeneity.png
- [x] I: label JSD, embedding MMD (noise floor 0.0005); heterogeneity_report.csv; isic_heterogeneity.png

## Phase 5: Baselines
- [x] H: pooled, local, cross-client (5 seeds); baseline_results.csv
- [x] I: frozen EfficientNet-B0 features (12 files, verified: feature_integrity_report.json); pooled, local, cross-client (5 seeds)

## Phase 6: FedAvg and FedProx
- [x] FLamby strategies driven round by round; tests (weighted aggregation, μ=0 equals FedAvg, prox norm, determinism)
- [x] Pilot, then μ range from the training-only pilot, then validation μ selection (boundary rule)
- [x] H: fedavg_log.csv, fedprox_log.csv (5 seeds) and extended-rounds secondary analysis
- [x] I: lesion-grouped validation split; μ = 1 selected; fedavg_log.csv, fedprox_log.csv (5 seeds); extended 50 rounds

## Phase 7: Evaluation
- [x] H: extended metrics, client-wise, worst-client, cross-client, LOCO, confusion matrices, ECE
- [x] I: the same, plus per-class metrics; lesion-disjoint sensitivity analysis
- [x] I: LOCO (μ re-selected per held-out centre, 5 seeds)

## Phase 8: Communication and convergence
- [x] H: communication_cost.csv, convergence_log.csv, heart_convergence.png
- [x] I: the same; client_wise_comparison.png covering both datasets

## Phase 9: Final comparison and statistics
- [x] H: final_comparison.csv, statistical_analysis.txt (paired t, Wilcoxon, CI, power caveats)
- [x] I: the same

## Phase 10: Optional privacy experiment
- [x] H: loss-threshold membership inference
- [x] I: the same
- [x] Post-hoc μ sensitivity on test, descriptive only (both datasets)

## Phase 11: Documentation
- [x] README, docs/methodology.md, docs/architecture.md, docs/error_log.md, docs/flamby_modifications.md
- [x] FINAL_PROJECT_REPORT.md and FINAL_COMPLETION_CHECKLIST.md
- [x] docs/results_tables.md (generated) and docs/deliverables_check.md (generated)
- [x] Automation scripts (setup, download, smoke, pipeline) and resumable orchestrator
