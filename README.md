# Federated Learning for Privacy-Preserving Healthcare Diagnostics

FedAvg vs FedProx on Fed-HeartDisease and Fed-ISIC2019 (FLamby benchmarks). Batch AIML-B07, VVIT.

> **Project planning material.** The original project proposal, which was this repository's earlier README, is in
> [`docs/project_proposal.md`](docs/project_proposal.md). The abstract, reference papers, task documents and
> notebooks are in [`Abstract/`](Abstract/), [`Reference papers/`](Reference%20papers/), [`Tasks/`](Tasks/) and
> [`notebooks/`](notebooks/).

## 1. Overview
This is a single-machine **simulation** of cross-silo federated learning on two public healthcare
benchmarks with real source-centre partitions. It measures client heterogeneity, trains local, pooled,
FedAvg and FedProx models with matched seeds, and evaluates them pooled, client-wise, cross-client and on
unseen clients (leave-one-client-out). It also estimates communication cost and runs a simple
membership-inference test.
It is not a hospital deployment and makes no clinical or formal-privacy claims.

**Headline results** (full configuration, 5 seeds, test set; details and statistics in `FINAL_PROJECT_REPORT.md`):

| | Pooled | FedAvg | FedProx (validation-selected μ) | Local (own client) |
|---|---|---|---|---|
| Heart: pooled-test balanced accuracy | 0.727 ± 0.002 | 0.722 ± 0.017 | 0.722 ± 0.017 (μ = 0.001) | n/a |
| Heart: worst-client balanced accuracy | 0.671 | 0.659 | 0.659 | 0.433 |
| ISIC (frozen backbone): pooled-test balanced accuracy | 0.548 ± 0.007 | 0.487 ± 0.022 | 0.481 ± 0.023 (μ = 1) | n/a |
| ISIC: worst-client balanced accuracy | 0.450 | 0.406 | 0.390 | 0.345 |

FedProx did not improve on FedAvg on either dataset at FLamby's budgets.

## 2. Research objective
How do client data distributions affect performance, and does FedProx give more stable client-wise
performance than FedAvg? The method is in `docs/methodology.md`, and the results and conclusions are in
`FINAL_PROJECT_REPORT.md`.

## 3. Datasets
| Dataset | Clients | Train / test | Task | License |
|---|---|---|---|---|
| Fed-HeartDisease (UCI Heart Disease) | Cleveland, Hungary, Switzerland, Long Beach VA | 486 / 254 | binary | CC BY 4.0 |
| Fed-ISIC2019 (ISIC 2019 + HAM10000 metadata) | BCN, HAM_vidir_molemax, HAM_vidir_modern, HAM_rosendahl, MSK4, HAM_vienna_dias | 18,597 / 4,650 | 8-class | CC BY-NC 4.0 (ISIC); HAM10000 terms |

Partitions and train/test splits are FLamby's official ones (commit `edacf54`).

Acknowledgements:
- **ISIC 2019:** BCN_20000 (Combalia et al., 2019), HAM10000 (Tschandl et al., *Sci. Data* 5, 180161, 2018),
  MSK (Codella et al., 2017).
- **UCI Heart Disease:** Janosi, Steinbrunn, Pfisterer and Detrano (1988).
- **FLamby:** du Terrail et al., NeurIPS 2022 Datasets & Benchmarks.

## 4. Software requirements
- Windows 10/11, Python 3.12, CPU only (no CUDA needed), about 35 GB free disk for data and features.
- `requirements.txt` lists the direct dependencies, and `requirements.lock.txt` is the exact environment.
- Main pins: torch 2.16.0+cpu, albumentations 1.3.1 (needed by FLamby's augmentations), numpy 2.5.5, pandas 3.1.2.

## 5. Folder structure
See `docs/architecture.md`. Key folders: `configs/`, `src/`, `scripts/`, `tests/`, `data/`, `results/`,
`checkpoints/`, `logs/`, `docs/`.

## 6. Installation (PowerShell, repository root)
```powershell
.\scripts\setup_environment.ps1     # .venv, CPU torch, dependencies, FLamby at edacf54 (+ NumPy-2 fix)
```

## 7. Dataset setup
```powershell
.\scripts\download_datasets.ps1     # UCI heart (MD5-verified) and ISIC 2019 (9.8 GB, resumable, CRC-verified)
.\.venv\Scripts\python.exe main.py integrity              # FLamby preprocessing and integrity report
.\.venv\Scripts\python.exe main.py features --dataset isic  # frozen EfficientNet-B0 features (about 2 h on CPU)
```
The HAM10000 images are not needed; FLamby ships the HAM10000 metadata.

## 8. Running experiments
```powershell
.\scripts\smoke_test.ps1            # every stage at a tiny budget (results/_smoke)
.\scripts\run_pipeline.ps1          # tests, then all stages for both datasets (full configuration)
.\scripts\continue_isic.ps1        # unattended, restart-safe ISIC continuation (waits, resumes, skips done runs)
.\.venv\Scripts\python.exe main.py <stage> --dataset heart|isic|both --profile smoke|dev|full
.\.venv\Scripts\python.exe main.py status
.\.venv\Scripts\python.exe -m pytest tests -q
```
Stages, in order: `integrity, features, verify_features, heterogeneity, baselines, select_mu, federated, loco,
sensitivity, evaluate, communication, compare, privacy, lesion_sensitivity, figures`. `features`,
`verify_features` and `lesion_sensitivity` apply to ISIC only.

Generated summaries:
- `python -m src.evaluation.report` writes `docs/results_tables.md`, every table taken from the result files.
- `python -m src.evaluation.checklist` writes `docs/deliverables_check.md`, which checks every required output file. Rerunning a stage skips its completed runs, so an
interrupted pipeline resumes where it stopped.

## 9. Configuration
All hyperparameters live in `configs/heart_config.json` and `configs/isic_config.json`. They are FLamby's
published values; only the FedProx μ is selected by us, on validation data. Profiles: `smoke` (tiny budget),
`dev` (1 seed), `full` (research configuration, 5 seeds). Outputs from the smoke and dev profiles go to
`results/_smoke` and `results/_dev`.

## 10. Results directory
| Path | Content |
|---|---|
| `results/data_integrity_report.json` | Phase 3 validation for both datasets |
| `results/<ds>/heterogeneity_report.csv` | Phase 4: client counts, class distributions, JSD, feature shift |
| `results/<ds>/baseline_results.csv` | Phase 5: pooled, local and cross-client |
| `results/<ds>/mu_range_pilot.json`, `mu_selection.csv`, `fedprox_selected_mu.json` | μ selection (validation) |
| `results/<ds>/fedavg_log.csv`, `fedprox_log.csv` (+ `_extended`) | round-wise logs |
| `results/<ds>/extended_metrics.csv`, `loco_results.csv`, `per_class_metrics.csv` | Phase 7 |
| `results/<ds>/mu_sensitivity_posthoc_test.csv` | post-hoc, descriptive only |
| `results/<ds>/membership_inference*.csv` | Phase 10 |
| `results/isic2019/feature_integrity_report.json` | verification of every cached ISIC feature file and of the validation split |
| `results/isic2019/lesion_disjoint_sensitivity.csv` | the same models re-scored on test images whose lesion is not in training |
| `results/comparison/*.csv`, `statistical_analysis.txt` | Phases 7-9 across datasets |
| `results/figures/*.png` | all figures |
| `results/<ds>/runs/*.json` | one record per experiment (config, environment, timing, metrics, checkpoint) |

## 11. Limitations (details in `FINAL_PROJECT_REPORT.md`)
- Simulated FL on one CPU; centres are benchmark partitions, not live hospitals.
- ISIC uses a frozen ImageNet backbone (linear probe), because full fine-tuning measured about 43 h per FL
  run on this CPU. Its results are not comparable to FLamby's fine-tuned numbers.
- The augmentation pool is fixed at 10 views per image.
- Hyperparameters are FLamby's, and FLamby's round budget leaves Heart unconverged. An extended-rounds
  secondary analysis is included.
- Five seeds give low statistical power.
- Benchmark properties that are kept as they are: lesion overlap between ISIC train and test (2,302 lesions,
  3,066 test images; examined in a lesion-disjoint sensitivity analysis), an all-positive
  Switzerland training set, and zeros coding missing cholesterol.
- Membership inference is a single weak attack. Federated learning here provides no formal privacy guarantee.

## 12. Reproducibility
Fixed seeds, seeded loaders, deterministic algorithms, the FLamby commit pin, an exact package lock, per-run
JSON records with environment snapshots, and data manifests with SHA-256 hashes. Identical results are
expected on the same software stack, but not guaranteed across hardware or library versions.
