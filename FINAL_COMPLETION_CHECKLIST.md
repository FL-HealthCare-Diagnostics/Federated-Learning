# Final completion checklist

Status key:
- **Done (full):** executed in the full research configuration; outputs verified.
- **Done (smoke):** exercised only at a tiny budget.
- **Partial:** started but not finished.
- **Not done:** not executed.

Automatically generated file check: `docs/deliverables_check.md` (`python -m src.evaluation.checklist`).

## A. Specification phases (MASTER_IMPLEMENTATION_PROMPT.md)
| Phase | Item | Heart | ISIC | Evidence |
|---|---|---|---|---|
| 0 | Environment report, installation approach | Done | Done | `docs/architecture.md` |
| 1 | Project structure, configs, .gitignore, main.py | Done | Done | repository; per-dataset baseline and federated modules replaced by shared ones (see report section 9) |
| 2 | CPU PyTorch, FLamby imports, compatibility fixes | Done | Done | `docs/flamby_modifications.md` |
| 3 | Data integrity and official partitions | Done (full) | Done (full) | `results/data_integrity_report.json` |
| 3 | ISIC feature-file verification | n/a | Done (full) | `results/isic2019/feature_integrity_report.json` |
| 4 | Label heterogeneity (JSD), feature heterogeneity | Done (full) | Done (full) | `results/<ds>/heterogeneity_report.csv`, `*_heterogeneity.png` |
| 5 | Pooled and local baselines, cross-client | Done (full, 5 seeds) | Done (full, 5 seeds) | `results/<ds>/baseline_results.csv` |
| 6 | FedProx μ selected on validation only | Done (μ = 0.001) | Done (μ = 1) | `mu_selection.csv`, `fedprox_selected_mu.json` |
| 6 | FedAvg, FedProx at FLamby budget | Done (full, 5 seeds) | Done (full, 5 seeds) | `fedavg_log.csv`, `fedprox_log.csv` |
| 6 | Extended rounds (pre-specified secondary) | Done (100 rounds) | Done (50 rounds) | `*_extended_log.csv` |
| 7 | Global, client-wise, worst-client metrics | Done | Done | `extended_metrics.csv`, `comparison/client_wise_comparison.csv`, `worst_client_results.csv` |
| 7 | Per-class metrics | n/a (binary) | Done | `results/isic2019/per_class_metrics.csv` |
| 7 | Confusion matrices | Done | Done | `results/figures/*_confusion_matrices.png` |
| 7 | Unseen client (LOCO), optional | Done (full) | Done (full; μ re-selected per held-out centre) | `results/<ds>/loco_results.csv` |
| 8 | Communication cost (estimated), convergence | Done | Done | `comparison/communication_cost.csv`, `convergence_log.csv`, `*_convergence.png` |
| 9 | Final comparison, paired statistics | Done | Done | `comparison/final_comparison.csv`, `statistical_analysis.txt`, `statistical_tests.csv` |
| 10 | Membership inference, optional | Done | Done | `results/<ds>/membership_inference*.csv` |
| 11 | README (12 sections), final report, figures | Done | Done | `README.md`, `FINAL_PROJECT_REPORT.md`, `results/figures/` |

## B. Requirements of the continuation request (2026-12-18)
| # | Requirement | Status | Evidence or note |
|---|---|---|---|
| 1 | One DataLoader worker; monitor RAM | Done | `configs/isic_config.json` (`num_workers: 1`); RAM logged at every stage and run (`logs/pipeline_isic_continue.log`) |
| 2 | Preserve completed features; resume from checkpoints | Done | Extraction resumed at row 12,832 of `train_aug_00`; `continue_isic.ps1` resumes extraction and skips completed runs |
| 3 | Verify integrity, dimensions, labels, IDs, client assignment of every feature file | Done, passed | `feature_integrity_report.json`: 12 files complete, finite, 1280-d; indexes match FLamby row for row; spot recomputation difference 0.0 |
| 4 | Augmented training features never used as test features | Done | Test features come only from `test.npy`; no augmented row equals a test row (0 for all 10 views) |
| 5 | All augmented views of an image stay in one partition | Done | Views are addressed by the image's row index; validation split is row- and lesion-disjoint for all 6 clients |
| 6 | ISIC heterogeneity, local, centralized, FedAvg, FedProx | Done (full) | Report sections 4 and 6.2 |
| 7 | Matched seeds, initialization, participation, budgets | Done | Same seed means same initial weights and loader seeds; full participation; FLamby budgets; tests in `tests/test_federated.py` |
| 8 | μ selected only on validation data | Done | Lesion-grouped validation split; test never used; post-hoc test sensitivity labelled descriptive |
| 9 | Global, client-wise, worst-client, per-class evaluation | Done | Report section 6 |
| 10 | Convergence, communication cost, statistics | Done | Report sections 6.6 and 6.2; `statistical_analysis.txt` |
| 11 | Document lesion overlap; lesion-disjoint sensitivity analysis | Done | Report sections 3 and 6.3; `lesion_disjoint_sensitivity.csv`; retraining on a lesion-disjoint split not done (it would replace the official partition) |
| 12 | Switzerland single-class training set; undefined metrics | Done | Report section 3; NaN for undefined AUC; worst-client AUC excludes clients where it is undefined |
| 13 | Frozen-backbone results kept distinct from fine-tuning | Done | Report section 5; fine-tuning only piloted for timing (28.9 s per step), never trained; communication table marks the full model as hypothetical |
| 14 | Optional privacy and unseen-client experiments | Done (full) | Report sections 6.1, 6.4, 6.7 |
| 15 | All mandatory CSV, JSON, figures, confusion matrices, tables | Done | `docs/deliverables_check.md` |
| 16 | Verify deliverables against the specification | Done | `src/evaluation/checklist.py` |
| 17 | Test suite; fix remaining errors | Done | 23 passed (`logs/continue_isic.log`); all errors resolved or documented in `docs/error_log.md` |
| 18 | FINAL_PROJECT_REPORT.md and FINAL_COMPLETION_CHECKLIST.md | Done | these files |
| 19 | Update PROJECT_STATUS.md, TASKS.md, README.md | Done | |
| 20 | Commit to the local git repository | Done | Not pushed; nothing published without approval |

## C. Completion state
- Every ISIC stage, smoke and full, finished at 14:47 on 2026-12-18 (`logs/continue_isic.log`). Heart was finished
  earlier.
- `pytest`: 23 passed.
- `docs/deliverables_check.md`: no required file missing.
- Known issue, explained and documented: the ISIC post-hoc sensitivity runs differ from the primary runs, because
  evaluation frequency changes the dropout RNG stream (`docs/error_log.md`). Pairing within each analysis is
  unaffected.
  - Pooled-test balanced accuracy differs by 0.003–0.007.
  - For FedAvg, client SD and worst-client balanced accuracy differ by about 0.017 (5-seed means). This is larger than the primary
    FedProx-vs-FedAvg client-SD difference (+0.0125), which is therefore reported as not robust (audit of
    2026-12-20; FINAL_PROJECT_REPORT §6.2 and §6.5).

## D. Not done, or done only partially (by design or because of hardware)
- **Full EfficientNet-B0 fine-tuning (ISIC).** Infeasible on this CPU: 28.9 s per step, about 43 h per FL run.
  Replaced by the frozen-backbone method that the specification allows.
- **Training on a lesion-disjoint ISIC split.** Not done, because it would replace the official benchmark
  partition. Only evaluation-side re-scoring was done.
- **Fresh per-step image augmentation.** Replaced by a fixed pool of 10 augmented views per training image.
- **Stronger privacy attacks and differential privacy.** Out of scope. No formal privacy claim is made.
- **Smoke-profile results** (`results/_smoke`) are tests of the code only and are never reported as results.
