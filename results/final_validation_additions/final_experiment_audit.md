# Final experimental audit (Phase 3 validation)

Date: 2026-12-20. Scope: read-only audit of the completed **full-profile** experiments, against
`MASTER_IMPLEMENTATION_PROMPT.md`.
- **Nothing existing was changed:** no source, config, checkpoint, dataset or result file was modified, and no model
  was trained.
- **What is new:** this folder, `results/final_validation_additions/`.
- **Supporting documents:**
  - `fedprox_heart_validation.md`
  - `ece_statistical_revalidation.md`
  - `communication_cost_analysis.md`
  - `reproducibility_audit.md`
  - `literature_comparison.csv`
  - `final_completion_summary.md`

## 1. Inventory of existing artefacts (as found)

| Area | Location | Contents |
|---|---|---|
| Run records | `results/heart_disease/runs/` (265), `results/isic2019/runs/` (301) | One JSON per run: config, seed, versions, times, metrics, checkpoint path. All `completed`, all `full`. |
| Checkpoints | `checkpoints/heart_disease/` (45), `checkpoints/isic2019/` (55) | Primary, extended, local and pooled models |
| Per-dataset tables | `results/{heart_disease,isic2019}/` | Baselines, FedAvg/FedProx logs (primary and extended), extended metrics, heterogeneity, LOCO, μ pilot / selection / LOCO selection, post-hoc μ sensitivity, membership inference. ISIC also has per-class metrics, feature integrity and lesion-disjoint sensitivity. |
| Cross-dataset comparison | `results/comparison/` | `final_comparison.csv`, `statistical_tests.csv`, `statistical_analysis.txt`, `client_wise_comparison.csv`, `worst_client_results.csv`, `convergence_log.csv`, `communication_cost.csv` |
| Post-hoc audit analyses | `results/stability/`, `results/heterogeneity_association/`, `results/client_uncertainty/` | Stability (test and validation), JSD–gain association, bootstrap CIs, saved test predictions |
| Integrity | `results/data_integrity_report.json`, `results/isic2019/feature_integrity_report.json` | Split, duplicate and lesion checks |
| Figures | `results/figures/` (19 PNG) | Convergence, confusion matrices, heterogeneity, cross-client heatmaps, LOCO, μ sensitivity, per-class recall |
| Smoke outputs | `results/_smoke/` | Smoke profile only. Kept apart, never reported as full. |
| Data | `data/raw/{heart,isic2019,ham10000}`, `data/processed/isic2019` (cached features), `data/partitions/` | Validation splits and centre names |
| Docs | `FINAL_PROJECT_REPORT.md`, `FINAL_COMPLETION_CHECKLIST.md`, `README.md`, `docs/` (methodology, architecture, results tables, FLamby modifications, error log, deliverables check), `results/ALL_RESULTS.txt` | |
| Code and tests | `src/`, `scripts/`, `main.py`, `tests/` (8 test modules) | |

## 2. Requirement table

| Research requirement | Existing evidence | Status | Additional work required |
|---|---|---|---|
| Both datasets, official FLamby partitions | Integrity reports; split indices match FLamby row-wise | Complete | None |
| Data integrity and preprocessing | `data_integrity_report.json`, `feature_integrity_report.json`, `docs/methodology.md` §2 | Complete | None. Benchmark caveats (lesion overlap, duplicates) are documented. |
| Label and feature heterogeneity | `heterogeneity_report.*`, `feature_smd_by_client.csv`, `results/heterogeneity_association/` | Complete | None |
| Local baseline | 20 / 30 local records, own client only; cross-client evaluation in the records | Complete | None |
| Centralized pooled baseline | 5 + 5 pooled records, `baseline_results.csv` | **Complete but needs validation** | Heart pooled preprocessing differs from FLamby's pooled mode and is undocumented (F3). Documentation needed; an optional supplementary run needs your approval. |
| FedAvg | Primary and extended records and logs; matches FLamby's benchmark within one FLamby SD on Heart | Complete | None |
| FedProx with validation-only μ selection | `mu_range_pilot.json`, `mu_selection.csv`, `fedprox_selected_mu.json`, LOCO re-selection | Complete (validated in this phase) | None. Heart FedProx = FedAvg is genuine (F1). |
| Fair comparison (same seeds, budget, initial model) | Round-0 losses identical; hyperparameters match the config in all 566 records | Complete | None |
| Heart metrics (acc, prec, rec, F1, bAcc, AUC, CM, ECE) | Fields in every record; `extended_metrics.csv`; confusion-matrix figure | Complete | None |
| ISIC metrics (incl. macro F1, macro OvR AUC, per-class) | `extended_metrics.csv`, `per_class_metrics.csv`, per-class recall figure | Complete | None |
| Client-wise and worst-client evaluation | `client_wise_comparison.csv`, `worst_client_results.csv`, bootstrap CIs | Complete | None |
| Unseen-client generalization (LOCO) | `loco_results.csv`, 60 / 90 LOCO records, μ re-selected per held-out client | Complete | None (exclusion verified) |
| Communication cost | `communication_cost.csv` (per run, up + down) | Complete | Upload/download split, LOCO, selection and totals added here (theoretical) |
| Convergence | `convergence_log.csv`, convergence figures, `results/stability/` | Complete | None |
| Statistical testing (paired, 5 seeds) | `statistical_tests.csv`, `statistical_analysis.txt` | **Complete but needs validation**, now validated | Numbers correct. Display and wording fixes suggested (F2), not applied. |
| Optional privacy experiment | `membership_inference*.csv` | Complete (optional) | None |
| Reproducibility metadata | Run records, seeds, versions | Complete | Thread-count recording artefact (F4), documentation only |
| Comparison with the literature | none before this phase | Missing, now **added** | `literature_comparison.csv`, `flamby_benchmark_comparison.csv` |
| Final report and documentation | `FINAL_PROJECT_REPORT.md`, docs, figures | Complete | Wording corrections for F2 and F3 await approval |
| Frontend | none | Not applicable to this phase | Waits for your approval |

## 3. Findings

**F1: Heart FedProx = FedAvg (validated, no defect).**
- The proximal term is present, gradients flow, the reference copy stays fixed and μ = 0.001 was really used.
- The weights differ by about 1e-5, with 0 prediction flips.
- The validation data could not tell μ ≤ 0.1 apart from FedAvg. The selection therefore went to the lowest μ the
  boundary rule allows.
- FLamby's own benchmark has FedProx (μ = 0.01) identical to FedAvg in all 25 Heart entries.
- See `fedprox_heart_validation.md`.

**F2: Heart ECE "diff 0.0000, CI [0,0], t = 7.213, p = 0.0020" (statistics correct, presentation misleading).**
- The real difference is +2.53e-6, positive in all 5 seeds, with CI [1.56e-6, 3.51e-6].
- Exact Wilcoxon gives p = 0.0625, the minimum attainable at n = 5.
- The report sentence "counted as zero" does not apply to ECE, and the extended-run note "all paired differences are
  zero" means |d| < 1e-6.
- See `ece_statistical_revalidation.md`.

**F3: Heart pooled baseline uses per-client standardisation, not FLamby's pooled statistics (undocumented deviation).**
- **What the project does:** `src/heart_disease/data_loader.build_task` standardises each client with its own training
  statistics for every method, including pooled training. The methodology says this, and it matches FLamby's
  per-client datasets exactly.
- **What FLamby does:** `FedHeartDisease(pooled=True)` standardises with pooled-training statistics.
- **Effect on the comparison with FLamby:**
  - Pooled-test accuracy (FLamby metric) is 0.7276 ± 0.0018 here, against 0.7953 ± 0.0028 in FLamby's benchmark.
  - FLamby's pooled model is scored on per-client tests normalised differently from its training data. Its "Pooled
    Test" (0.795) is therefore higher than every one of its own per-client scores (at most 0.783).
- **Effect inside this project:** the comparisons inside the project are internally fair, because every method sees
  identical inputs. But the Heart "pooled" reference is not FLamby's pooled protocol, and the documentation does not
  say so.
- **Options, none applied:**
  - (a) Document the deviation in `docs/methodology.md` and `docs/flamby_modifications.md`. This is recommended.
  - (b) Additionally, run a clearly labelled supplementary Heart pooled baseline with FLamby's pooled normalisation:
    5 seeds, a few minutes on CPU, new files only. This is training, so it needs your approval.
- ISIC is not affected, because its features do not depend on per-client statistics.
- **Follow-up (approved and done 2026-12-20):**
  - Option (a) was applied to `docs/methodology.md` and `docs/flamby_modifications.md`.
  - Option (b) was run: see `supplementary_heart_pooled_flamby_norm/README.md`. With FLamby's pooled normalisation, the
    pooled-test accuracy is 0.7961 ± 0.0033, against FLamby's 0.7953 ± 0.0028, so the gap is explained.

**F4: Thread-count recording artefact (minor).**
- 9 of 566 records say 10 threads. They are the first run in each process: the value is captured before `set_seed()`
  sets 8.
- Training used 8 threads, so the results are unaffected.
- See `reproducibility_audit.md` §13.

**F5: ISIC frozen backbone versus FLamby's full fine-tuning (documented choice, limits comparability).**
- **Pooled:** this project's balanced accuracy is 0.548 ± 0.007, against FLamby's 0.762 ± 0.010.
- **FedAvg:** 0.487 ± 0.022 here, against 0.534 ± 0.114 in FLamby, so within half a FLamby seed SD.
- **FedProx:** 0.481 ± 0.023 here, against 0.544 ± 0.066 in FLamby (FLamby μ = 0.001).
- **Interpretation:** the frozen backbone lowers the centralized and local references more than the federated ones.
  So FL-versus-pooled gaps on ISIC are smaller than they would be with full fine-tuning. This is already stated as a
  limitation of the frozen backbone; this audit adds the numbers.

**F6: Incomplete metadata in the post-hoc sensitivity records (minor).**
- The 70 `sens_*` records store no `train_clients`, `round_log` or `checkpoint`.
- Their training clients (all clients) can be inferred from `per_client`.
- Documentation only.

**F7: Literature comparison was missing; now added.**
- The FLamby benchmark CSVs shipped at the pinned commit are directly comparable for Heart FedAvg and partially
  comparable elsewhere (`flamby_benchmark_comparison.csv`, `literature_comparison.csv`).
- The team's reference papers use other modalities and simulated partitions. They give context only.

## 4. Comparison with FLamby's own benchmark (FLamby's metric definitions, 5 seeds each)

The source is `flamby_benchmark_comparison.csv`; the FLamby values come from
`third_party/FLamby/flamby/results/results_benchmark_fed_*/*.csv`.
- Heart uses accuracy at the 0.5 threshold.
- ISIC uses balanced accuracy.

| Dataset | Method (FLamby / this project) | FLamby pooled test | This project | Difference | Comparability |
|---|---|---|---|---|---|
| Heart | FedAvg100 / fedavg | 0.7480 ± 0.0268 | 0.7213 ± 0.0168 | −0.027 | Direct |
| Heart | FedProx100 (μ = 0.01) / fedprox (μ = 0.001) | 0.7480 ± 0.0268 | 0.7213 ± 0.0168 | −0.027 | Partial (μ differs; both equal FedAvg) |
| Heart | Pooled Training / pooled | 0.7953 ± 0.0028 | 0.7276 ± 0.0018 | −0.068 | Partial (F3) |
| ISIC | FedAvg100 / fedavg | 0.5339 ± 0.1140 | 0.4874 ± 0.0223 | −0.046 | Partial (F5) |
| ISIC | FedProx100 (μ = 0.001) / fedprox (μ = 1) | 0.5442 ± 0.0657 | 0.4809 ± 0.0233 | −0.063 | Partial (F5, μ differs) |
| ISIC | Pooled Training / pooled | 0.7622 ± 0.0102 | 0.5484 ± 0.0069 | −0.214 | Partial (F5) |

The per-client rows, including local models on their own test sets, are in `flamby_benchmark_comparison.csv`. On Heart
the per-client FL differences are within ±0.03. Local Switzerland is +0.09, which on 16 test cases is about 1.4 cases.

## 5. Questionable results: final status

| Result | Status after this audit |
|---|---|
| Heart FedProx identical to FedAvg | Genuine, not a bug (F1) |
| Heart ECE t-test vs "0.0000" | Correct statistics; display and wording issue (F2) |
| Heart pooled below FLamby's pooled | Explained by different pooled standardisation (F3) |
| ISIC pooled / local far below FLamby | Explained by the frozen backbone, which is documented (F5) |
| Five-seed aggregates, worst-client values, checkpoints | Re-verified (`reproducibility_audit.md` §8, §11) |
