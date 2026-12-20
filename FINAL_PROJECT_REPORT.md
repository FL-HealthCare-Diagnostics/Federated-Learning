# Final project report: Federated Learning for Privacy-Preserving Healthcare Diagnostics

Batch AIML-B07, VVIT. Report date: 2026-12-18. Updated 2026-12-20: post-hoc audit analyses, section 6.8.

**Sources.** Every number here comes from a file in `results/`, written by a real run of this repository's
pipeline in the **full** profile. Smoke-profile outputs (`results/_smoke/`) were used only to test the code and are
not reported. Complete tables are generated mechanically from the result files in `docs/results_tables.md`
(`python -m src.evaluation.report`). Statistical output is verbatim in `results/comparison/statistical_analysis.txt`.
Values are mean ± SD over 5 training seeds unless stated otherwise.

**Scope.** This is a simulation of federated learning on one Windows laptop (Intel i5-1335U, 7.7 GB RAM, CPU only),
using the real centre partitions of the FLamby benchmark. It is not a deployment across hospitals. The FL setup
exchanges model updates instead of raw data, but it is not differential privacy and gives no formal privacy
guarantee. No result here is a clinical claim.

---

## 1. Research question
How do FedAvg and FedProx compare with local-only training and with centralized (pooled) training when clients'
data are non-IID? The comparison uses two FLamby datasets with natural centre partitions:
- **Fed-HeartDisease:** tabular, binary, 4 hospitals.
- **Fed-ISIC2019:** dermoscopy images, 8 classes, 6 acquisition centres.

Performance is measured globally (pooled test set), per client, and for the worst client. The comparison also
covers communication cost and convergence.

The client-level part of the question is how client data differences affect cross-client variance, worst-client
accuracy and per-client stability across rounds, and whether FedProx gives more stable client-wise performance
than FedAvg. It comes with two hypotheses:
- **H1:** greater client heterogeneity may be associated with larger client-wise performance variation.
- **H2:** FedProx may give more stable client-wise performance than FedAvg in some heterogeneous settings.

Section 6.8 addresses them with post-hoc analyses of the existing outputs. No additional training was run for
them.

## 2. What was done
| Component | Status | Profile |
|---|---|---|
| Environment, FLamby (commit `edacf54`), data download and verification | Done | — |
| Phase 3 data integrity, both datasets: official partitions reproduced exactly | Done | full |
| ISIC frozen-backbone feature extraction: clean, test and 10 augmented views; verified | Done | full |
| Phase 4 label heterogeneity (JSD) and feature heterogeneity (SMD for Heart; embedding MMD² for ISIC) | Done | full |
| Phase 5 centralized (pooled) and local-only baselines, plus cross-client evaluation | Done, 5 seeds | full |
| FedProx μ selection on validation data only | Done, 3 selection seeds | full |
| Phase 6 FedAvg and FedProx at FLamby's budget (primary analysis) | Done, 5 seeds | full |
| Extended-rounds secondary analysis (Heart 100, ISIC 50 rounds), pre-specified | Done, 5 seeds | full |
| Phase 7 global, client-wise, worst-client, per-class (ISIC) evaluation; confusion matrices | Done | full |
| Phase 7 unseen-client evaluation (leave-one-client-out), optional | Done, 5 seeds per held-out client | full |
| Phase 8 communication cost (estimated) and convergence | Done | full |
| Phase 9 paired statistical comparisons | Done | full |
| Phase 10 membership-inference evaluation (optional) | Done | full |
| ISIC lesion-disjoint sensitivity analysis | Done | full |
| Post-hoc μ sensitivity on test data (descriptive only) | Done | full |
| Tests (`pytest`), smoke pipeline for both datasets | Pass | smoke |
| Post-hoc client stability, pairwise JSD, heterogeneity association, per-client CIs (no training; section 6.8) | Done | full |

## 3. Data (Phase 3)
Both datasets use the official FLamby partitions without change.

| | Fed-HeartDisease | Fed-ISIC2019 |
|---|---|---|
| Clients | Cleveland, Hungary, Switzerland, LongBeachVA | BCN, HAM_vidir_molemax, HAM_vidir_modern, HAM_rosendahl, MSK4, HAM_vienna_dias |
| Train per client | 199, 172, 30, 85 | 9930, 3163, 2691, 1807, 655, 351 |
| Test per client | 104, 89, 16, 45 | 2483, 791, 672, 452, 164, 88 |
| Check | matches FLamby reference; features identical to FLamby's (max abs diff 0.0) | 23,247 images mapped one-to-one to centres; matches reference |

Data issues found and **kept**, to preserve the benchmark:
- **Switzerland (Heart) has only positive cases in training** (30 of 30). Its test set has 1 negative and 15 positives.
  - A Switzerland-only model cannot learn a decision boundary: its own-client balanced accuracy is 0.433 ± 0.062.
  - Switzerland's test ROC-AUC rests on one negative case and is very unstable.
  - Undefined metrics are recorded as NaN, never 0. Worst-client ROC-AUC excludes clients where AUC is undefined,
    and says so.
- **chol = 0 (a missing-value code):** all Switzerland records and 33 LongBeachVA records.
- **ISIC lesion overlap:** 2,302 lesion IDs have images in both train and test, covering 3,066 of 4,650 test
  images. This is possible evaluation leakage; see section 6.3. There are also 98 byte-identical image files; 17
  unaugmented training feature vectors are identical to a test vector because of them. **No augmented
  training feature equals any test feature** (`results/isic2019/feature_integrity_report.json`).

## 4. Heterogeneity (Phase 4, training data only)
Label JSD is measured against the pooled training distribution (log base 2, range 0 to 1, not a percentage).
Feature-shift statistics are specific to each dataset and are not comparable across datasets.

**Heart**
| Client | JSD vs pooled | mean \|SMD\| (13 features) |
|---|---|---|
| Cleveland | 0.0027 | 0.213 |
| Hungary | 0.0145 | 0.228 |
| Switzerland | 0.2968 | 0.561 (max 2.35, chol) |
| LongBeachVA | 0.0535 | 0.452 |

**ISIC.** Feature shift is the MMD² of frozen EfficientNet-B0 embeddings against the pooled data. The noise floor
(MMD² between two random pooled halves) is 0.0005.
| Client | JSD vs pooled | MMD² vs pooled | Classes absent |
|---|---|---|---|
| BCN | 0.0215 | 0.0106 | 0 |
| HAM_vidir_molemax (94 % NV) | 0.2422 | 0.0419 | 2 |
| HAM_vidir_modern | 0.0310 | 0.0150 | 0 |
| HAM_rosendahl | 0.0378 | 0.0368 | 0 |
| MSK4 (MEL/NV/BKL only) | 0.1328 | 0.0759 | 5 |
| HAM_vienna_dias | 0.1276 | 0.0415 | 2 |

Figures: `results/figures/heart_heterogeneity.png`, `heart_feature_smd_heatmap.png`, `isic_heterogeneity.png`.

## 5. Methods
- **Models.**
  - Heart: FLamby's logistic regression (14 parameters).
  - ISIC: FLamby's Baseline (EfficientNet-B0 with an 8-class head), with the **ImageNet backbone frozen**.
    Only the head is trained (Dropout 0.2 + Linear 1280→8, 10,248 parameters), on features cached once per image.
    Training images use 10 pre-computed augmented views, one drawn at random per access; test images use
    FLamby's deterministic test transform.
  - Full fine-tuning was piloted and measured at **28.9 s per batch-64 step on this CPU**, about 43 h for one FL
    run. All ISIC numbers are therefore **frozen-backbone results**. They are not comparable with FLamby's
    published fine-tuned numbers.
- **Hyperparameters** are FLamby's benchmark values, not tuned here.
  - Pooled training: Heart Adam lr 1e-3, batch 4, 50 epochs. ISIC Adam lr 5e-4, batch 64, 20 epochs.
  - FL: SGD, 100 local updates per round, all clients every round. Heart lr 1e-3, 15 rounds. ISIC lr 1e-2, 9 rounds.
  - Local-only baselines use the pooled settings on one client's data.
- **Matching.**
  - Each seed's runs share the same initial weights, client data-loader seeds and augmentation-view draws,
    across Pooled, Local, FedAvg and FedProx.
  - Aggregation is FLamby's sample-size-weighted FedAvg, with full participation.
- **FedProx μ selection (validation data only).**
  - 20 % of each client's training set is held out for validation. The ISIC split is grouped by lesion, so no
    lesion and none of its augmented views appear on both sides.
  - A training-data pilot sets the range of the μ grid, capped at μ ≤ 1/lr for SGD stability.
  - The criterion is mean client validation balanced accuracy over 3 selection seeds, with ties going to the
    smaller μ. If the best μ is on the grid edge, the grid extends by one decade (at most 3 times).
  - **Test data was never used for selection.**
- **Statistics.** Paired by seed, n = 5: paired t-test, exact Wilcoxon signed-rank test, and 95 % CI of the
  difference. n = 5 gives low power. Seed variance reflects training randomness only, not variation across
  hospitals.

Full detail: `docs/methodology.md`. Deviations: section 9.

## 6. Results

### 6.1 Fed-HeartDisease (primary analysis, FLamby budget of 15 rounds)
Selected μ = 0.001. Validation scores were flat for μ ≤ 0.1 and fell for μ ≥ 10. With this μ, FedProx's test
results are identical to FedAvg's to the reported precision.

| Method | Pooled-test balanced accuracy | ROC-AUC | ECE | Mean client balanced accuracy | SD of client balanced accuracy | Worst-client balanced accuracy (client) |
|---|---|---|---|---|---|---|
| Pooled (centralized) | 0.727 ± 0.002 | 0.803 ± 0.000 | 0.056 ± 0.003 | 0.771 ± 0.001 | 0.070 | 0.671 ± 0.000 (LongBeachVA) |
| FedAvg | 0.722 ± 0.017 | 0.789 ± 0.013 | 0.078 ± 0.015 | 0.748 ± 0.017 | 0.066 | 0.659 ± 0.044 (LongBeachVA) |
| FedProx (μ = 0.001) | 0.722 ± 0.017 | 0.789 ± 0.013 | 0.078 ± 0.015 | 0.748 ± 0.017 | 0.066 | 0.659 ± 0.044 (LongBeachVA) |
| Local (own client) | n/a | n/a | n/a | 0.628 ± 0.014 | 0.134 | 0.433 ± 0.062 (Switzerland) |

- **FedAvg vs FedProx:** no practical difference. Every label-based metric (balanced accuracy, F1, ROC-AUC, worst
  client) is identical. ECE differs by +2.5e-6 (95% CI 1.6e-6 to 3.5e-6; paired t p = 0.002; Wilcoxon p = 0.0625, the
  minimum attainable with n = 5). This is detectable only because it is perfectly consistent across seeds, and it is
  practically negligible. At the validation-selected μ = 0.001 the proximal term is about 1e-6 of the loss, so FedProx
  reduces to FedAvg; FLamby's own benchmark (μ = 0.01) shows FedProx identical to FedAvg on Heart as well
  (`results/final_validation_additions/fedprox_heart_validation.md`).
- **Pooled vs FedAvg:**
  - Pooled has higher mean client balanced accuracy, by 0.023 (paired t p = 0.040).
  - Pooled is better calibrated, with ECE lower by 0.022 (p = 0.015).
  - Pooled-test balanced accuracy differs by only 0.005.
- **Federated vs local:** both FL methods are far better than local-only training for the weakest client,
  Switzerland: 0.83 (FedAvg) vs 0.43 balanced accuracy on its own test set.
- **Extended rounds (100, secondary):**
  - FedAvg and FedProx both reach 0.742 pooled balanced accuracy, 0.808 ROC-AUC and 0.689 worst client.
  - The 15-round FLamby budget has not converged; the training loss plateaus after about 40 rounds.
- **Unseen client (LOCO, FedAvg = FedProx), held-out client balanced accuracy:**

  | Held-out client | FedAvg / FedProx | Pooled |
  |---|---|---|
  | Cleveland | 0.737 | 0.742 |
  | Hungary | 0.733 | 0.738 |
  | LongBeachVA | 0.641 | 0.643 |
  | Switzerland | 0.820 | 0.833 |

### 6.2 Fed-ISIC2019 (primary analysis, FLamby budget of 9 rounds, frozen backbone)
Selected **μ = 1**, from the grid {0.01, 0.1, 1, 10, 100}. Validation mean client balanced accuracy:

| | Mean client balanced accuracy | Worst client |
|---|---|---|
| FedAvg | 0.503 ± 0.024 | 0.284 |
| μ = 1 | 0.510 ± 0.029 | 0.318 |
| μ = 10 | 0.449 | — |
| μ = 100 | 0.192 | — |

The validation gain of μ = 1 over FedAvg (+0.008) was within the seed spread.

| Method | Pooled-test balanced accuracy | Macro F1 | ROC-AUC (macro OvR) | ECE | Mean client balanced accuracy | SD of client balanced accuracy | Worst-client balanced accuracy (client) |
|---|---|---|---|---|---|---|---|
| Pooled (centralized) | 0.548 ± 0.007 | 0.436 ± 0.011 | 0.891 ± 0.002 | 0.109 ± 0.010 | 0.565 ± 0.008 | 0.097 | 0.450 ± 0.022 (HAM_rosendahl) |
| FedAvg | 0.487 ± 0.022 | 0.392 ± 0.031 | 0.868 ± 0.003 | 0.077 ± 0.023 | 0.540 ± 0.032 | 0.104 | 0.406 ± 0.040 (HAM_rosendahl) |
| FedProx (μ = 1) | 0.481 ± 0.023 | 0.386 ± 0.036 | 0.863 ± 0.004 | 0.082 ± 0.028 | 0.542 ± 0.025 | 0.116 | 0.390 ± 0.035 (HAM_rosendahl) |
| Local (own client) | n/a | n/a | n/a | n/a | 0.533 ± 0.004 | 0.121 | 0.345 ± 0.022 (HAM_vienna_dias) |

- **FedProx vs FedAvg (paired, n = 5):**
  - No significant difference in pooled balanced accuracy: diff −0.0065, 95 % CI [−0.0150, +0.0019], p = 0.099.
  - No significant difference in mean client balanced accuracy (+0.002, p = 0.78) or worst-client balanced
    accuracy (−0.016, p = 0.30).
  - FedProx has lower ROC-AUC, by 0.0054 (p = 0.0002). The difference is practically negligible (< 0.01) but
    reproducible: the post-hoc re-runs (section 6.5) give −0.005 to −0.006 in every seed.
  - FedProx also shows a larger spread across clients in these runs (+0.0125, p = 0.047, uncorrected for the
    9 metrics tested). **This difference is not robust, and is not evidence that FedProx is less stable:**
    - It is smaller than the shift caused by dropout randomness alone. Re-running FedAvg with the same seeds and
      configuration, changing only how often evaluation runs, moved its client SD from 0.104 to 0.121.
    - In those re-runs the sign reverses: FedProx 0.120 vs FedAvg 0.121.
    - See section 6.5 and `docs/error_log.md`.
  - **The validation advantage of μ = 1 did not carry over to the test set.**
- **Pooled vs FedAvg:**
  - Pooled is better on pooled-test balanced accuracy, by 0.061 (p = 0.008), and on ROC-AUC, by 0.023
    (p = 0.0004).
  - The differences in mean client and worst-client balanced accuracy have the same sign but are not significant
    (p = 0.19 and 0.066).
  - FedAvg's ECE is lower, but not significantly (p = 0.076).
- **Federated vs local:**
  - FL helps the small, skewed centres the most. HAM_vienna_dias rises from 0.345 (local) to 0.669 (FedAvg) and 0.688 (FedProx) on its
    own test set.
  - **MSK4 is better served by its local model:** 0.615 local vs 0.442 FedAvg and 0.422 FedProx. MSK4 has only 3 of the 8 classes;
    `results/figures/client_wise_comparison.png` shows the per-client values.
- **Per class (pooled test, recall):** FL recall is lowest for the minority classes, with the largest gaps to
  Pooled in SCC (FedAvg 0.26 vs Pooled 0.46) and AK (0.30 vs 0.51). See `results/isic2019/per_class_metrics.csv`
  and `isic_per_class_recall.png`.
- **Extended rounds (50, secondary):**
  - FedAvg 0.516 ± 0.010 vs FedProx 0.513 ± 0.011 pooled balanced accuracy (p = 0.46). Worst client 0.416 vs 0.411.
  - FedProx has slightly higher ECE (+0.009, p = 0.0006) and slightly lower ROC-AUC (−0.002, p = 0.0015).
  - Training is still improving slowly at round 50, and the gap to Pooled narrows from 0.061 to about 0.032.

### 6.3 ISIC lesion-disjoint sensitivity analysis
The same trained models were re-scored, without retraining, on the 1,584 test images whose lesion does not appear
in training. That excludes 3,066 images.

| Method | Pooled balanced accuracy, official test | Lesion-disjoint subset | ROC-AUC, official | ROC-AUC, subset | Worst client, official | Worst client, subset |
|---|---|---|---|---|---|---|
| Pooled | 0.548 | 0.562 | 0.891 | 0.910 | 0.450 | 0.387 |
| FedAvg | 0.487 | 0.462 | 0.868 | 0.865 | 0.406 | 0.349 |
| FedProx (μ = 1) | 0.481 | 0.454 | 0.863 | 0.859 | 0.390 | 0.344 |

Interpretation:
- There is no evidence that lesion overlap substantially inflates the official scores: pooled-test changes are
  between −0.027 and +0.014.
- The subset has a different composition. Only 182 of BCN's 2,483 test images remain, so the subset is dominated
  by HAM_vidir_molemax (790 images), and its class mix differs.
- The differences therefore mix leakage effects with population shift. The analysis cannot separate the two.

### 6.4 ISIC unseen-client (LOCO)
Each centre in turn was held out from training and from μ selection. μ was re-selected on the other five centres'
validation data: BCN 0.1; HAM_vidir_molemax 0.01; HAM_vidir_modern 1; HAM_rosendahl 1; MSK4 1;
HAM_vienna_dias 0.01. The scores below are balanced accuracy on the held-out centre's test set, mean ± SD over
5 seeds (`results/isic2019/loco_results.csv`).

| Held-out centre | FedAvg | FedProx | Pooled (other 5 centres) |
|---|---|---|---|
| BCN | 0.274 ± 0.017 | 0.274 ± 0.017 | 0.319 ± 0.009 |
| HAM_vidir_molemax | 0.541 ± 0.026 | 0.541 ± 0.026 | 0.572 ± 0.014 |
| HAM_vidir_modern | 0.594 ± 0.067 | 0.588 ± 0.061 | 0.579 ± 0.063 |
| HAM_rosendahl | 0.375 ± 0.018 | 0.373 ± 0.023 | 0.395 ± 0.025 |
| MSK4 | 0.384 ± 0.049 | 0.368 ± 0.046 | 0.349 ± 0.042 |
| HAM_vienna_dias | 0.634 ± 0.008 | 0.634 ± 0.008 | 0.723 ± 0.054 |

- **Generalisation to an unseen centre is much worse than in-distribution performance for BCN.** With BCN held
  out, every method falls to 0.27–0.32. BCN is the largest centre and has the most balanced class mix, so the
  remaining centres do not represent it.
- **FedProx vs FedAvg:** −0.004 over the 30 pairs (95 % CI [−0.010, +0.002], p = 0.16).
- **Pooled vs FedAvg:** Pooled is ahead by 0.022 (paired t p = 0.088, Wilcoxon p = 0.009).
- Pairs within a held-out centre share its test set, so these p-values are descriptive only.
- FL matched or beat pooled training on two held-out centres (HAM_vidir_modern, MSK4).

### 6.5 Post-hoc μ sensitivity (test data, descriptive only)
- **Heart:** performance is flat for μ ≤ 1. At μ ≥ 10 it degrades and the spread across clients grows (μ = 100:
  pooled balanced accuracy 0.572, worst client 0.38).
- **ISIC** (`results/isic2019/mu_sensitivity_posthoc_test.csv`, mean of 5 seeds):

  | μ | Pooled balanced accuracy | Mean client balanced accuracy | Worst client | SD of clients |
  |---|---|---|---|---|
  | 0 (FedAvg) | 0.481 | 0.539 | 0.390 | 0.121 |
  | 0.01 | 0.481 | 0.539 | 0.389 | 0.121 |
  | 0.1 | 0.481 | 0.539 | 0.386 | 0.121 |
  | 1 | 0.478 | 0.535 | 0.390 | 0.120 |
  | 10 | 0.407 | 0.469 | 0.334 | 0.111 |
  | 100 | 0.205 | 0.224 | 0.123 | 0.085 |

  - Performance is flat up to μ = 1 and degrades sharply above it.
  - The lower spread across clients at large μ comes from all clients doing worse, not from fairer performance.
  - No μ improves the worst client. On the test set, as on validation, FedProx offers no benefit at this budget.
  - These runs evaluate only at the end of training, while the primary runs evaluate every round. Evaluation
    advances PyTorch's global RNG, which changes the dropout masks of the ISIC head (`docs/error_log.md`).
    - Pooled-test balanced accuracy of the μ = 0 and μ = 1 rows differs from the primary FedAvg and FedProx
      results by 0.003–0.007.
    - The client-dispersion metrics shift more. FedAvg's client SD is 0.121 here vs 0.104 in the primary runs
      (per seed up to +0.041), and its worst client is 0.390 vs 0.406.
  - Comparisons within each analysis remain exactly paired. The gap is a useful measure of training noise. A
    FedProx-vs-FedAvg difference in client spread or worst-client score smaller than about 0.02 cannot be told
    apart from this noise.

These analyses were added after μ was selected. They were not used to choose μ.

### 6.6 Communication cost (Phase 8, estimated as C = 2RKdb with b = 4 bytes)
These are estimates, not measured network traffic. FedProx sends exactly what FedAvg sends.

| | R | K | d | Estimated total |
|---|---|---|---|---|
| Heart, primary | 15 | 4 | 14 | 0.0067 MB |
| Heart, extended | 100 | 4 | 14 | 0.0448 MB |
| ISIC head, primary | 9 | 6 | 10,248 | 4.43 MB |
| ISIC head, extended | 50 | 6 | 10,248 | 24.6 MB |
| ISIC full EfficientNet-B0 (hypothetical, not run) | 9 | 6 | 4,017,796 | 1,736 MB |

Convergence curves: `results/figures/heart_convergence.png` and `isic_convergence.png`. Per-round logs:
`results/comparison/convergence_log.csv`.

### 6.7 Membership inference (Phase 10, optional)
This is a loss-threshold attack: the attack AUC for telling training members from test non-members by
per-sample loss, where 0.5 means no signal.

| | FedAvg | FedProx | Pooled |
|---|---|---|---|
| Heart | 0.504 ± 0.016 | 0.504 ± 0.016 | 0.524 ± 0.000 |
| ISIC | 0.505 ± 0.001 | 0.503 ± 0.001 | 0.509 ± 0.001 |

This single weak attack finds little membership signal against these low-capacity models. That does not show
privacy: stronger attacks, and access to client updates, are not evaluated, and no formal guarantee is given.

### 6.8 Client heterogeneity and stability (post-hoc, added 2026-12-20; no training)
These analyses followed a read-only audit of the finished results. They reuse existing round logs, run records and
checkpoints. The metrics were defined before they were computed. Definitions are in `docs/methodology.md` section
12 and in each module's docstring. All values are descriptive.

**(a) Stability across rounds, test split** (`results/stability/`, `src/evaluation/stability.py`). For each client
and seed, stability is the SD of test balanced accuracy over the second half of the rounds, the "tail SD"; lower
means more stable. FedAvg and FedProx are paired by seed (n = 5), with Holm adjustment over 7 metrics.
- **Heart:** FedProx's per-round per-client logs are identical to FedAvg's in every round and seed (μ = 0.001), so
  the comparison is degenerate.
- **ISIC, 9 rounds (tail rounds 5–9):**
  - Mean client tail SD: FedAvg 0.035 ± 0.005, FedProx 0.031 ± 0.004 (diff −0.004, paired t p = 0.025,
    Holm p = 0.17).
  - Worst client over the tail: 0.404 vs 0.399.
  - Cross-client SD over the tail: 0.111 vs 0.115.
- **ISIC, 50 rounds (tail rounds 26–50):**
  - The direction of the tail-SD difference reverses: 0.0369 vs 0.0384 (diff +0.0015, Holm p = 0.004). This is
    statistically detectable but practically negligible.
  - Worst client: 0.427 vs 0.423. Cross-client SD: 0.108 vs 0.108.
  - The 9-round logs are the first 9 rounds of these same runs, so the two windows are not independent.
- **Per client:** the clients that fluctuate most are those whose test set has a class with 1 test case
  (50-round runs: HAM_vidir_modern, tail SD 0.06–0.07; HAM_vienna_dias 0.05–0.06). BCN, the largest client, has a
  tail SD of about 0.015.

**(b) Stability as a function of μ, validation split** (`results/stability/validation_mu/`). This uses the
existing μ-selection runs: every μ, 3 seeds, all clients and every leave-one-client-out subset. Test data is not
used. No tests are run at n = 3. Heart aggregates exclude Switzerland, whose 6 validation cases are all positive.

| | μ | Mean client tail SD | Cross-client SD (tail) | Worst client (tail) | Mean client balanced accuracy (tail) |
|---|---|---|---|---|---|
| Heart | FedAvg | 0.025 | 0.091 | 0.640 | 0.738 |
| Heart | 1 | 0.027 (higher in 3/3 seeds) | 0.091 | 0.635 | 0.735 |
| Heart | 10 | 0.024 | 0.094 | 0.607 | 0.706 |
| Heart | 100 | 0.019 | 0.065 | 0.510 | 0.586 |
| Heart | 1000 | 0.001 | 0.040 | 0.488 | 0.532 |
| ISIC | FedAvg | 0.043 | 0.162 | 0.295 | 0.490 |
| ISIC | 1 | 0.046 | 0.156 | 0.300 | 0.484 |
| ISIC | 10 | 0.068 (higher in 3/3 seeds) | 0.132 | 0.255 | 0.415 |
| ISIC | 100 | 0.062 | 0.062 | 0.081 | 0.165 |

- For μ ≤ 0.1 (not shown) every column in the table is within 0.003 of FedAvg.
- No μ reduces fluctuation or cross-client spread while keeping performance.
- Where variability falls (Heart μ ≥ 100, ISIC cross-client SD at μ ≥ 10), mean and worst-client accuracy fall
  with it. The model barely leaves its starting point, or every client gets worse.
- Across all client subsets, μ = 1 raises the ISIC client tail SD in 15 of 21 (subset, seed) pairs, and μ = 10
  in 19 of 21.

**(c) Pairwise label divergence and the heterogeneity association** (`results/heterogeneity_association/`).
Spearman correlations are computed within each dataset, with exact permutation p-values. There are 48
associations, none corrected. With 4 clients, Heart's smallest attainable p is 0.083.
- **Pairwise label JSD (training data):**
  - Heart: Switzerland is the outlier (0.12–0.42 to the other hospitals); Cleveland–Hungary is 0.005.
  - ISIC: the largest values involve HAM_vidir_molemax (up to 0.37, vs BCN) and BCN (0.37 vs molemax, 0.20–0.22
    vs MSK4 and HAM_vienna_dias).
- **The most heterogeneous clients are not the worst-performing ones.**
  - Switzerland (JSD vs the other clients 0.32) has FedAvg balanced accuracy 0.827. HAM_vidir_molemax (0.32) has
    0.649.
  - The lowest-scoring clients span the range of label heterogeneity:
    - Heart: LongBeachVA 0.659 (JSD vs the other clients 0.077).
    - ISIC: HAM_rosendahl 0.426 (0.048), MSK4 0.442 (0.139), BCN 0.462 (0.112).
  - The link to the benefit of FL over local training is inconsistent:
    - Heart: the most heterogeneous client gains the most (Switzerland +0.39; ρ = +0.80, p = 0.33).
    - ISIC: the association is negative (ρ = −0.60, p = 0.24). HAM_vidir_molemax (−0.07) and MSK4 (−0.17) do
      better with their own local models, while HAM_vienna_dias gains +0.32.
    - What predicts a large FL gain is a client too small or too single-class to train alone, rather than label
      divergence as such.
- **ISIC associations:**
  - FedProx's gain over FedAvg tends to be *smaller* on clients whose labels differ more from the rest
    (ρ = −0.71, p = 0.14).
  - Mean pairwise JSD correlates with the drop when the client is held out (ρ = +0.89, p = 0.033) and,
    negatively, with tail SD (ρ = −0.94, p = 0.017). Neither survives correction.
  - The tail-SD result is plausibly confounded by single-case test classes.
- **Dataset level (2 points):**
  - Mean pairwise label JSD is similar: Heart 0.18, ISIC 0.17.
  - Cross-client variation differs: FedAvg client SD 0.066 vs 0.104, coefficient of variation 0.09 vs 0.19.
  - Label divergence does not account for this difference. The datasets also differ in task, model and number of
    classes.

**(d) Per-client test-sampling uncertainty** (`results/client_uncertainty/`). This is inference only, from the
saved final checkpoints. All 200 recomputed per-client values matched their run records. The method is a
stratified bootstrap (2000 resamples) shared across methods, with percentile 95% CIs, over 5-seed means. The CIs
cover test-set sampling only, not training noise.
- **Heart:**
  - The client test sets are too small to separate the methods. LongBeachVA (FedAvg) is 0.659 [0.519, 0.787],
    and the worst client is 0.659 [0.519, 0.726].
  - FedAvg and pooled training differ for no client.
  - Switzerland's CI [0.733, 0.920] understates its uncertainty: with one negative test case, a single changed
    prediction moves its balanced accuracy by 0.5.
- **ISIC, FedProx minus FedAvg per client:**
  - HAM_vidir_molemax −0.013 [−0.020, −0.006]; MSK4 −0.020 [−0.036, −0.004].
  - HAM_vidir_modern +0.045 [+0.035, +0.053], but this gain comes from one image. The client's single AK test case
    is classified correctly in 4 of 5 FedProx seeds and 2 of 5 FedAvg seeds, worth about +0.057. The other classes
    net slightly negative.
- **ISIC client-wise summaries:**
  - The FedProx-minus-FedAvg client SD is +0.0125 [+0.004, +0.021] for test sampling. It is still not robust,
    because training randomness alone moves this quantity by about 0.017 and reversed its sign (section 6.5).
  - Worst client: −0.016 [−0.030, +0.000].
  - FedAvg's worst client is below pooled training's: −0.043 [−0.080, −0.012].

## 7. Answers to the research question
1. **FedProx vs FedAvg.** On these two non-IID benchmarks, at FLamby's training budgets, validation-selected
   FedProx did not improve global, mean-client or worst-client performance over FedAvg.
   - Heart: the selected μ is negligible, so the two are identical.
   - ISIC: μ = 1 changes training, but the test differences are small and, where detectable, slightly favour
     FedAvg.
   - This is evidence from one hyperparameter setting and 5 seeds. It is not proof of equivalence.
2. **Federated vs centralized.**
   - Heart: FL comes within 0.005 of pooled training on pooled-test balanced accuracy and within 0.023 on mean
     client balanced accuracy, but is less well calibrated.
   - ISIC (frozen backbone): pooled training is clearly better (+0.061 balanced accuracy). The gap shrinks with
     more rounds.
3. **Federated vs local.** FL strongly helps clients whose own data cannot support a model: Switzerland (Heart)
   and HAM_vienna_dias (ISIC). It can hurt a client with a narrow label distribution (MSK4).
4. **Worst client.** The worst client is consistent across methods: LongBeachVA for Heart, HAM_rosendahl for ISIC.
   Neither FL method closes the worst-client gap to pooled training.
5. **H1 (heterogeneity and client-wise variation): not supported by these data.** The evidence is post hoc and
   descriptive (section 6.8c).
   - Within each dataset, the most label-heterogeneous clients are not the worst-performing ones.
   - No association between a heterogeneity measure and an outcome survives correction. With 4 and 6 clients,
     these data could only detect very strong effects.
   - Across the two datasets, label divergence is similar (mean pairwise JSD 0.18 vs 0.17), yet ISIC's
     cross-client variation is about 1.6 times Heart's. Label divergence does not explain the difference.
   - With two datasets that differ in task and model, this cannot be tested.
6. **H2 (FedProx more stable than FedAvg): no evidence for it** (sections 6.5 and 6.8a, b, d).
   - Heart: at the validation-selected μ the two are identical. On validation data, no μ from 0.001 to 1000
     reduces per-client fluctuation or cross-client spread without lowering accuracy.
   - ISIC: the mean per-client fluctuation of FedProx (μ = 1) and FedAvg differs by at most 0.004 and changes sign
     between the 9-round and 50-round windows. None of the other stability metrics differs significantly after
     Holm adjustment.
   - FedProx's larger primary client SD (+0.0125) lies within the training noise.
   - Its one per-client gain (HAM_vidir_modern) rests on a single test image.
   - The reductions in spread seen at large μ come from every client performing worse.

## 8. Limitations
- **Simulation.** All clients run on one machine. There is no real network, no stragglers, and no client dropout
  or partial participation.
- **ISIC frozen backbone.** It was necessary on this hardware (measured cost above). Results reflect a linear head
  on ImageNet features, not end-to-end FL of a CNN, and absolute ISIC numbers are below published fine-tuned ones.
- **ISIC augmentation** draws from a fixed pool of 10 pre-computed views per image, not fresh augmentation at
  every step.
- **FLamby hyperparameters** were used unchanged. Only μ was tuned. Results may differ under other learning rates,
  local-step counts or budgets.
- **Statistical power.** There are 5 seeds per method. Seed variance reflects training randomness only, and
  conclusions do not extend to new hospitals or datasets.
- **ISIC lesion overlap** between train and test (section 6.3). The lesion-disjoint check cannot separate leakage
  from population shift.
- **Heart data:** Switzerland's single-class training set, chol = 0 coded as missing, and small client sizes
  (Switzerland test set n = 16).
- **Coarse per-client metrics.** Some clients have test classes with a single case: Heart Switzerland (one
  negative), ISIC HAM_vidir_modern (AK) and HAM_vienna_dias (VASC). For these clients one changed prediction moves
  balanced accuracy by 0.14–0.5. Their worst-client, variance and stability values are therefore fragile, and the
  bootstrap CIs understate their uncertainty (section 6.8d).
- **Post-hoc client-level analyses** (section 6.8) were added after the results were known. They have few clients
  (4 and 6), few seeds (5 on test, 3 on validation), and many uncorrected comparisons.
- **No privacy guarantee.** FedProx and FedAvg are not differential privacy. The membership-inference test is one
  weak attack.
- **No clinical validation.** The models are research artefacts and must not be used for diagnosis.

## 9. Deviations from the specification (also in `docs/methodology.md`)
- **Hardware:** the actual machine was used (7.7 GB RAM, i5-1335U, CPU), not the hardware in the specification.
- **ISIC:** frozen-backbone EfficientNet-B0 with cached features, instead of full fine-tuning. The specification
  allows a lightweight pretrained model with a frozen feature extractor.
- **FLamby compatibility fixes:**
  - One-line NumPy 2 fix in FLamby (`docs/flamby_modifications.md`).
  - albumentations pinned to 1.3.1.
  - The ISIC download moved to the current official ISIC S3 location, because FLamby's URL is dead.
- **μ selection additions:** a training-data range pilot, the μ ≤ 1/lr stability cap and the boundary-extension
  rule. These were added before any test result was seen. The ISIC validation split is grouped by lesion.
- **Added analyses, all labelled as such:** pre-specified extended rounds, post-hoc μ sensitivity, and
  lesion-disjoint re-scoring. After the 2026-12-20 audit, four more were added, none of which trains a model:
  - per-client stability across rounds
  - stability as a function of μ on validation
  - pairwise label JSD and the heterogeneity association
  - per-client bootstrap CIs

  The same audit qualified the ISIC client-SD finding (sections 6.2 and 6.5).
- **Module layout:** baseline and federated training are shared modules (`src/common/experiments.py`,
  `src/common/federated.py`) rather than per-dataset `baseline.py` / `federated_training.py` files.

## 10. Outstanding items
- All planned experiments, mandatory and optional, finished in the full configuration.
- `pytest` passes (34 tests: 23 original and 11 for the post-hoc analyses).
- `docs/deliverables_check.md` finds no missing required file.
- See `FINAL_COMPLETION_CHECKLIST.md` for the item-by-item status. Section D there lists the work that was
  deliberately not done (full fine-tuning, training on a lesion-disjoint split, differential privacy).
- **Suggested future work:**
  - fine-tuning the ISIC backbone on a GPU
  - partial client participation
  - tuning FL learning rate and local steps on validation data
  - wrapping evaluation in `torch.random.fork_rng()` so that dropout randomness is independent of the logging schedule
