# Methodology

Project: *Federated Learning for Privacy-Preserving Healthcare Diagnostics*, AIML-B07.
Source of truth: `MASTER_IMPLEMENTATION_PROMPT.md`. This file records how each requirement was
implemented, and every deviation from it together with the reason.

## 1. Research question
Across Fed-HeartDisease and Fed-ISIC2019, how do differences in client data distributions affect
model performance, and does FedProx give more stable client-wise performance than FedAvg? No new
algorithm is proposed. The contribution is a controlled comparison, a heterogeneity analysis and a
client-wise evaluation.

**Simulation, not deployment.** All clients run sequentially on one laptop CPU. The "clients" are the
source-centre partitions of public benchmarks, not participating hospitals. Raw data stays in each
client's own DataLoader, and only model parameters are aggregated. Federated learning alone is not
differential privacy and does not prevent leakage through model updates. Nothing here is clinically validated.

## 2. Data and partitions (Phase 3)
| | Fed-HeartDisease | Fed-ISIC2019 |
|---|---|---|
| Source | UCI Heart Disease, 4 files, CC BY 4.0 | ISIC 2019 Challenge training set, CC BY-NC 4.0, plus HAM10000 metadata shipped with FLamby |
| Clients | Cleveland, Hungary, Switzerland, Long Beach VA | BCN, HAM_vidir_molemax, HAM_vidir_modern, HAM_rosendahl, MSK4, HAM_vienna_dias |
| Train / test | 486 / 254 (official FLamby split) | 18,597 / 4,650 (official FLamby split) |
| Task | binary (num > 0 means disease) | 8 classes (MEL, NV, BCC, AK, BKL, DF, VASC, SCC) |

- Partitions are FLamby's official partitions, used unchanged (FLamby commit `edacf54`). Integrity
  results are in `results/data_integrity_report.json`.
- ISIC centre labels were reproduced independently from the ISIC 2019 metadata and the HAM10000 metadata, using
  FLamby's own merge logic. All 23,247 images map one-to-one onto the six centres in FLamby's split file.
- **Heart preprocessing** (FLamby): drop slope, ca and thal (missing in most records outside Cleveland),
  drop rows still missing a value (920 to 740 records), one-hot encode cp and restecg (drop-first; 13 features),
  and standardise **per client with that client's own training statistics**. No test data and no other
  client's data is used. Our reimplementation matches FLamby's normalised tensors exactly (maximum absolute difference 0.0).
  - **Pooled baseline (deviation from FLamby's pooled mode):** the pooled model is trained on the concatenation of these
    per-client-standardised features, so every method sees identical inputs. FLamby's `FedHeartDisease(pooled=True)`
    instead standardises with pooled-training statistics, for both training and its "Pooled Test". Pooled results are
    therefore not directly comparable with FLamby's pooled benchmark (pooled-test accuracy 0.728 here vs 0.795 in
    FLamby's shipped results; see `results/final_validation_additions/final_experiment_audit.md`, F3). A supplementary
    run with FLamby's pooled normalisation (`results/final_validation_additions/supplementary_heart_pooled_flamby_norm/`)
    reproduces FLamby's pooled-test accuracy (0.796 ± 0.003 vs 0.795 ± 0.003). It leaves mean client balanced accuracy
    almost unchanged (0.774 vs 0.771) but lowers the worst client, LongBeachVA (0.636 vs 0.671).
- **ISIC preprocessing** (FLamby): resize so the shorter side is 224 px and apply Shades-of-Grey colour constancy.
  Training uses FLamby's augmentations (random scale, rotation, brightness/contrast, flip, affine shear,
  random crop to 200, coarse dropout, ImageNet normalisation). Test images get CenterCrop(200) and
  normalisation only.
- **Known data issues (kept, so the official benchmark is preserved):**
  - Switzerland's training split is all positive.
  - chol = 0 (a missing-value code) for every Switzerland record and 33 Long Beach VA records.
  - One duplicate Heart record, which appears in both Long Beach VA train and test.
  - 2,302 ISIC lesions have images in both train and test (3,066 test images), so ISIC test scores may be optimistic.
    The official-split results stay the primary results. A **lesion-disjoint sensitivity analysis** re-scores the same
    trained models (no retraining) on the test images whose lesion_id occurs in no training image
    (`results/isic2019/lesion_disjoint_sensitivity.csv`). Retraining on a lesion-disjoint split was not done, because it
    would replace the official benchmark partition.
  - 98 byte-identical ISIC images.
- **ISIC feature files** are checked before any training (`results/isic2019/feature_integrity_report.json`). The
  checks cover:
  - shape, dtype, finiteness and completeness of every file
  - row-for-row agreement of image IDs, labels and centres with FLamby's split
  - no image in both the train and test indexes
  - no augmented training feature identical to a test feature
  - recomputation of sampled features with the same seeded pipeline
  - augmented views that really differ from the clean features
  - the validation split's disjointness

  Augmented features exist only for training images. Test images get the deterministic test transform only.

## 3. Heterogeneity (Phase 4), training data only
- **Label:** Jensen-Shannon divergence, log base 2 (range [0, 1], not a percentage), between each client's
  label distribution and the pooled training distribution. Zero probabilities contribute 0. JSD against
  the other clients' data ("vs rest") is also reported.
- **Heart features:** standardised mean difference of each feature (client against pooled training), on
  features standardised with the pooled training statistics. Summarised as mean |SMD| and max |SMD|.
  Secondary: unbiased MMD² (Gaussian kernel, median-heuristic bandwidth).
- **ISIC features:** 1280-d embeddings from the frozen ImageNet EfficientNet-B0, on unaugmented training images.
  Unbiased MMD² against pooled embeddings (shared median-heuristic bandwidth, seeded subsamples), the cosine
  distance between centroids, and an MMD² noise floor computed between two random halves of the pooled data.
  Raw-pixel distances are not used.
- The two datasets' feature-shift values are not combined into a single score.

## 4. Models
- **Heart:** FLamby Baseline, logistic regression (Linear(13, 1) + sigmoid), with BCE loss.
- **ISIC:** FLamby Baseline (EfficientNet-B0, ImageNet weights, `_fc = Linear(1280, 8)`) with the
  **feature extractor frozen** (spec §5.2), and FLamby's weighted focal loss. Only the head
  (EfficientNet's dropout 0.2 followed by Linear(1280, 8); 10,248 parameters) is trained.
  - *Why frozen:* a measured full fine-tuning step (batch 64, 200×200) takes 28.9 s on this CPU
    (i5-1335U, 7.7 GB RAM). One FedAvg run at FLamby's budget (5,400 steps) would take about 43 h, and the full
    protocol (5 seeds × baselines × FedAvg × FedProx × μ selection × LOCO) would take thousands of hours.
  - *How:* with a frozen backbone in eval mode, the head's input is a fixed function of each image. The features
    are computed once (`data/processed/isic2019/features`) and reused everywhere.
    `tests/test_data.py::test_isic_head_matches_flamby_baseline_with_frozen_backbone` checks that
    Head(features(x)) equals FLamby Baseline(x).
  - *Augmentation:* 10 independently augmented views of every training image are pre-computed with FLamby's
    pipeline. Each time a sample is drawn, one view is chosen at random. This is a fixed-size augmentation pool
    rather than fresh augmentation at every draw.
  - *Consequence:* ISIC results describe a frozen-feature (linear-probe) model. They are **not** comparable to
    FLamby's published fine-tuning numbers, and the dataset is not reduced: all 18,597 training and 4,650 test
    images are used.

## 5. Training protocol (Phases 5-6)
Hyperparameters are FLamby's published ones (`flamby/datasets/*/common.py`, `flamby/config_*.json`).
We tuned none of them except the FedProx μ.

| | Heart | ISIC |
|---|---|---|
| Pooled and local baselines | Adam, lr 1e-3, batch 4, 50 epochs | Adam, lr 5e-4, batch 64, 20 epochs |
| FedAvg / FedProx | SGD, lr 1e-3, batch 4, 100 local updates/round, 15 rounds | SGD, lr 1e-2, batch 64, 100 local updates/round, 9 rounds |
| Participation | all 4 clients every round | all 6 clients every round |
| Seeds | 0-4 (matched across methods) | 0-4 (matched across methods) |

- FedAvg and FedProx are FLamby's own `flamby.strategies.FedAvg/FedProx`, driven round by round so that each
  round can be logged. Aggregation is sample-count weighted (n_k / Σn_j). The FedProx local objective is
  L_k(w) + μ/2‖w − w_t‖². Tests check the aggregation against a hand computation, FedProx(μ=0) == FedAvg bit for bit,
  and FLamby's squared-norm against its definition.
- **Fairness:** for a given seed, every method gets the same initial weights. FedAvg and FedProx also share
  client data order and budget.
- **Round budget:** FLamby's `get_nb_max_rounds(100)`. A **pre-specified secondary analysis**, fixed before
  any test result was seen, reruns FedAvg and FedProx(μ*) for 100 (Heart) and 50 (ISIC) rounds to check whether
  conclusions depend on incomplete convergence.

## 6. FedProx μ selection (validation only)
1. 20% of each client's **training** set is held out as validation data (seed 2026;
   `data/partitions/*_validation_split.json`). Heart standardisation is refit on the remaining 80%.
   - Heart: split stratified by label.
   - ISIC: split **grouped by lesion_id** and stratified by label (StratifiedGroupKFold, one of 5 folds held out), so
     no lesion appears on both sides. The held-out images are removed from the training pool together with all
     their augmented views: views share the image's row index, so they never cross the partition.
2. **Range pilot (training data only):** FedAvg is run on the 80% fit split, giving the median squared
   end-of-round drift D and training loss L. At μ_ref = 2L/D the proximal term equals the loss. The grid is the
   powers of ten from 10^(⌊log μ_ref⌋−2) to 10^(⌈log μ_ref⌉+1), capped at μ ≤ 1/lr. Above that cap, SGD's proximal
   step overshoots the global model; at lr·μ ≥ 2 it diverges.
3. FedProx is run for every μ with 3 selection seeds. The **criterion** is mean client-wise validation balanced
   accuracy at the final round, and ties go to the smaller μ.
4. **Boundary rule:** if the best μ is on the grid edge, the grid is extended by one decade, at most 3 times.
5. For LOCO, μ is re-selected for each held-out client using only the other clients' validation data.

Test data is never used for any selection. Separately, a **post-hoc μ-sensitivity analysis on the test set**
(`mu_sensitivity_posthoc_test.csv`, `*_mu_sensitivity_posthoc.png`) was added after the validation-selected μ
for Heart turned out to be negligible. It is descriptive only and labelled post hoc everywhere.

## 7. Evaluation (Phase 7)
- **Metrics:**
  - Heart: accuracy, precision, recall, F1, balanced accuracy, ROC-AUC, confusion matrix, ECE.
  - ISIC: accuracy, macro precision, macro recall, macro F1, balanced accuracy, macro one-vs-rest ROC-AUC
    (over the classes present in the evaluated set; the number of classes is reported), per-class metrics,
    confusion matrix, ECE.
  - ECE uses 15 equal-width bins on the confidence of the predicted class.
- **Undefined values:** an undefined metric is NaN, never 0. AUC is undefined on a single-class set, and
  worst-client AUC then excludes that client (the count is reported).
- **Evaluation types:**
  - pooled test (all clients' test sets concatenated)
  - client-wise (each client's test set)
  - cross-client (local model of client i scored on client j)
  - unseen-client (LOCO)
- **Worst-client** results are reported per metric, together with the identity of the worst client.
- **LOCO:** the held-out client's training data is used for neither training nor μ selection. For Heart, the
  held-out client's features are standardised with its own training-set statistics. A new site would compute
  these from its own unlabelled data, and its labels are never used.

## 8. Communication and convergence (Phase 8)
Estimated full-model transmission cost C = 2·R·K·d·b with b = 4 bytes (float32). Assumptions: no compression,
no protocol overhead, full participation, and the frozen ISIC backbone is never transmitted. A hypothetical
full EfficientNet-B0 row is given for reference. These are estimates, not measured network traffic. Round-wise
training loss and test metrics are logged for every run; test metrics are for monitoring only.

## 9. Statistics (Phase 9)
- **Primary test:** paired by seed (n = 5): mean difference, t-based 95% CI, paired t-test and exact Wilcoxon
  signed-rank test. With n = 5 the smallest possible two-sided Wilcoxon p-value is 0.0625.
- **LOCO:** pairs are (held-out client, seed). Seeds within one client share a test set, so LOCO p-values are
  descriptive only.
- **Practical significance:** a difference below 0.01 is treated as negligible whatever its p-value.

## 10. Privacy experiment (Phase 10, optional)
Loss-threshold membership inference (Yeom et al., 2018). Members are each client's training samples (ISIC:
unaugmented images). Non-members are the same client's test samples. The score is the negative per-sample
cross-entropy, and the attack AUC is reported. An AUC near 0.5 does **not** prove privacy: stronger attacks and
attacks on individual client updates are not evaluated.

## 11. Reproducibility
- Fixed seeds and seeded DataLoader generators; `num_workers=0` in training; `torch.use_deterministic_algorithms`.
- CPU only, with controlled thread count (`FLH_TORCH_THREADS`, default 8).
  - Recording artefact: the run record captures the thread count when it is created, before `set_seed()` sets it. The
    first run in each fresh process therefore records the machine default (10) although it trained with 8 threads
    (9 of 566 records).
  - The post-hoc μ-sensitivity records (`*_sens_*`) do not store `train_clients`, `round_log` or a checkpoint; they
    train on all clients.
- Each run's JSON record holds its config, environment (Python, OS, library versions, FLamby commit),
  timings, metrics and checkpoint path.
- Identical results are expected on this software stack. They are not guaranteed across CPUs, thread counts or
  library versions, because the order of floating-point reductions can differ.

## 12. Post-hoc additions after the 2026-12-20 audit
These were added after all experiments had finished, following a read-only audit. No training was run.
- **ISIC client-spread claim qualified.** The primary FedProx-vs-FedAvg client-SD difference (+0.0125,
  p = 0.047, uncorrected) is smaller than the shift caused by dropout randomness alone. Re-runs that changed only
  the evaluation schedule moved FedAvg's client SD by 0.017 and reversed the sign of the difference. It is
  reported as not robust (FINAL_PROJECT_REPORT §6.2 and §6.5).
- **Per-client temporal stability** (`src/evaluation/stability.py`, outputs in `results/stability/`). The
  analysis is computed from the existing per-round logs of the primary and extended runs.
  - Tail window: rounds R//2+1..R.
  - Per client: the tail SD, mean absolute round-to-round change and range of test balanced accuracy, the
    fraction of rounds that decrease, and the drop from the client's peak to the final round.
  - Per seed: the mean and maximum client tail SD, the cross-client SD and worst-client score over the tail, and
    the number of times the worst client changes identity.
  - FedAvg vs FedProx is compared paired by seed, with Holm adjustment within each dataset x analysis family.
  - The metrics were defined before they were computed. All outputs are labelled post hoc.
  - Clients with a test class of support <= 5 are flagged.
  - Caveats: the primary logs are the first R rounds of the extended runs, so the two are not independent. The
    Heart comparison is degenerate at the selected mu.

- **Stability as a function of μ, on validation data** (`python -m src.evaluation.stability validation`,
  outputs in `results/stability/validation_mu/`). The analysis is computed from the per-round validation logs of
  the 246 existing μ-selection runs: every μ in the grid, 3 selection seeds, all clients and every
  leave-one-client-out subset. Test data is not used.
  - The metrics and tail window are the same as for the test-split analysis.
  - Each μ is compared with FedAvg by paired differences and sign counts. No hypothesis tests are run, because
    n = 3.
  - Aggregates are repeated excluding clients whose validation set has a single class (Heart Switzerland: 6
    cases, all positive).
  - Caveat: the same seeds produced the μ selection, so this is not independent of that choice.
- **Pairwise label JSD and the heterogeneity-performance association**
  (`python -m src.evaluation.heterogeneity_association`, outputs in `results/heterogeneity_association/`).
  - The client x client label JSD matrices (log2) are computed from the training and test label counts.
  - Spearman rho with exact permutation p-values relates 4 per-client measures to 6 per-client outcomes, within
    each dataset:
    - Measures: JSD vs rest, mean pairwise JSD, feature MMD², and n_train as a confounder.
    - Outcomes: FedAvg balanced accuracy, FedProx minus FedAvg, FedAvg minus local, FedAvg minus pooled, the LOCO
      drop, and the tail SD from the extended run.
  - These were fixed before computing anything.
  - The results are descriptive only: n = 4 and 6, 48 uncorrected associations, and no Heart association can
    reach p < 0.05.
  - The dataset-level comparison has 2 points and is a description only.
- **Per-client test-sampling uncertainty** (`python -m src.evaluation.client_uncertainty`, outputs in
  `results/client_uncertainty/`). This is inference only, from the saved final checkpoints of the primary FedAvg,
  FedProx, Pooled and Local runs (seeds 0-4).
  - Every recomputed per-client balanced accuracy reproduced its run record (200 model x client evaluations).
  - Stratified bootstrap: B = 2000, seed 20261220, the same resamples shared across models so differences are
    paired, percentile 95% CIs.
  - The CIs describe test-set sampling only, conditional on these trained models. Seed and dropout-RNG noise are
    not included.
  - Each client also gets a granularity: the jump in balanced accuracy when one case of its smallest test class
    flips. Where it exceeds the CI width (Heart Switzerland; ISIC HAM_vidir_modern and, for some models,
    HAM_vienna_dias), the CI understates the uncertainty.
  - Test predictions are saved in `test_predictions.npz`.
