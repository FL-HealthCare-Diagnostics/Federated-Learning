# Results tables (auto-generated from results/; do not edit by hand)

## Phase 3: data integrity

### Fed-HeartDisease: passed = True

| client | train | test | train matches ref | test matches ref |
|---|---|---|---|---|
| Cleveland | 199 | 104 | True | True |
| Hungary | 172 | 89 | True | True |
| Switzerland | 30 | 16 | True | True |
| LongBeachVA | 85 | 45 | True | True |

Warnings:
- Switzerland training split contains only positive cases (single class), so a model trained only there cannot learn a decision boundary. Its test split has 1 negative and 15 positive cases, so its ROC-AUC rests on a single negative case and is very unstable.
- 1 exact duplicate record(s) (features and label). Identical train/test feature rows per client: {'Cleveland': 0, 'Hungary': 0, 'Switzerland': 0, 'LongBeachVA': 1}. Kept, to preserve FLamby's official split.
- Switzerland: 46 records with chol == 0 (UCI encodes some missing cholesterol as 0). Kept as in the FLamby protocol.
- LongBeachVA: 33 records with chol == 0 (UCI encodes some missing cholesterol as 0). Kept as in the FLamby protocol.

### Fed-ISIC2019: passed = True

| client | train | test | train matches ref | test matches ref |
|---|---|---|---|---|
| BCN_nan | 9930 | 2483 | True | True |
| HAM_vidir_molemax | 3163 | 791 | True | True |
| HAM_vidir_modern | 2691 | 672 | True | True |
| HAM_rosendahl | 1807 | 452 | True | True |
| MSK4nan | 655 | 164 | True | True |
| HAM_vienna_dias | 351 | 88 | True | True |

Warnings:
- 2302 lesions have images in both train and test of the official FLamby split (3066 test images). This lesion-level overlap is a property of the benchmark split. It is kept unchanged, and test scores may be optimistic because of it.
- 98 split images are byte-identical to another image. They are kept as in the benchmark.

## Fed-HeartDisease

### Phase 4: heterogeneity (training data)

| client | n_train | class_distribution | jsd_vs_pooled | jsd_vs_rest | feature_mean_abs_smd | feature_max_abs_smd | feature_max_abs_smd_feature | feature_mmd2_vs_pooled | notes |
|---|---|---|---|---|---|---|---|---|---|
| Cleveland | 199 | neg=0.543; pos=0.457 | 0.0027 | 0.0078 | 0.2129 | 0.6117 | restecg_2 | 0.0207 | nan |
| Hungary | 172 | neg=0.622; pos=0.378 | 0.0145 | 0.0345 | 0.2283 | 0.5665 | age | 0.0245 | nan |
| Switzerland | 30 | neg=0.000; pos=1.000 | 0.2968 | 0.3218 | 0.5608 | 2.3471 | chol | 0.1857 | single-class training data (all positive); chol recorded as 0 for every patient (missing-value code) |
| LongBeachVA | 85 | neg=0.224; pos=0.776 | 0.0535 | 0.0765 | 0.4520 | 0.8406 | restecg_1 | 0.0722 | nan |

### FedProx μ selection (validation only)

Pilot: median drift D=0.001971, loss L=0.6175, μ_ref=626.6, stability cap μ ≤ 1000. Final grid [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]. **Selected μ = 0.001**.

| strategy | mu | val_client_mean_balanced_accuracy (mean) | val_client_mean_balanced_accuracy (std) | val_client_worst_balanced_accuracy (mean) | val_client_worst_balanced_accuracy (std) |
|---|---|---|---|---|---|
| fedavg | NaN | 0.6786 | 0.0731 | 0.4444 | 0.2546 |
| fedprox | 0.0010 | 0.6786 | 0.0731 | 0.4444 | 0.2546 |
| fedprox | 0.0100 | 0.6786 | 0.0731 | 0.4444 | 0.2546 |
| fedprox | 0.1000 | 0.6786 | 0.0731 | 0.4444 | 0.2546 |
| fedprox | 1.0000 | 0.6767 | 0.0702 | 0.4444 | 0.2546 |
| fedprox | 10.0000 | 0.6725 | 0.0829 | 0.4428 | 0.2524 |
| fedprox | 100.0000 | 0.5773 | 0.1081 | 0.4011 | 0.2039 |
| fedprox | 1000.0000 | 0.5384 | 0.1241 | 0.3866 | 0.1904 |

## Fed-ISIC2019

Phase 4: Not yet executed

## Phase 9: final comparison (mean ± SD over seeds; test set)

| dataset | strategy | n_runs | pooled_balanced_accuracy | pooled_macro_f1 | pooled_roc_auc | pooled_ece | client_mean_balanced_accuracy | client_std_balanced_accuracy | worst_client_balanced_accuracy | worst_client_balanced_accuracy_most_frequent_client | worst_client_roc_auc | runtime_seconds | estimated_communication_MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fed-HeartDisease | Pooled | 5 | 0.727 ± 0.002 | 0.727 ± 0.002 | 0.803 ± 0.000 | 0.056 ± 0.003 | 0.771 ± 0.001 | 0.070 ± 0.000 | 0.671 ± 0.000 | LongBeachVA | 0.742 ± 0.004 | 5.830 ± 1.810 | NaN |
| Fed-HeartDisease | FedAvg | 5 | 0.722 ± 0.017 | 0.720 ± 0.016 | 0.789 ± 0.013 | 0.078 ± 0.015 | 0.748 ± 0.017 | 0.066 ± 0.019 | 0.659 ± 0.044 | LongBeachVA | 0.719 ± 0.016 | 3.125 ± 0.602 | 0.0067 |
| Fed-HeartDisease | FedProx(mu=0.001) | 5 | 0.722 ± 0.017 | 0.720 ± 0.016 | 0.789 ± 0.013 | 0.078 ± 0.015 | 0.748 ± 0.017 | 0.066 ± 0.019 | 0.659 ± 0.044 | LongBeachVA | 0.719 ± 0.016 | 4.958 ± 0.720 | 0.0067 |
| Fed-HeartDisease | Local (own client) | 5 | Not applicable | Not applicable | Not applicable | Not applicable | 0.628 ± 0.014 | 0.134 ± 0.021 | 0.433 ± 0.062 | Switzerland | 0.397 ± 0.227 | Not applicable | NaN |

## Phase 7: client-wise test performance

| dataset | method | client | n_test | balanced accuracy | ROC-AUC |
|---|---|---|---|---|---|
| Fed-HeartDisease | Pooled | Cleveland | 104 | 0.760 ± 0.004 | 0.852 |
| Fed-HeartDisease | Pooled | Hungary | 89 | 0.785 ± 0.000 | 0.866 |
| Fed-HeartDisease | Pooled | Switzerland | 16 | 0.867 ± 0.000 | 0.933 |
| Fed-HeartDisease | Pooled | LongBeachVA | 45 | 0.671 ± 0.000 | 0.742 |
| Fed-HeartDisease | FedAvg | Cleveland | 104 | 0.752 ± 0.038 | 0.835 |
| Fed-HeartDisease | FedAvg | Hungary | 89 | 0.754 ± 0.012 | 0.850 |
| Fed-HeartDisease | FedAvg | Switzerland | 16 | 0.827 ± 0.049 | 0.880 |
| Fed-HeartDisease | FedAvg | LongBeachVA | 45 | 0.659 ± 0.039 | 0.719 |
| Fed-HeartDisease | FedProx(mu=0.001) | Cleveland | 104 | 0.752 ± 0.038 | 0.835 |
| Fed-HeartDisease | FedProx(mu=0.001) | Hungary | 89 | 0.754 ± 0.012 | 0.850 |
| Fed-HeartDisease | FedProx(mu=0.001) | Switzerland | 16 | 0.827 ± 0.049 | 0.880 |
| Fed-HeartDisease | FedProx(mu=0.001) | LongBeachVA | 45 | 0.659 ± 0.039 | 0.719 |
| Fed-HeartDisease | Local (own client) | Cleveland | 104 | 0.747 ± 0.006 | 0.842 |
| Fed-HeartDisease | Local (own client) | Hungary | 89 | 0.751 ± 0.004 | 0.856 |
| Fed-HeartDisease | Local (own client) | LongBeachVA | 45 | 0.579 ± 0.036 | 0.609 |
| Fed-HeartDisease | Local (own client) | Switzerland | 16 | 0.433 ± 0.056 | 0.480 |

## Phase 7: Fed-HeartDisease unseen-client (LOCO) balanced accuracy

| held_out_client | fedavg | fedprox | pooled |
|---|---|---|---|
| Cleveland | 0.737 ± 0.032 | 0.737 ± 0.032 | 0.742 ± 0.01 |
| Hungary | 0.733 ± 0.034 | 0.733 ± 0.034 | 0.738 ± 0.004 |
| LongBeachVA | 0.641 ± 0.039 | 0.641 ± 0.039 | 0.643 ± 0.0 |
| Switzerland | 0.82 ± 0.051 | 0.82 ± 0.051 | 0.833 ± 0.0 |

## Phase 8: estimated communication cost (C = 2RKdb, b = 4 bytes; not measured traffic)

| dataset | analysis | strategy | rounds_R | clients_per_round_K | transmitted_parameters_d | estimated_total_MB |
|---|---|---|---|---|---|---|
| Fed-HeartDisease | primary (FLamby budget) | FedAvg | 15 | 4 | 14 | 0.0067 |
| Fed-HeartDisease | primary (FLamby budget) | FedProx(mu=0.001) | 15 | 4 | 14 | 0.0067 |
| Fed-HeartDisease | secondary (extended rounds) | FedAvg | 100 | 4 | 14 | 0.0448 |
| Fed-HeartDisease | secondary (extended rounds) | FedProx(mu=0.001) | 100 | 4 | 14 | 0.0448 |

## Phase 10: Fed-HeartDisease membership-inference attack AUC (loss threshold; 0.5 = no signal)

| method | mean | std | count |
|---|---|---|---|
| FedAvg | 0.5036 | 0.0158 | 5 |
| FedProx(mu=0.001) | 0.5036 | 0.0158 | 5 |
| Pooled | 0.5243 | 0.0004 | 5 |

## POST-HOC (descriptive, test set): Fed-HeartDisease μ sensitivity, mean over seeds

| mu | pooled_balanced_accuracy | client_mean_balanced_accuracy | worst_client_balanced_accuracy | client_std_balanced_accuracy |
|---|---|---|---|---|
| 0.0000 | 0.7219 | 0.7478 | 0.6586 | 0.0663 |
| 0.0010 | 0.7219 | 0.7478 | 0.6586 | 0.0663 |
| 0.0100 | 0.7219 | 0.7478 | 0.6586 | 0.0663 |
| 0.1000 | 0.7219 | 0.7478 | 0.6586 | 0.0663 |
| 1.0000 | 0.7180 | 0.7452 | 0.6549 | 0.0680 |
| 10.0000 | 0.7029 | 0.7091 | 0.5948 | 0.0823 |
| 100.0000 | 0.5725 | 0.5530 | 0.3814 | 0.1175 |
| 1000.0000 | 0.5202 | 0.5019 | 0.3424 | 0.1197 |

## Phase 9: statistical analysis (verbatim)

```
=== Fed-HeartDisease: FedAvg (a) vs FedProx mu=0.001 (b), paired by seed (n=5) ===
mu was selected on validation data held out from the training sets (see results/heart_disease/fedprox_selected_mu.json). Test data was not used for any selection.

Balanced accuracy (pooled test): a=0.7219±0.0167, b=0.7219±0.0167, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
Macro F1 (pooled test): a=0.7204±0.0163, b=0.7204±0.0163, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
ROC-AUC (pooled test): a=0.7892±0.0130, b=0.7892±0.0130, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
ECE (pooled test): a=0.0779±0.0146, b=0.0779±0.0146, diff(b-a)=+0.0000 [95% CI +0.0000, +0.0000], paired t=7.213 p=0.0020, Wilcoxon W=0.0 p=0.0625, n=5
Mean client balanced accuracy: a=0.7478±0.0172, b=0.7478±0.0172, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
Std of client balanced accuracy (lower = more uniform): a=0.0663±0.0195, b=0.0663±0.0195, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
Worst-client balanced accuracy: a=0.6586±0.0439, b=0.6586±0.0439, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
Worst-client ROC-AUC (clients with defined AUC): a=0.7189±0.0160, b=0.7189±0.0160, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
Run time incl. per-round evaluation (s): a=3.1254±0.6021, b=4.9584±0.7203, diff(b-a)=+1.8330 [95% CI +0.9183, +2.7477], paired t=5.564 p=0.0051, Wilcoxon W=0.0 p=0.0625, n=5

--- Context: Pooled (a) vs FedAvg (b), paired by seed (same initial weights) ---
Balanced accuracy (pooled test): a=0.7269±0.0017, b=0.7219±0.0167, diff(b-a)=-0.0050 [95% CI -0.0271, +0.0170], paired t=-0.632 p=0.5619, Wilcoxon W=5.0 p=0.6250, n=5
Macro F1 (pooled test): a=0.7271±0.0017, b=0.7204±0.0163, diff(b-a)=-0.0067 [95% CI -0.0281, +0.0147], paired t=-0.869 p=0.4338, Wilcoxon W=5.0 p=0.6250, n=5
ROC-AUC (pooled test): a=0.8031±0.0003, b=0.7892±0.0130, diff(b-a)=-0.0139 [95% CI -0.0299, +0.0022], paired t=-2.399 p=0.0745, Wilcoxon W=1.0 p=0.1250, n=5
ECE (pooled test): a=0.0557±0.0033, b=0.0779±0.0146, diff(b-a)=+0.0222 [95% CI +0.0070, +0.0374], paired t=4.064 p=0.0153, Wilcoxon W=0.0 p=0.0625, n=5
Mean client balanced accuracy: a=0.7707±0.0012, b=0.7478±0.0172, diff(b-a)=-0.0229 [95% CI -0.0441, -0.0016], paired t=-2.992 p=0.0403, Wilcoxon W=1.0 p=0.1250, n=5
Std of client balanced accuracy (lower = more uniform): a=0.0696±0.0002, b=0.0663±0.0195, diff(b-a)=-0.0033 [95% CI -0.0274, +0.0209], paired t=-0.379 p=0.7241, Wilcoxon W=6.0 p=0.8125, n=5
Worst-client balanced accuracy: a=0.6714±0.0000, b=0.6586±0.0439, diff(b-a)=-0.0129 [95% CI -0.0673, +0.0416], paired t=-0.656 p=0.5479, Wilcoxon W=3.0 p=0.6250, n=5

--- Secondary (pre-specified): extended training, R=100 rounds, paired by seed (n=5) ---
Balanced accuracy (pooled test): a=0.7424±0.0021, b=0.7424±0.0021, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
Macro F1 (pooled test): a=0.7423±0.0021, b=0.7423±0.0021, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
ROC-AUC (pooled test): a=0.8076±0.0017, b=0.8076±0.0017, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
ECE (pooled test): a=0.0596±0.0105, b=0.0596±0.0105, diff(b-a)=-0.0000 (identical in every pair to within 1e-6; no test)
Mean client balanced accuracy: a=0.7771±0.0041, b=0.7771±0.0041, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
Std of client balanced accuracy (lower = more uniform): a=0.0596±0.0057, b=0.0596±0.0057, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
Worst-client balanced accuracy: a=0.6886±0.0064, b=0.6886±0.0064, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
Worst-client ROC-AUC (clients with defined AUC): a=0.7429±0.0076, b=0.7429±0.0076, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
   Extended-round values (FedAvg / FedProx means): pooled_balanced_accuracy: 0.742 / 0.742; pooled_macro_f1: 0.742 / 0.742; pooled_roc_auc: 0.808 / 0.808

--- Unseen-client generalisation (leave-one-client-out), paired by (held-out client, seed) ---
held-out balanced accuracy, fedavg (a) vs fedprox (b): a=0.7328±0.0743, b=0.7328±0.0743, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
held-out balanced accuracy, pooled (a) vs fedavg (b): a=0.7391±0.0693, b=0.7328±0.0743, diff(b-a)=-0.0063 [95% CI -0.0238, +0.0113], paired t=-0.746 p=0.4647, Wilcoxon W=76.0 p=0.4653, n=20
   Per held-out client (mean over seeds, balanced accuracy):
     method           fedavg  fedprox  pooled
     held_out_client                         
     Cleveland         0.737    0.737   0.742
     Hungary           0.733    0.733   0.738
     LongBeachVA       0.641    0.641   0.643
     Switzerland       0.820    0.820   0.833
   Note: LOCO pairs within a held-out client share that client's test set, so the pairs are not independent across seeds. Treat these p-values as descriptive.

Interpretation guidance: a difference is called significant only if p < 0.05. Even then, with 5 seeds the evidence is weak, and seed-to-seed variance reflects training randomness only. It says nothing about variance across new hospitals or datasets. A non-significant result means no difference was detected at this power, not that the methods are equivalent. Practical significance is judged separately: a difference below 0.01 in a 0-1 metric is negligible even when p < 0.05 (for example, differences of order 1e-6 caused by a tiny mu).
```
