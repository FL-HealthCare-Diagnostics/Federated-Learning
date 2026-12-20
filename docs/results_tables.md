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

### Phase 4: heterogeneity (training data)

| client | n_train | class_distribution | jsd_vs_pooled | jsd_vs_rest | feature_mmd2_vs_pooled | feature_centroid_cosine_distance | notes |
|---|---|---|---|---|---|---|---|
| BCN | 9930 | MEL=0.230; NV=0.339; BCC=0.226; AK=0.061; BKL=0.093; DF=0.010; VASC=0.009; SCC=0.033 | 0.0215 | 0.1125 | 0.0106 | 0.0233 | NaN |
| HAM_vidir_molemax | 3163 | MEL=0.006; NV=0.941; BCC=0.001; AK=0.000; BKL=0.030; DF=0.007; VASC=0.014; SCC=0.000 | 0.2422 | 0.3154 | 0.0419 | 0.0671 | NaN |
| HAM_vidir_modern | 2691 | MEL=0.198; NV=0.546; BCC=0.065; AK=0.007; BKL=0.141; DF=0.015; VASC=0.024; SCC=0.004 | 0.0310 | 0.0400 | 0.0150 | 0.0260 | NaN |
| HAM_rosendahl | 1807 | MEL=0.153; NV=0.359; BCC=0.123; AK=0.048; BKL=0.225; DF=0.011; VASC=0.002; SCC=0.080 | 0.0378 | 0.0480 | 0.0368 | 0.0595 | NaN |
| MSK4 | 655 | MEL=0.253; NV=0.533; BCC=0.000; AK=0.000; BKL=0.214; DF=0.000; VASC=0.000; SCC=0.000 | 0.1328 | 0.1386 | 0.0759 | 0.1487 | NaN |
| HAM_vienna_dias | 351 | MEL=0.165; NV=0.786; BCC=0.014; AK=0.000; BKL=0.017; DF=0.011; VASC=0.006; SCC=0.000 | 0.1276 | 0.1311 | 0.0415 | 0.0785 | NaN |

MMD² noise floor (two random pooled halves): 0.0005

### FedProx μ selection (validation only)

Pilot: median drift D=2.96, loss L=7.507, μ_ref=5.072, stability cap μ ≤ 100. Final grid [0.01, 0.1, 1.0, 10.0, 100.0]. **Selected μ = 1**.

| strategy | mu | val_client_mean_balanced_accuracy (mean) | val_client_mean_balanced_accuracy (std) | val_client_worst_balanced_accuracy (mean) | val_client_worst_balanced_accuracy (std) |
|---|---|---|---|---|---|
| fedavg | NaN | 0.5025 | 0.0242 | 0.2838 | 0.0370 |
| fedprox | 0.0100 | 0.5027 | 0.0237 | 0.2830 | 0.0358 |
| fedprox | 0.1000 | 0.5076 | 0.0268 | 0.2928 | 0.0411 |
| fedprox | 1.0000 | 0.5103 | 0.0291 | 0.3178 | 0.0304 |
| fedprox | 10.0000 | 0.4488 | 0.0406 | 0.2729 | 0.0088 |
| fedprox | 100.0000 | 0.1922 | 0.0392 | 0.1121 | 0.0734 |

## Phase 9: final comparison (mean ± SD over seeds; test set)

| dataset | strategy | n_runs | pooled_balanced_accuracy | pooled_macro_f1 | pooled_roc_auc | pooled_ece | client_mean_balanced_accuracy | client_std_balanced_accuracy | worst_client_balanced_accuracy | worst_client_balanced_accuracy_most_frequent_client | worst_client_roc_auc | runtime_seconds | estimated_communication_MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fed-HeartDisease | Pooled | 5 | 0.727 ± 0.002 | 0.727 ± 0.002 | 0.803 ± 0.000 | 0.056 ± 0.003 | 0.771 ± 0.001 | 0.070 ± 0.000 | 0.671 ± 0.000 | LongBeachVA | 0.742 ± 0.004 | 5.830 ± 1.810 | NaN |
| Fed-HeartDisease | FedAvg | 5 | 0.722 ± 0.017 | 0.720 ± 0.016 | 0.789 ± 0.013 | 0.078 ± 0.015 | 0.748 ± 0.017 | 0.066 ± 0.019 | 0.659 ± 0.044 | LongBeachVA | 0.719 ± 0.016 | 3.125 ± 0.602 | 0.0067 |
| Fed-HeartDisease | FedProx(mu=0.001) | 5 | 0.722 ± 0.017 | 0.720 ± 0.016 | 0.789 ± 0.013 | 0.078 ± 0.015 | 0.748 ± 0.017 | 0.066 ± 0.019 | 0.659 ± 0.044 | LongBeachVA | 0.719 ± 0.016 | 4.958 ± 0.720 | 0.0067 |
| Fed-HeartDisease | Local (own client) | 5 | Not applicable | Not applicable | Not applicable | Not applicable | 0.628 ± 0.014 | 0.134 ± 0.021 | 0.433 ± 0.062 | Switzerland | 0.397 ± 0.227 | Not applicable | NaN |
| Fed-ISIC2019 | Pooled | 5 | 0.548 ± 0.007 | 0.436 ± 0.011 | 0.891 ± 0.002 | 0.109 ± 0.010 | 0.565 ± 0.008 | 0.097 ± 0.004 | 0.450 ± 0.022 | HAM_rosendahl | 0.723 ± 0.006 | 30.823 ± 1.064 | NaN |
| Fed-ISIC2019 | FedAvg | 5 | 0.487 ± 0.022 | 0.392 ± 0.031 | 0.868 ± 0.003 | 0.077 ± 0.023 | 0.540 ± 0.032 | 0.104 ± 0.008 | 0.406 ± 0.040 | HAM_rosendahl | 0.696 ± 0.020 | 33.178 ± 6.713 | 4.4271 |
| Fed-ISIC2019 | FedProx(mu=1) | 5 | 0.481 ± 0.023 | 0.386 ± 0.036 | 0.863 ± 0.004 | 0.082 ± 0.028 | 0.542 ± 0.025 | 0.116 ± 0.011 | 0.390 ± 0.035 | HAM_rosendahl | 0.689 ± 0.018 | 28.518 ± 0.517 | 4.4271 |
| Fed-ISIC2019 | Local (own client) | 5 | Not applicable | Not applicable | Not applicable | Not applicable | 0.533 ± 0.004 | 0.121 ± 0.008 | 0.345 ± 0.022 | HAM_vienna_dias | 0.740 ± 0.027 | Not applicable | NaN |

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
| Fed-ISIC2019 | Pooled | BCN | 2483 | 0.495 ± 0.008 | 0.870 |
| Fed-ISIC2019 | Pooled | HAM_vidir_molemax | 791 | 0.706 ± 0.011 | 0.918 |
| Fed-ISIC2019 | Pooled | HAM_vidir_modern | 672 | 0.529 ± 0.014 | 0.898 |
| Fed-ISIC2019 | Pooled | HAM_rosendahl | 452 | 0.450 ± 0.019 | 0.829 |
| Fed-ISIC2019 | Pooled | MSK4 | 164 | 0.523 ± 0.009 | 0.723 |
| Fed-ISIC2019 | Pooled | HAM_vienna_dias | 88 | 0.688 ± 0.014 | 0.881 |
| Fed-ISIC2019 | FedAvg | BCN | 2483 | 0.462 ± 0.022 | 0.861 |
| Fed-ISIC2019 | FedAvg | HAM_vidir_molemax | 791 | 0.649 ± 0.018 | 0.884 |
| Fed-ISIC2019 | FedAvg | HAM_vidir_modern | 672 | 0.590 ± 0.074 | 0.894 |
| Fed-ISIC2019 | FedAvg | HAM_rosendahl | 452 | 0.426 ± 0.033 | 0.830 |
| Fed-ISIC2019 | FedAvg | MSK4 | 164 | 0.442 ± 0.046 | 0.696 |
| Fed-ISIC2019 | FedAvg | HAM_vienna_dias | 88 | 0.669 ± 0.024 | 0.853 |
| Fed-ISIC2019 | FedProx(mu=1) | BCN | 2483 | 0.457 ± 0.022 | 0.856 |
| Fed-ISIC2019 | FedProx(mu=1) | HAM_vidir_molemax | 791 | 0.637 ± 0.020 | 0.884 |
| Fed-ISIC2019 | FedProx(mu=1) | HAM_vidir_modern | 672 | 0.635 ± 0.059 | 0.889 |
| Fed-ISIC2019 | FedProx(mu=1) | HAM_rosendahl | 452 | 0.414 ± 0.030 | 0.827 |
| Fed-ISIC2019 | FedProx(mu=1) | MSK4 | 164 | 0.422 ± 0.049 | 0.689 |
| Fed-ISIC2019 | FedProx(mu=1) | HAM_vienna_dias | 88 | 0.688 ± 0.018 | 0.851 |
| Fed-ISIC2019 | Local (own client) | BCN | 2483 | 0.514 ± 0.010 | 0.873 |
| Fed-ISIC2019 | Local (own client) | HAM_rosendahl | 452 | 0.440 ± 0.012 | 0.856 |
| Fed-ISIC2019 | Local (own client) | HAM_vidir_modern | 672 | 0.567 ± 0.005 | 0.905 |
| Fed-ISIC2019 | Local (own client) | HAM_vidir_molemax | 791 | 0.720 ± 0.021 | 0.921 |
| Fed-ISIC2019 | Local (own client) | HAM_vienna_dias | 88 | 0.345 ± 0.019 | 0.740 |
| Fed-ISIC2019 | Local (own client) | MSK4 | 164 | 0.615 ± 0.019 | 0.779 |

## Phase 7: Fed-HeartDisease unseen-client (LOCO) balanced accuracy

| held_out_client | fedavg | fedprox | pooled |
|---|---|---|---|
| Cleveland | 0.737 ± 0.032 | 0.737 ± 0.032 | 0.742 ± 0.01 |
| Hungary | 0.733 ± 0.034 | 0.733 ± 0.034 | 0.738 ± 0.004 |
| LongBeachVA | 0.641 ± 0.039 | 0.641 ± 0.039 | 0.643 ± 0.0 |
| Switzerland | 0.82 ± 0.051 | 0.82 ± 0.051 | 0.833 ± 0.0 |

## Phase 7: Fed-ISIC2019 unseen-client (LOCO) balanced accuracy

| held_out_client | fedavg | fedprox | pooled |
|---|---|---|---|
| BCN | 0.274 ± 0.017 | 0.274 ± 0.017 | 0.319 ± 0.009 |
| HAM_rosendahl | 0.375 ± 0.018 | 0.373 ± 0.023 | 0.395 ± 0.025 |
| HAM_vidir_modern | 0.594 ± 0.067 | 0.588 ± 0.061 | 0.579 ± 0.063 |
| HAM_vidir_molemax | 0.541 ± 0.026 | 0.541 ± 0.026 | 0.572 ± 0.014 |
| HAM_vienna_dias | 0.634 ± 0.008 | 0.634 ± 0.008 | 0.723 ± 0.054 |
| MSK4 | 0.384 ± 0.049 | 0.368 ± 0.046 | 0.349 ± 0.042 |

## Phase 8: estimated communication cost (C = 2RKdb, b = 4 bytes; not measured traffic)

| dataset | analysis | strategy | rounds_R | clients_per_round_K | transmitted_parameters_d | estimated_total_MB |
|---|---|---|---|---|---|---|
| Fed-HeartDisease | primary (FLamby budget) | FedAvg | 15 | 4 | 14 | 0.0067 |
| Fed-HeartDisease | primary (FLamby budget) | FedProx(mu=0.001) | 15 | 4 | 14 | 0.0067 |
| Fed-HeartDisease | secondary (extended rounds) | FedAvg | 100 | 4 | 14 | 0.0448 |
| Fed-HeartDisease | secondary (extended rounds) | FedProx(mu=0.001) | 100 | 4 | 14 | 0.0448 |
| Fed-ISIC2019 | primary (FLamby budget) | FedAvg | 9 | 6 | 10248 | 4.4271 |
| Fed-ISIC2019 | primary (FLamby budget) | FedProx(mu=1) | 9 | 6 | 10248 | 4.4271 |
| Fed-ISIC2019 | secondary (extended rounds) | FedAvg | 50 | 6 | 10248 | 24.5952 |
| Fed-ISIC2019 | secondary (extended rounds) | FedProx(mu=1) | 50 | 6 | 10248 | 24.5952 |
| Fed-ISIC2019 | hypothetical: full EfficientNet-B0 fine-tuning (not run) | FedAvg or FedProx | 9 | 6 | 4017796 | 1735.6879 |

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

## Phase 10: Fed-ISIC2019 membership-inference attack AUC (loss threshold; 0.5 = no signal)

| method | mean | std | count |
|---|---|---|---|
| FedAvg | 0.5049 | 0.0010 | 5 |
| FedProx(mu=1) | 0.5027 | 0.0010 | 5 |
| Pooled | 0.5089 | 0.0007 | 5 |

## POST-HOC (descriptive, test set): Fed-ISIC2019 μ sensitivity, mean over seeds

| mu | pooled_balanced_accuracy | client_mean_balanced_accuracy | worst_client_balanced_accuracy | client_std_balanced_accuracy |
|---|---|---|---|---|
| 0.0000 | 0.4808 | 0.5392 | 0.3895 | 0.1209 |
| 0.0100 | 0.4807 | 0.5392 | 0.3893 | 0.1209 |
| 0.1000 | 0.4815 | 0.5386 | 0.3864 | 0.1213 |
| 1.0000 | 0.4781 | 0.5347 | 0.3897 | 0.1201 |
| 10.0000 | 0.4067 | 0.4693 | 0.3339 | 0.1108 |
| 100.0000 | 0.2050 | 0.2240 | 0.1228 | 0.0852 |

## Phase 9: statistical analysis (verbatim)

```
=== Fed-HeartDisease: FedAvg (a) vs FedProx mu=0.001 (b), paired by seed (n=5) ===
mu was selected on validation data held out from the training sets (see results/heart_disease/fedprox_selected_mu.json). Test data was not used for any selection.

Balanced accuracy (pooled test): a=0.7219±0.0167, b=0.7219±0.0167, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
Macro F1 (pooled test): a=0.7204±0.0163, b=0.7204±0.0163, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
ROC-AUC (pooled test): a=0.7892±0.0130, b=0.7892±0.0130, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
ECE (pooled test): a=0.0779±0.0146, b=0.0779±0.0146, diff(b-a)=+2.532e-06 [95% CI +1.557e-06, +3.506e-06], paired t=7.213 p=0.0020, Wilcoxon W=0.0 p=0.0625, n=5
Mean client balanced accuracy: a=0.7478±0.0172, b=0.7478±0.0172, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
Std of client balanced accuracy (lower = more uniform): a=0.0663±0.0195, b=0.0663±0.0195, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
Worst-client balanced accuracy: a=0.6586±0.0439, b=0.6586±0.0439, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
Worst-client ROC-AUC (clients with defined AUC): a=0.7189±0.0160, b=0.7189±0.0160, diff(b-a)=+0.0000 (identical in every pair to within 1e-6; no test)
Run time incl. per-round evaluation (s): a=3.1254±0.6021, b=4.9584±0.7203, diff(b-a)=+1.8330 [95% CI +0.9183, +2.7477], paired t=5.564 p=0.0051, Wilcoxon W=0.0 p=0.0625, n=5
   Summary: identical in every seed pair (to within 1e-6): Balanced accuracy (pooled test); Macro F1 (pooled test); ROC-AUC (pooled test); Mean client balanced accuracy; Std of client balanced accuracy (lower = more uniform); Worst-client balanced accuracy; Worst-client ROC-AUC (clients with defined AUC).
   ECE (pooled test) has a very small numerical difference: mean diff(b-a)=+2.532e-06, 95% CI [+1.557e-06, +3.506e-06] (entirely above zero: FedProx is higher); paired t p=0.0020; exact Wilcoxon p=0.0625 (the smallest attainable with n=5 is 0.0625). This is far below the 0.01 practical-significance threshold.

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
ECE (pooled test): a=0.0596±0.0105, b=0.0596±0.0105, diff(b-a)=-1.006e-07 (identical in every pair to within 1e-6; no test)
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


=== Fed-ISIC2019: FedAvg (a) vs FedProx mu=1 (b), paired by seed (n=5) ===
mu was selected on validation data held out from the training sets (see results/isic2019/fedprox_selected_mu.json). Test data was not used for any selection.

Balanced accuracy (pooled test): a=0.4874±0.0223, b=0.4809±0.0233, diff(b-a)=-0.0065 [95% CI -0.0150, +0.0019], paired t=-2.141 p=0.0989, Wilcoxon W=1.0 p=0.1250, n=5
Macro F1 (pooled test): a=0.3917±0.0307, b=0.3861±0.0364, diff(b-a)=-0.0055 [95% CI -0.0143, +0.0033], paired t=-1.747 p=0.1556, Wilcoxon W=2.0 p=0.1875, n=5
ROC-AUC (pooled test): a=0.8684±0.0035, b=0.8630±0.0035, diff(b-a)=-0.0054 [95% CI -0.0066, -0.0042], paired t=-12.498 p=0.0002, Wilcoxon W=0.0 p=0.0625, n=5
ECE (pooled test): a=0.0766±0.0230, b=0.0822±0.0281, diff(b-a)=+0.0056 [95% CI -0.0061, +0.0172], paired t=1.325 p=0.2557, Wilcoxon W=3.0 p=0.3125, n=5
Mean client balanced accuracy: a=0.5398±0.0318, b=0.5421±0.0247, diff(b-a)=+0.0023 [95% CI -0.0194, +0.0240], paired t=0.296 p=0.7819, Wilcoxon W=6.0 p=0.8125, n=5
Std of client balanced accuracy (lower = more uniform): a=0.1039±0.0076, b=0.1164±0.0111, diff(b-a)=+0.0125 [95% CI +0.0002, +0.0247], paired t=2.829 p=0.0474, Wilcoxon W=1.0 p=0.1250, n=5
Worst-client balanced accuracy: a=0.4062±0.0399, b=0.3900±0.0355, diff(b-a)=-0.0162 [95% CI -0.0543, +0.0219], paired t=-1.178 p=0.3042, Wilcoxon W=3.0 p=0.3125, n=5
Worst-client ROC-AUC (clients with defined AUC): a=0.6961±0.0201, b=0.6894±0.0181, diff(b-a)=-0.0067 [95% CI -0.0141, +0.0008], paired t=-2.482 p=0.0681, Wilcoxon W=1.0 p=0.1250, n=5
Run time incl. per-round evaluation (s): a=33.1780±6.7130, b=28.5184±0.5167, diff(b-a)=-4.6596 [95% CI -13.3931, +4.0739], paired t=-1.481 p=0.2126, Wilcoxon W=3.0 p=0.3125, n=5

--- Context: Pooled (a) vs FedAvg (b), paired by seed (same initial weights) ---
Balanced accuracy (pooled test): a=0.5484±0.0069, b=0.4874±0.0223, diff(b-a)=-0.0609 [95% CI -0.0955, -0.0264], paired t=-4.891 p=0.0081, Wilcoxon W=0.0 p=0.0625, n=5
Macro F1 (pooled test): a=0.4362±0.0110, b=0.3917±0.0307, diff(b-a)=-0.0445 [95% CI -0.0944, +0.0055], paired t=-2.472 p=0.0688, Wilcoxon W=0.0 p=0.0625, n=5
ROC-AUC (pooled test): a=0.8912±0.0020, b=0.8684±0.0035, diff(b-a)=-0.0229 [95% CI -0.0286, -0.0171], paired t=-11.029 p=0.0004, Wilcoxon W=0.0 p=0.0625, n=5
ECE (pooled test): a=0.1092±0.0097, b=0.0766±0.0230, diff(b-a)=-0.0325 [95% CI -0.0704, +0.0053], paired t=-2.386 p=0.0755, Wilcoxon W=1.0 p=0.1250, n=5
Mean client balanced accuracy: a=0.5649±0.0084, b=0.5398±0.0318, diff(b-a)=-0.0252 [95% CI -0.0689, +0.0186], paired t=-1.598 p=0.1854, Wilcoxon W=2.0 p=0.1875, n=5
Std of client balanced accuracy (lower = more uniform): a=0.0974±0.0035, b=0.1039±0.0076, diff(b-a)=+0.0065 [95% CI -0.0042, +0.0172], paired t=1.688 p=0.1667, Wilcoxon W=2.0 p=0.1875, n=5
Worst-client balanced accuracy: a=0.4496±0.0216, b=0.4062±0.0399, diff(b-a)=-0.0434 [95% CI -0.0914, +0.0045], paired t=-2.516 p=0.0657, Wilcoxon W=1.0 p=0.1250, n=5

--- Secondary (pre-specified): extended training, R=50 rounds, paired by seed (n=5) ---
Balanced accuracy (pooled test): a=0.5160±0.0099, b=0.5131±0.0109, diff(b-a)=-0.0029 [95% CI -0.0125, +0.0068], paired t=-0.826 p=0.4551, Wilcoxon W=5.0 p=0.6250, n=5
Macro F1 (pooled test): a=0.4272±0.0119, b=0.4256±0.0123, diff(b-a)=-0.0016 [95% CI -0.0084, +0.0052], paired t=-0.651 p=0.5505, Wilcoxon W=4.0 p=0.4375, n=5
ROC-AUC (pooled test): a=0.8825±0.0028, b=0.8809±0.0027, diff(b-a)=-0.0017 [95% CI -0.0022, -0.0011], paired t=-7.773 p=0.0015, Wilcoxon W=0.0 p=0.0625, n=5
ECE (pooled test): a=0.0625±0.0098, b=0.0712±0.0082, diff(b-a)=+0.0087 [95% CI +0.0062, +0.0112], paired t=9.669 p=0.0006, Wilcoxon W=0.0 p=0.0625, n=5
Mean client balanced accuracy: a=0.5609±0.0076, b=0.5604±0.0132, diff(b-a)=-0.0005 [95% CI -0.0209, +0.0199], paired t=-0.068 p=0.9489, Wilcoxon W=6.0 p=0.8125, n=5
Std of client balanced accuracy (lower = more uniform): a=0.1231±0.0104, b=0.1243±0.0074, diff(b-a)=+0.0012 [95% CI -0.0138, +0.0162], paired t=0.216 p=0.8393, Wilcoxon W=6.0 p=0.8125, n=5
Worst-client balanced accuracy: a=0.4155±0.0207, b=0.4113±0.0209, diff(b-a)=-0.0043 [95% CI -0.0104, +0.0018], paired t=-1.956 p=0.1222, Wilcoxon W=2.0 p=0.1875, n=5
Worst-client ROC-AUC (clients with defined AUC): a=0.6951±0.0156, b=0.6945±0.0145, diff(b-a)=-0.0007 [95% CI -0.0029, +0.0016], paired t=-0.828 p=0.4540, Wilcoxon W=6.0 p=0.8125, n=5
   Extended-round values (FedAvg / FedProx means): pooled_balanced_accuracy: 0.516 / 0.513; pooled_macro_f1: 0.427 / 0.426; pooled_roc_auc: 0.883 / 0.881

--- Unseen-client generalisation (leave-one-client-out), paired by (held-out client, seed) ---
held-out balanced accuracy, fedavg (a) vs fedprox (b): a=0.4670±0.1368, b=0.4630±0.1376, diff(b-a)=-0.0040 [95% CI -0.0096, +0.0017], paired t=-1.437 p=0.1615, Wilcoxon W=78.0 p=0.1924, n=30
held-out balanced accuracy, pooled (a) vs fedavg (b): a=0.4894±0.1525, b=0.4670±0.1368, diff(b-a)=-0.0224 [95% CI -0.0483, +0.0035], paired t=-1.769 p=0.0875, Wilcoxon W=108.0 p=0.0093, n=30
   Per held-out client (mean over seeds, balanced accuracy):
     method             fedavg  fedprox  pooled
     held_out_client                           
     BCN                 0.274    0.274   0.319
     HAM_rosendahl       0.375    0.373   0.395
     HAM_vidir_modern    0.594    0.588   0.579
     HAM_vidir_molemax   0.541    0.541   0.572
     HAM_vienna_dias     0.634    0.634   0.723
     MSK4                0.384    0.368   0.349
   Note: LOCO pairs within a held-out client share that client's test set, so the pairs are not independent across seeds. Treat these p-values as descriptive.

Interpretation guidance: a difference is called significant only if p < 0.05. Even then, with 5 seeds the evidence is weak, and seed-to-seed variance reflects training randomness only. It says nothing about variance across new hospitals or datasets. A non-significant result means no difference was detected at this power, not that the methods are equivalent. Practical significance is judged separately: a difference below 0.01 in a 0-1 metric is negligible even when p < 0.05 (for example, differences of order 1e-6 caused by a tiny mu).
```
