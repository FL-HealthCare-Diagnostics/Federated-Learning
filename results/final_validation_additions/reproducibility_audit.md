# Reproducibility and validity audit

Profile: **full**. Audited 2026-12-20 from the existing artefacts; no training was run.
- **Machine-checked part:** `scripts/communication_and_run_audit.py` checked all 566 run records (265 Heart, 301 ISIC).
  Output: `run_record_audit.csv` (one row per record) and `run_record_audit_summary.json`.
- **Other evidence:** code reading, the integrity reports and in-memory recomputation (scripts in `scripts/`).

## Summary

| # | Check | Result |
|---|---|---|
| 1 | Seeds fixed and consistent | Pass |
| 2 | Official FLamby splits used | Pass |
| 3 | No test data in μ selection | Pass |
| 4 | Local models train on their own client only | Pass |
| 5 | Pooled baseline protocol | Pass, with one undocumented deviation from FLamby's pooled preprocessing (F3) |
| 6 | FedAvg aggregation and participation | Pass |
| 7 | ISIC backbone frozen | Pass |
| 8 | Evaluation uses the saved checkpoints | Pass |
| 9 | LOCO excludes the held-out client | Pass |
| 10 | Data leakage | Pass for this project's own splits; benchmark-level caveats documented |
| 11 | Metric consistency | Pass |
| 12 | Missing classes and small test sets | Known limitation, documented |
| 13 | Software and run metadata | Pass; one recording artefact in 9 records (thread count) |

## Evidence

**1. Seeds.**
- Seeds 0–4 are used for the primary, extended, LOCO, local, pooled and post-hoc sensitivity runs. Seeds 0–2 are
  used for μ selection, both standard and inside LOCO (`run_record_audit_summary.json`, `seeds_by_analysis`).
- `set_seed()` (`src/common/reproducibility.py` l. 26–31) seeds `random`, NumPy and torch, sets the thread count and
  enables `torch.use_deterministic_algorithms(True, warn_only=True)`.
- DataLoader generators are seeded per client (`src/common/federated.py`).
- **Re-run evidence (Heart):** the post-hoc runs `sens_fedavg_s0–4` are independent re-runs of FedAvg. They reproduce
  the primary FedAvg runs bit for bit: per-client balanced accuracy and ECE, and pooled ECE such as
  0.10115084575679831 for seed 0.
- **ISIC:** re-runs differ slightly, because the evaluation schedule changes the dropout RNG stream. This is
  documented in `docs/methodology.md` l. 182.

**2. Official splits.**
- Heart uses FLamby's per-centre train/test files.
- ISIC (`results/isic2019/feature_integrity_report.json`):
  - `train_index_matches_flamby_split_rowwise` and `test_index_matches_flamby_split_rowwise` are both true;
  - 0 images are in both the train and test index;
  - per-client counts are train [9930, 3163, 2691, 1807, 655, 351] and test [2483, 791, 672, 452, 164, 88].
- The pooled training sizes in the records are 486 (Heart) and 18,597 (ISIC).

**3. No test data in μ selection.**
- All 120 Heart and 126 ISIC selection records have `eval_split = "val"`.
- The validation splits are held out from the training data. Re-verified here:
  - Heart: fit/val per client 159/40, 137/35, 24/6 and 68/17, with no index overlap.
  - ISIC: 14,875 fit / 3,722 val. **0 lesions on both sides**, 0 rows assigned to a different client.
- Selection happened before the post-hoc test sensitivity (Heart): μ = 0.001 was selected at 10:14:07
  (`logs/pipeline_full_2026-12-18.log` l. 74), and the first `sens_` run started at 10:29:42.

**4. Local training.** All 20 Heart and 30 ISIC local records have `train_clients` equal to the one client named in
the experiment ID.

**5. Pooled baseline.**
- All clients are included, and the hyperparameters match the configs and FLamby: Heart Adam lr 0.001, batch 4,
  50 epochs; ISIC Adam lr 5e-4, batch 64, 20 epochs.
- **Deviation (F3):**
  - This project standardises every client's Heart features with that client's own training statistics, for all
    methods, including pooled.
  - FLamby's `FedHeartDisease(pooled=True)` instead uses pooled-training statistics, for both pooled training and its
    "Pooled Test" (`third_party/FLamby/flamby/datasets/fed_heart_disease/dataset.py` l. 169–176 and the pooled branch
    of `FedHeartDisease.__init__`).
  - The project's choice keeps the inputs identical across methods, but it is not FLamby's pooled protocol, and it is
    not recorded in `docs/methodology.md` or `docs/flamby_modifications.md`.
  - See `final_experiment_audit.md` F3.

**6. Aggregation and participation.**
- FLamby `FedAvg.perform_round` takes a sample-weighted mean of the client updates, with weight `len(train dataset)`,
  and adds it to every client.
- `src/common/federated.py` asserts that all client models are equal after aggregation.
- All 456 federated records (220 Heart, 236 ISIC; FedAvg and FedProx, all analyses) record "all clients every round".

**7. ISIC backbone frozen.**
- `src/isic2019/feature_extraction.py` l. 68–81: the backbone is `EfficientNet.from_pretrained("efficientnet-b0")`,
  set to `eval()`, with every parameter `requires_grad_(False)`, and features are taken under `torch.inference_mode()`.
- The trained `Head` has 10,248 parameters, all trainable, and these are the only ones.
- `tests/test_data.py::test_isic_head_matches_flamby_baseline_with_frozen_backbone` checks equivalence with FLamby's
  Baseline.
- Feature files: complete, finite, float32, with no all-zero rows (`feature_integrity_report.json`).

**8. Evaluation from checkpoints.**
- 0 checkpoints are missing for the records that name one.
- Earlier in the project, `src/evaluation/client_uncertainty.py` re-ran inference from the checkpoints and reproduced
  all 200 recorded per-client balanced accuracies.
- In this audit, ECE recomputed from the Heart checkpoints matched the records exactly (difference 0.0).

**9. LOCO.**
- Test-time LOCO records (60 Heart, 90 ISIC) have the held-out client in `train_clients` 0 times.
- μ re-selection inside LOCO (96 Heart, 108 ISIC records): the held-out client is in `train_clients` 0 times and among
  the evaluated validation clients 0 times. K = 3 (Heart) and 5 (ISIC).

**10. Leakage.**
- **Heart:** standardisation uses each client's training rows only (`src/heart_disease/data_loader.py` l. 83). One
  train/test identical feature row exists in LongBeachVA. It is kept, because it is part of FLamby's official split
  (`results/data_integrity_report.json`).
- **ISIC:**
  - 2,302 lesions have images in both train and test in the **official** split (3,066 test images). This is a property
    of the benchmark and is kept; `results/isic2019/lesion_disjoint_sensitivity.csv` quantifies its effect.
  - 98 split images are byte-identical to another image.
  - The validation split is lesion-disjoint (verified above).

**11. Metric consistency.**
- FLamby's metrics recomputed from the saved predictions equal the run records: Heart FedAvg pooled accuracy
  0.721260, Cleveland 0.751923; ISIC FedAvg pooled balanced accuracy 0.487435.
- Earlier in the project, the five-seed aggregation was checked against `final_comparison.csv` (agreement within 1e-9).
- The hyperparameters of all 566 records match the configs (`hp_match_config` is true throughout).

**12. Missing classes and small test sets.**
- **Heart Switzerland:**
  - the test set has 1 negative and 15 positives;
  - the training set is all positive;
  - its 6 validation cases are all positive, so its validation balanced accuracy rests on one class.
- **ISIC:** HAM_vidir_modern has a single AK test case, and HAM_vienna_dias a single VASC test case.
- Balanced accuracy averages over the classes present. Bootstrap CIs (`results/client_uncertainty/`) show the
  resulting uncertainty.
- These are limitations of the benchmark, not errors.

**13. Software and metadata.**
- All 566 records: `status = completed`, `profile = full`, torch 2.16.0+cpu, FLamby commit edacf54.
- **Thread-count artefact:** 9 records (5 Heart, 4 ISIC; each is the first run of a fresh process, for example
  `heart_disease_pooled_s0` and `isic2019_fedavg_s0`) record `torch_threads = 10`, while the other 557 record 8.
  - The cause is that `ExperimentRecord.start()` calls `environment_info()` before the training function's
    `set_seed()` sets 8 threads (`src/common/experiments.py` l. 77–79; `reproducibility.py` l. 30).
  - Training therefore ran with 8 threads; only the recorded value is stale.
  - The value is metadata only. (The Heart FedAvg seed-0 run and its re-run, which agree bit for bit, both record 10, so they do not test the thread count.)
  - **Proposed (not applied):** record the thread count after `set_seed`, or note the artefact in the methodology.
