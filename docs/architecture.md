# Architecture

```
main.py                         stage orchestrator: prerequisites, status file, resumable stages
configs/{heart,isic}_config.json  all hyperparameters, seeds and profiles (smoke / dev / full)
scripts/
  setup_environment.ps1         create .venv, CPU torch, FLamby at the pinned commit
  download_datasets.ps1         run download_heart.py and download_isic2019.py (verified, resumable)
  run_pipeline.ps1              run the tests, then `main.py all` (refuses to start a duplicate)
  smoke_test.ps1                every stage at a tiny budget (results/_smoke)
src/
  common/
    config.py                   paths, profiles, atomic JSON writes
    reproducibility.py          seeding, environment snapshot, ExperimentRecord (skip when completed)
    metrics.py                  binary/multiclass metrics, ECE, client summaries
    divergence.py               JSD, SMD, MMD²
    task.py                     Task abstraction (one per dataset), prediction, evaluation
    training.py                 pooled and local training (FLamby train_single_centric protocol)
    federated.py                FLamby FedAvg/FedProx driven round by round, with logging
    experiments.py              baselines, μ pilot and selection, FL comparison, LOCO, μ sensitivity
  heart_disease/                data_loader (FLamby + per-client standardisation), preprocessing
                                (integrity checks), heterogeneity
  isic2019/                     preprocessing (FLamby resize and colour constancy, integrity),
                                feature_extraction (frozen EfficientNet-B0), data_loader (feature Task, Head),
                                heterogeneity
  evaluation/                   evaluate (Phase 7 tables), communication_cost (Phase 8), compare (Phase 9),
                                membership_inference (Phase 10)
  visualization/                style, heterogeneity_plots, convergence_plots, performance_plots
tests/                          unit and integration tests (pytest)
third_party/FLamby              FLamby at commit edacf54 (git-ignored; see docs/flamby_modifications.md)
data/raw/{heart,isic2019}       verified raw downloads plus download_manifest.json (read-only)
data/processed/isic2019         preprocessed images, FL metadata, cached features
data/partitions                 validation splits and ISIC centre names
results/                        all outputs (see README)
checkpoints/                    final model state_dicts (git-ignored)
logs/                           pipeline and download logs
```

## Data flow
1. Downloads are verified (MD5/CRC, sizes, SHA-256 manifest) and land in `data/raw`.
2. `integrity`: FLamby preprocessing and validation, writing `results/data_integrity_report.json`.
   Dependent stages refuse to run unless this stage passed.
3. `features` (ISIC only): a frozen backbone produces 1 unaugmented view, 1 test view and 10 augmented views
   (memmapped `.npy`, resumable per batch).
4. A `Task` per dataset exposes per-client train, evaluation and test datasets, the model factory, the loss
   and the metrics. All protocols in `experiments.py` work on any Task, so no training loop is duplicated.
5. Every experiment is written to `results/<dataset>/runs/<id>.json`. Phase 7-9 tables are built only from
   these records.

## Simulation of federated learning
Clients are trained sequentially in one process. Each client owns its DataLoader and optimizer state, and
the server sees only parameter updates (FLamby's `_Model` and strategy classes). This simulates the protocol;
it is not a distributed deployment, and there is no networking, secure aggregation or differential privacy.
