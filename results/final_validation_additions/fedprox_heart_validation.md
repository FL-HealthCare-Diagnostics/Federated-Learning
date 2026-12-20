# Heart FedProx = FedAvg: validation

Profile: **full**. Generated 2026-12-20 by `scripts/heart_fedprox_validation.py` (read-only: checkpoints and run
records in, files in this folder out). No training was run and no existing file was changed.
Machine-readable outputs: `fedprox_heart_validation_checks.json` and `fedprox_heart_checkpoint_comparison.csv`.

## Verdict

**No implementation defect was found.** FedProx is implemented correctly and is active. With the μ selected on
validation data (μ = 0.001), the proximal term is about 10⁻⁶ of the training loss. So FedProx moves the weights by
about 10⁻⁵ and changes no prediction. The results are **numerically close, not identical**:
- the weights and probabilities differ, by about 10⁻⁵;
- every metric computed from predicted labels is exactly identical;
- ECE differs by 2.5 × 10⁻⁶.

FLamby's own published benchmark shows the same thing, independently (check 8).

## Checks

| # | Question | Evidence | Result |
|---|---|---|---|
| 1 | Is the proximal term in the local objective? | `third_party/FLamby/flamby/strategies/fed_prox.py`: `FedProx(FedAvg)` overrides only `_local_optimization`. It calls `_prox_local_train` (`utils.py` l. 235–285), which adds `mu/2 * compute_model_diff_squared_norm(model_initial, self.model)` to the loss before `backward()`. `src/common/federated.py` builds `FedProx` when the strategy is fedprox. | Yes |
| 2 | Does the gradient reach the local weights? | `compute_model_diff_squared_norm` (`utils.py` l. 407–419) is `sum(torch.sum((t1 - t2)**2))` with no `detach`/`no_grad`. Numerical check: backward of μ/2‖w − w_t‖² gives exactly μ(w − w_t); maximum absolute error **0.0**. | Yes |
| 3 | Is the reference global model copied and kept fixed? | `model_initial = copy.deepcopy(self.model)` at the start of local training. It is never passed to the optimizer. The check confirmed the reference parameters are bit-identical after `backward()`. | Yes |
| 4 | Do all clients start each round from the aggregated model? | `FedAvg.perform_round`: each client's parameters are reset to their pre-round values, then the sample-weighted mean update is added to every client (`_update_params`). `src/common/federated.py` also asserts that all client models are equal after aggregation. | Yes |
| 5 | Which μ was actually used? | Every primary FedProx run record has `"mu": 0.001` and `hyperparameters.mu = 0.001`. `fedprox_selected_mu.json`: selected 0.001. | μ = 0.001 |
| 6 | Why was such a small μ selected? | Validation score of FedAvg and of FedProx with μ = 0.001, 0.01 and 0.1 is **bit-identical** in all 3 selection seeds (`mu_selection.csv`). It is lower or equal for μ = 1, and lower for μ ≥ 10 (mean client validation balanced accuracy: 0.6786 for μ ≤ 0.1, 0.6767 at μ = 1, 0.6725, 0.5773 and 0.5384 at μ = 10, 100, 1000). Ties go to the smaller μ. So the boundary rule extended the grid downward 3 times, its pre-specified maximum (`logs/pipeline_full_2026-12-18.log` l. 62–74), and it stopped at 0.001. | The validation data preferred μ → 0, that is, FedAvg |
| 7 | Is the effect only too small? | The pilot's median squared end-of-round drift is D = 0.001971, so the typical drift is ‖w − w_t‖ ≈ 0.0444. At μ = 0.001:<br>• the proximal gradient norm is ≈ 4.4 × 10⁻⁵;<br>• the per-step weight change (lr = 0.001) is ≈ 4.4 × 10⁻⁸;<br>• the proximal term is ≈ 9.9 × 10⁻⁷, which is 1.6 × 10⁻⁶ of the median training loss (0.6175). | Yes, it is negligible by construction |
| 8 | Is this specific to this project? | In FLamby's own benchmark (`third_party/FLamby/flamby/results/results_benchmark_fed_heart_disease/*.csv`, seeds 42–46), **FedProx100 with μ = 0.01 equals FedAvg100 in all 25 seed × test entries** (maximum difference 0.0). | No, FLamby shows the same |
| 9 | Is FedProx able to change results at all? | Post-hoc test sensitivity (`mu_sensitivity_posthoc_test.csv`, descriptive only, not used for selection): pooled balanced accuracy is 0.7219 for μ ≤ 0.1, then 0.7180, 0.7029, 0.5725 and 0.5202 for μ = 1, 10, 100 and 1000. | Yes; the term is active |

## Exact or merely close? (5 seeds, checkpoints of the primary 15-round runs)

| Seed | Max \|Δw\| | ‖Δw‖ / ‖w‖ | Max \|Δp\| on test | Prediction flips (254 test cases) | Closest test probability to 0.5 | Round-0 train-loss Δ | Max train-loss Δ over rounds |
|---|---|---|---|---|---|---|---|
| 0 | 7.63e-6 | 2.88e-5 | 1.27e-5 | 0 | 1.96e-4 | 0 | 4.35e-6 |
| 1 | 7.93e-6 | 2.77e-5 | 1.21e-5 | 0 | 1.11e-3 | 0 | 3.45e-6 |
| 2 | 8.81e-6 | 3.21e-5 | 1.64e-5 | 0 | 3.26e-4 | 0 | 4.05e-6 |
| 3 | 7.26e-6 | 2.64e-5 | 1.41e-5 | 0 | 1.20e-3 | 0 | 4.38e-6 |
| 4 | 7.54e-6 | 2.04e-5 | 1.53e-5 | 0 | 2.59e-3 | 0 | 3.29e-6 |

- **Parameters:** close, not identical (relative difference about 3 × 10⁻⁵).
- **Probabilities:** close (≤ 1.7 × 10⁻⁵).
- **Predicted labels:** identical. No test probability is closer to 0.5 than the largest probability change, so no label
  can flip.
- **Metrics:**
  - Every label-based metric is exactly identical in the run records: balanced accuracy, F1, precision, recall and
    confusion matrices.
  - ROC-AUC is identical because the ranking is unchanged.
  - Only ECE, which uses the probabilities, moves, by 2.5 × 10⁻⁶. See `ece_statistical_revalidation.md`.
- **Same starting point:** round-0 losses are identical, so both methods start from the same initial model and see
  the same data order.

## Proposed actions (none applied)

- **No code fix is needed.**
- **Documentation:** the report could state explicitly that FedProx at the validation-selected μ reduces to FedAvg on
  Heart, and that FLamby's own benchmark (μ = 0.01) shows the same.
- **No retraining is warranted.** The selected μ must not be changed post hoc, because that would select on test data.
  The existing post-hoc sensitivity already shows how larger μ behaves.
