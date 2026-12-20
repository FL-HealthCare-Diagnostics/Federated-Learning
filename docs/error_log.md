# Error and resolution log

| Date | Error | Root cause | Resolution |
|---|---|---|---|
| 2026-12-18 | `MASTER_IMPLEMENTATION_PROMPT.md` not found | File absent from the workspace | Stopped and asked the user, who supplied the file |
| 2026-12-18 | `AttributeError: np.NaN was removed` in the FLamby heart loader | NumPy 2 removed the alias | `np.NaN` changed to `np.nan` (same value), recorded in flamby_modifications.md |
| 2026-12-18 | FLamby's ISIC URL returns a 395-byte HTML page | Files moved to `isic-archive.s3.amazonaws.com/challenges/2019/` | Downloader uses the new official location |
| 2026-12-18 | `albumentations has no attribute Flip` | albumentations 2.x removed APIs that FLamby uses | Pinned albumentations 1.3.1 (FLamby era) |
| 2026-12-18 | `flamby.strategies` import needs opacus and tensorboard | FLamby imports both at module level | Installed both (DP is not used) |
| 2026-12-18 | μ grid up to 1e7 in the smoke run; full-budget heart grid up to 1e4 | Drift-based grid rule had no stability limit; SGD with lr·μ > 1 overshoots | Grid capped at μ ≤ 1/lr, before any test result was seen |
| 2026-12-18 | Best μ on the lower grid edge | Grid did not bracket the optimum | Pre-set boundary-extension rule (validation only, at most 3 decades) |
| 2026-12-18 | Tests: StopIteration and checkpoint path in tests | Test re-implementation lacked FLamby's iterator reset; the profile subfolder was missing from the test path | Fixed the tests (the pipeline code was correct) |
| 2026-12-18 | `UnicodeEncodeError` in an edit script; `convergence_plots.py` truncated | `Path.write_text` defaulted to cp1252 on a "μ" character | File restored in full; scripts now write UTF-8 explicitly |
| 2026-12-18 | ISIC integrity: HAM10000 metadata not found | The file sits in `fed_isic2019/`, not in `dataset_creation_scripts/` | Path corrected, matching FLamby's `parent_script_directory` |
| 2026-12-18 | ISIC integrity: 13,232 images without a reproduced centre | pandas 3 `astype(str)` keeps NaN, whereas FLamby-era pandas gave "nan" | NaN mapped to "nan" explicitly; all 23,247 images then map one-to-one |
| 2026-12-18 | Paired t-test p = 0.002 on ECE differences of about 2e-6 | A real but negligible systematic effect of μ = 0.001 | Kept the test and added a practical-significance rule (|diff| < 0.01 is negligible) |
| 2026-12-18 | Smoke script exited with code 1 at the figures stage | The figures stage requires heterogeneity, which was missing from the smoke list | Added heterogeneity to `smoke_test.ps1` (the prerequisite guard worked as intended) |

## 2026-12-18: ISIC post-hoc μ-sensitivity runs do not reproduce the primary runs exactly (explained, not a bug in pairing)
- **Observation:** at the same seeds, the sensitivity run with μ = 0 (FedAvg) gives pooled-test balanced accuracy
  0.481 vs 0.487 in the primary FedAvg runs. With μ = 1 it gives 0.478 vs 0.481.
- **Cause (verified):**
  - Iterating any torch DataLoader, even an unshuffled one, draws a base seed from torch's global RNG.
  - Primary runs evaluate after every round (log_every = 1). The sensitivity runs evaluate only at the end.
  - The global RNG therefore advances differently, and the ISIC head's Dropout(0.2) masks differ.
  - Heart's model has no dropout and is unaffected.
- **Impact:**
  - Every comparison stays exactly paired, because both arms of each analysis use the same evaluation schedule.
  - The gap (0.003–0.006) is an empirical estimate of ISIC training-noise sensitivity.
- **Action:**
  - Documented in FINAL_PROJECT_REPORT.md section 6.5.
  - Code not changed, so completed runs stay reproducible.
  - For future work, wrapping evaluation in `torch.random.fork_rng()` would make training independent of the
    logging schedule.
