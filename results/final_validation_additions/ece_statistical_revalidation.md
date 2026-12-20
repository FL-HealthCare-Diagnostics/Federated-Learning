# Heart ECE, FedAvg vs FedProx: statistical revalidation

Profile: **full**. Primary comparison, 15 rounds, pooled test set, 5 paired seeds.
Generated 2026-12-20 by `scripts/ece_revalidation.py`. Outputs: `ece_heart_paired_values.csv` (17 significant digits)
and `ece_heart_revalidation.json`. The original files were read, not edited:
`results/comparison/statistical_tests.csv`, `statistical_analysis.txt`, `docs/results_tables.md`,
`results/ALL_RESULTS.txt` and `FINAL_PROJECT_REPORT.md`.

## Verdict

**The statistics are correct. The apparent contradiction comes from 4-decimal display formatting and from loose
wording.**
- The paired difference is real but tiny (+2.5 × 10⁻⁶, all 5 seeds positive).
- The CI is [1.56 × 10⁻⁶, 3.51 × 10⁻⁶], so "[+0.0000, +0.0000]" is that CI rounded to 4 decimals.
- t = 7.213 with p = 0.0020 is the correct paired t-test on these values.
- Exact Wilcoxon gives p = 0.0625, which is the smallest p a two-sided exact Wilcoxon test can reach with n = 5.
- The effect is **statistically detectable and practically negligible**: 3 × 10⁻⁵ of the mean ECE of 0.0779.

## The five paired values (from the run records, full precision)

| Seed | FedAvg ECE | FedProx (μ = 0.001) ECE | FedProx − FedAvg |
|---|---|---|---|
| 0 | 0.10115084575679831 | 0.10115309772411668 | +2.2520e-06 |
| 1 | 0.07366055267767643 | 0.07366370497726075 | +3.1523e-06 |
| 2 | 0.08160449464724760 | 0.08160805625943686 | +3.5616e-06 |
| 3 | 0.06985854375080802 | 0.06986037313234150 | +1.8294e-06 |
| 4 | 0.06328386027277925 | 0.06328572381258482 | +1.8635e-06 |

- **Pairing:** each record's `seed` field matches its partner's (0–4). The pairs are FedAvg and FedProx with the same
  seed, initial model and data order (the round-0 losses are identical).
- **Independent recomputation:**
  - ECE was recomputed from the checkpoints with a separate 15-bin implementation (confidence of the predicted class,
    equal-width bins).
  - The maximum absolute difference from the recorded values is **0.0**.
  - So the stored ECE values are right, and nothing was lost to rounding in storage.

## Original vs recalculated

| Quantity | Original (`statistical_tests.csv`) | Original as displayed (`statistical_analysis.txt`) | Recalculated (scipy 1.18.1 `ttest_rel`, `wilcoxon(method="exact")`) |
|---|---|---|---|
| Mean FedAvg / FedProx | 0.07791165942106193 / 0.07791419118114813 | 0.0779 / 0.0779 | identical |
| Mean difference | 2.531760086199597e-06 | +0.0000 | 2.531760086199597e-06 |
| SD of differences | n/a | n/a | 7.848e-07 |
| 95% CI (t, df = 4) | [1.5572708484761475e-06, 3.5062493239230464e-06] | [+0.0000, +0.0000] | identical |
| Paired t | 7.213309933812589, p = 0.0019584856451931405 | t = 7.213, p = 0.0020 | identical |
| Wilcoxon (exact) | W = 0, p = 0.0625 | W = 0.0, p = 0.0625 | identical |

## Why the t-test is "significant" for a 10⁻⁶ difference

- **The t-test:** t = mean / (SD / √n), and the five differences are very consistent: SD 7.8 × 10⁻⁷ against a mean of
  2.5 × 10⁻⁶. So t is large whatever the absolute size of the effect.
- **The Wilcoxon test:** it uses only signs and ranks. With 5 of 5 positive it gives its minimum possible p, 0.0625.
  The two tests therefore disagree in a predictable way.
- **Where the difference comes from:** it is a deterministic consequence of μ = 0.001. The FedProx weights differ by
  about 10⁻⁵ (see `fedprox_heart_validation.md`), with the same sign in every seed. It is not random floating-point
  noise, and it is far too small to matter.

## Related wording issues found (not corrected; the originals are left as they are)

1. **`FINAL_PROJECT_REPORT.md` §6 (Heart):** "The differences are of order 1e-6, caused by the tiny μ, and counted as
   zero." This holds for the label-based metrics, but it is **not** what the comparison script did for ECE:
   - `paired()` in `src/evaluation/compare.py` treats a comparison as zero only if every |difference| < 1e-6;
   - the ECE differences are 1.8–3.6 × 10⁻⁶, so the test was run.

   Suggested wording: *"Identical for every label-based metric. ECE differs by +2.5 × 10⁻⁶ (paired t p = 0.002;
   Wilcoxon p = 0.0625, the minimum attainable with n = 5): detectable because it is perfectly consistent across
   seeds, but practically negligible."*
2. **The extended (R = 100) comparison:** the ECE row is noted "all paired differences are zero", but the mean
   difference is −1.0 × 10⁻⁷.
   - Strictly, the note should read "all |paired differences| < 1e-6".
   - This is a labelling imprecision in `compare.py`'s note text, not a numerical error.
3. **Display:** `statistical_analysis.txt`, `docs/results_tables.md` and `results/ALL_RESULTS.txt` print
   differences with 4 decimals. A difference smaller than 5 × 10⁻⁵ would be better shown in scientific notation.

Changing these requires editing existing files, so it was not done. It needs your approval.
