# SUPPLEMENTARY: Heart pooled baseline with FLamby's pooled-mode normalisation

Profile: **full**, seeds 0–4. Run on 2026-12-20 with the user's approval, to follow up audit finding F3.
- **Script:** `../scripts/supplementary_heart_pooled_flamby_norm.py`.
- **Outputs:** one JSON record per seed (`heart_disease_supp_pooled_flambynorm_s*.json`), checkpoints in `checkpoints/`,
  `supplementary_pooled_summary.csv` and `flamby_tensor_check.json`.
- **This is supplementary.** It does not replace the project's pooled baseline, and no existing file was changed.

## What differs from the original pooled baseline

Only the feature standardisation differs. Everything else is the same function (`train_centralized`) with the same
settings: Adam lr 1e-3, batch 4, 50 epochs, same model, loss and seeds.

| | Standardisation |
|---|---|
| Original baseline | Each client with its own training statistics |
| This run | All clients with **pooled** training statistics, as in FLamby's `FedHeartDisease(pooled=True)` |

**Check:** this run's standardised train and test tensors equal FLamby's own pooled tensors. Both have 486 and 254
rows, and the maximum absolute difference is **0.0**.

**Evaluation protocols:**
- **A:** test sets standardised with the pooled statistics. This is consistent with training and is FLamby's
  "Pooled Test" protocol.
- **B:** test sets standardised per centre. This is how FLamby's benchmark scores its pooled model on `client_test_k`.

## Results (means over 5 seeds; source `supplementary_pooled_summary.csv`)

| Test set | Original pooled acc / bAcc | This run, protocol A: acc / bAcc | This run, protocol B: acc / bAcc | FLamby Pooled Training acc |
|---|---|---|---|---|
| Pooled test | 0.7276 / 0.7269 | **0.7961 ± 0.0033** / 0.7958 | 0.7472 / 0.7470 | **0.7953 ± 0.0028** |
| Cleveland | 0.7577 / 0.7598 | 0.7788 / 0.7768 | 0.7712 / 0.7729 | 0.7827 |
| Hungary | 0.7528 / 0.7849 | 0.7978 / 0.7771 | 0.7640 / 0.7814 | 0.7640 |
| Switzerland | 0.7500 / 0.8667 | 0.8250 / 0.9067 | 0.7500 / 0.8667 | 0.7500 |
| LongBeachVA | 0.6000 / 0.6714 | 0.8222 / 0.6357 | 0.6578 / 0.7086 | 0.6444 |

## Interpretation

1. **The gap with FLamby is explained.** With FLamby's pooled normalisation, this project reproduces FLamby's
   pooled-test accuracy: 0.7961 against 0.7953, a difference smaller than one seed SD. Under protocol B the per-client
   values are also close to FLamby's (Hungary and Switzerland are identical). The earlier gap of −0.068 came from
   preprocessing, not from a training or evaluation error.
2. **The pooled-test score depends strongly on normalisation:** pooled-test balanced accuracy is 0.727 with
   per-client standardisation and 0.796 with pooled standardisation.
   - So the original report's "pooled vs FedAvg pooled-test balanced accuracy differs by only 0.005" is specific to
     per-client standardisation.
   - With pooled standardisation, centralized training beats FedAvg (0.722) on the pooled test set by about 0.074.
   - That comparison mixes two preprocessing schemes. A federated system cannot compute pooled statistics without
     sharing data or an extra secure-statistics protocol.
3. **The client-level conclusions barely change:**
   - Mean client balanced accuracy is 0.774 (protocol A, from the table) against the original 0.771.
   - The worst client is still LongBeachVA, and it is *lower* with pooled normalisation: balanced accuracy 0.636
     against 0.671.
   - LongBeachVA's accuracy rises (0.60 to 0.82) while its balanced accuracy falls. Pooled normalisation shifts its
     predictions towards the majority (positive) class.
4. **No statistical test was run.** These 5 seeds are descriptive and supplementary. They were not pre-specified.
