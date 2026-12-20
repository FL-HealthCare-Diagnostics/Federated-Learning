# Communication cost: detailed theoretical analysis (items A–H)

Profile: **full**. Generated 2026-12-20 by `scripts/communication_and_run_audit.py`. The inputs were the run records,
the model classes and the FLamby source; no training was run. Outputs: `communication_cost_detailed.csv` and
`model_payload_facts.json`.

**Label:** every number here is **theoretical**. It is the size of the float32 parameters that FLamby's simulated
protocol exchanges. It is **not** measured network traffic. Everything ran in one process, so nothing crossed a
network.

## Protocol facts (verified in code)

- **What is sent:** in `third_party/FLamby/flamby/strategies/fed_avg.py`, `perform_round`, each client computes its
  update `new − old` as float32 numpy arrays and sends it.
- **Aggregation:** the server forms a sample-weighted average. The weights come from `len(dataset)` of each client's
  training set.
- **What is returned:** every client receives the averaged update. Updates and models have the same shape and dtype,
  so the bytes are the same either way.
- **FedProx:** `FedProx(FedAvg)` overrides only `_local_optimization`. μ and the reference copy of the global model
  stay on the client, so **FedProx sends exactly what FedAvg sends.**
- **Participation:** every federated run record says "all clients every round". There is no client sampling, dropout
  or partial participation.
- **Not counted:**
  - evaluation traffic;
  - the initial model broadcast, since FLamby clients are created from one shared initial model;
  - the μ-range pilot runs, which have no run record.

  The final broadcast of the trained model is given as a separate column.

## A–H

| Item | Fed-HeartDisease | Fed-ISIC2019 |
|---|---|---|
| A. Parameters exchanged, d | 14: Linear(13,1), shapes [(1,13), (1,)] | 10,248: Linear(1280,8) head, shapes [(8,1280), (8,)]. The frozen EfficientNet-B0 backbone is never sent. |
| B. dtype and bytes | float32, 4 B/parameter, no buffers. Raw payload **56 B**; `torch.save(state_dict)` 1,957 B | float32, 4 B/parameter, no buffers. Raw payload **40,992 B**; `torch.save(state_dict)` 42,853 B |
| C. Upload per client per round | 56 B | 40,992 B |
| D. Download per client per round | 56 B | 40,992 B |
| E. All clients, one round (up + down) | 2 × 4 × 56 = 448 B | 2 × 6 × 40,992 = 491,904 B |
| F1. Primary run: R, K | R = 15, K = 4 | R = 9, K = 6 |
| F2. Primary run, upload / download / total | 3,360 / 3,360 / **6,720 B**; 6,944 B with the final broadcast | 2,213,568 / 2,213,568 / **4,427,136 B (4.43 MB)**; 4,673,088 B with the final broadcast |
| F3. Extended run (Heart R = 100, ISIC R = 50) | 22,400 / 22,400 / **44,800 B** | 12,297,600 / 12,297,600 / **24,595,200 B (24.6 MB)** |
| F4. LOCO run (K − 1 clients) | K = 3: 5,040 B per run | K = 5: 3,689,280 B per run |
| G. FedAvg vs FedProx | **Identical per round and per run.** FedProx changes only local computation. | **Identical** |
| H. All federated runs of the project, both directions | 220 runs, **1.63 MB** | 236 runs, **1,122.5 MB** |

Breakdown of item H (MB, both directions, all runs). The run counts come from the run records:

| Analysis | Heart runs | Heart MB | ISIC runs | ISIC MB |
|---|---|---|---|---|
| Primary comparison (FedAvg + FedProx) | 10 | 0.067 | 10 | 44.27 |
| Secondary: extended rounds | 10 | 0.448 | 10 | 245.95 |
| LOCO (unseen client) | 40 | 0.202 | 60 | 221.36 |
| μ selection (validation) | 24 | 0.161 | 18 | 79.69 |
| μ selection inside LOCO (validation) | 96 | 0.484 | 108 | 398.44 |
| Post-hoc μ sensitivity (test, descriptive) | 40 | 0.269 | 30 | 132.81 |

## Consistency with the existing file

The existing file is `results/comparison/communication_cost.csv`, and its totals are **upload + download for a single
run**. Its values match the per-run totals here exactly:
- Heart primary 6,720 B, extended 44,800 B;
- ISIC primary 4,427,136 B, extended 24,595,200 B;
- payload 56 / 40,992 B per client per round, serialized 1,957 / 42,853 B.

It does not list upload and download separately, LOCO or selection runs, or totals over all runs. Those are added
here.

Its "hypothetical full EfficientNet-B0 fine-tuning" row uses d = 4,017,796. This was re-verified with
`EfficientNet.from_name("efficientnet-b0", num_classes=8)`, which gives 4,017,796 parameters, with no weights
downloaded. Full fine-tuning would therefore send 392× more per round than the frozen-backbone head.

## Interpretation limits

- The cost is linear in R, K and d. Real deployments add protocol overhead (serialization, TLS, retries), and the
  serialized size above shows that this overhead dominates for Heart's 14 parameters.
- Secure aggregation or differential privacy would change the cost. Neither is used here.
