# Research results dashboard

A small, read-only Streamlit dashboard that presents the validated results of
*Federated Learning for Privacy-Preserving Healthcare Diagnostics* (Fed-HeartDisease
and Fed-ISIC2019, FLamby centre splits; Local, Pooled, FedAvg and FedProx; five seeds,
`full` profile).

The dashboard only reads existing result files. It does not train, evaluate or
write anything, and it does not import the project's training code (`src/`) or PyTorch.

## Requirements

- The project's virtual environment (`.venv`, Python 3.12) with pandas and numpy, which are
  already installed for the project.
- Streamlit 1.68.0, which also installs Altair 6.4.0 (used for the charts):

```powershell
.\.venv\Scripts\python.exe -m pip install streamlit==1.68.0
```

No database, server, API, Node.js or internet connection is needed.
The same pinned packages are listed in `frontend/requirements.txt`.

## Live link (Streamlit Community Cloud)

The dashboard can be hosted from this GitHub repository with Streamlit Community Cloud
(free; sign in with GitHub at https://share.streamlit.io):

1. Create app → deploy from GitHub: repository `FL-HealthCare-Diagnostics/Federated-Learning`,
   branch `main`, main file path `frontend/app.py`.
2. Advanced settings: Python 3.12.
3. Deploy. Streamlit installs only `frontend/requirements.txt` (no PyTorch or FLamby) and
   gives a `https://<name>.streamlit.app` link that can be shared.

The hosted app reads the result files committed to the repository, so it shows exactly
what is on the `main` branch. It does not train or run experiments.

## Start

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py
```

or use the shortcut script (like `npm run dev`; starts headless and opens the browser,
`-Port 8600` or `-NoBrowser` are optional):

```powershell
.\scripts\dashboard.ps1
```

or, with the virtual environment activated, `streamlit run frontend/app.py`.
On the first direct `streamlit run`, Streamlit may ask for an e-mail address in the terminal: press Enter to skip.
Streamlit prints a local address (normally http://localhost:8501); open it in a browser.
Stop the app with Ctrl+C in the terminal.

## Pages (sidebar)

1. **Project overview**: problem, federated learning, FedAvg and FedProx, research
   question, project settings and the workflow diagram.
2. **Datasets and methodology**: clients and sample counts, preprocessing, models,
   training budget, FedProx μ selection on validation data, evaluation metrics.
3. **Experimental results**: dataset selector; summary table (balanced accuracy, macro F1,
   ROC-AUC, ECE, mean client balanced accuracy, client SD, worst client, runtime), one-metric
   bar chart, paired statistical tests, communication cost.
4. **Client-wise analysis**: per-client balanced accuracy by method, worst client and
   client spread, bootstrap 95% CIs, leave-one-client-out results.
5. **Heterogeneity and stability**: pairwise label JSD heatmap, per-client heterogeneity,
   exploratory associations; per-round curves (logged rounds only), tail SD, round-to-round
   change, paired stability tests.
6. **Comparison with previous research**: the verified literature table from Phase 3 and
   this project against FLamby's published benchmark.
7. **Key findings and limitations**: findings computed from the result files, limitations
   and future work.

Each page has a "Data sources for this page" section at the bottom listing the files it read.

## Files

| File | Purpose |
|---|---|
| `app.py` | Page layout and text |
| `data_loader.py` | Read-only loading of result files, with column checks |
| `charts.py` | Altair chart helpers |

## Result files read

All paths are relative to the repository root. `{key}` is `heart_disease` or `isic2019`.

| File | Content |
|---|---|
| `results/comparison/final_comparison.csv` | Five-seed summary per dataset and method |
| `results/comparison/statistical_tests.csv` | Paired tests over the five seeds |
| `results/comparison/client_wise_comparison.csv` | Per-client results, mean and SD over seeds |
| `results/comparison/convergence_log.csv` | Round-wise logs (primary and extended) |
| `results/comparison/communication_cost.csv` | Estimated communication cost |
| `results/stability/seed_stability_summary.csv` | Stability summary over seeds |
| `results/stability/per_seed_stability.csv` | Per-seed stability (defines the tail window) |
| `results/stability/client_stability_summary.csv` | Per-client stability |
| `results/stability/stability_tests.csv` | Paired stability tests |
| `results/heterogeneity_association/client_heterogeneity_performance.csv` | Per-client heterogeneity and performance |
| `results/heterogeneity_association/associations_spearman.csv` | Exploratory Spearman associations |
| `results/heterogeneity_association/{key}_pairwise_jsd_train.csv` | Pairwise label JSD (training data) |
| `results/heterogeneity_association/{key}_label_counts_train.csv` | Training label counts per client |
| `results/client_uncertainty/per_client_ci.csv` | Per-client bootstrap CIs |
| `results/client_uncertainty/client_summary_ci.csv` | Bootstrap CIs of summaries |
| `results/{key}/loco_results.csv` | Leave-one-client-out results |
| `results/{key}/heterogeneity_report.csv` | Heterogeneity report |
| `results/{key}/mu_selection.csv` | FedProx μ selection (validation data) |
| `results/{key}/fedprox_selected_mu.json` | Selected μ |
| `results/{key}/membership_inference_summary.csv` | Membership-inference attack AUC |
| `results/data_integrity_report.json` | Data integrity report |
| `configs/{heart,isic}_config.json` | Experiment configurations |
| `results/final_validation_additions/literature_comparison.csv` | Verified literature comparison |
| `results/final_validation_additions/flamby_benchmark_comparison.csv` | This project vs FLamby's benchmark |
| `results/final_validation_additions/communication_cost_detailed.csv` | Detailed communication cost |
| `results/final_validation_additions/supplementary_heart_pooled_flamby_norm/supplementary_pooled_summary.csv` | Supplementary Heart pooled run |

## Missing or changed files

If a file is missing, or lacks a column the dashboard needs, the affected section shows
"Not available in validated results" with the reason, and the rest of the page still loads.
No value is hard-coded or filled in.

## Reading the numbers

- **± SD over seeds**: variation from training randomness (five seeds).
- **Client SD**: spread across clients of the per-client seed means.
- **Bootstrap 95% CI**: test-set sampling uncertainty (post-hoc).

These are different quantities and are labelled separately. Associations are exploratory
(4 or 6 clients). The simulation runs on one machine and is not a hospital deployment.
Federated learning alone is not differential privacy. No clinical claims are made.
