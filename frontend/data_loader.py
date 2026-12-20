"""Read-only access to the project's validated result files for the dashboard.

Every value shown in the dashboard comes from one of the files registered in SOURCES. Files are opened for
reading only; nothing in results/, configs/ or data/ is ever written. No training code (src/, torch) is imported.
A missing or malformed file returns None plus a readable message, never an invented value.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NOT_AVAILABLE = "Not available in validated results"

DATASETS = {"Fed-HeartDisease": "heart_disease", "Fed-ISIC2019": "isic2019"}
CONFIG_NAME = {"heart_disease": "heart", "isic2019": "isic"}
METHOD_ORDER = ["Local", "Pooled", "FedAvg", "FedProx"]


@dataclass(frozen=True)
class Source:
    path: str               # relative to the repository root
    required: tuple = ()    # columns that must exist
    description: str = ""


SOURCES = {
    "final_comparison": Source("results/comparison/final_comparison.csv",
                               ("dataset", "strategy", "n_runs", "pooled_balanced_accuracy_mean"),
                               "Five-seed summary per dataset and method"),
    "statistical_tests": Source("results/comparison/statistical_tests.csv",
                                ("dataset", "comparison", "metric", "mean_diff_b_minus_a", "ci95_low", "ci95_high",
                                 "t_p", "wilcoxon_p"), "Paired tests over the five seeds"),
    "client_wise": Source("results/comparison/client_wise_comparison.csv",
                          ("dataset", "method", "client", "n_test", "balanced_accuracy_mean", "balanced_accuracy_std"),
                          "Per-client results, mean and SD over seeds"),
    "convergence": Source("results/comparison/convergence_log.csv",
                          ("dataset", "strategy", "seed", "round", "analysis", "test_pooled_balanced_accuracy",
                           "test_client_mean_balanced_accuracy", "test_client_worst_balanced_accuracy"),
                          "Round-wise logs (primary and extended)"),
    "communication": Source("results/comparison/communication_cost.csv",
                            ("dataset", "analysis", "strategy", "rounds_R", "clients_per_round_K",
                             "transmitted_parameters_d", "estimated_total_bytes"), "Estimated communication cost"),
    "comm_detailed": Source("results/final_validation_additions/communication_cost_detailed.csv",
                            ("dataset", "analysis", "strategy", "n_runs", "upload_bytes_per_client_per_round",
                             "total_bytes_per_run", "total_MB_all_runs"), "Phase 3 detailed communication cost"),
    "seed_stability": Source("results/stability/seed_stability_summary.csv",
                             ("dataset", "analysis", "strategy", "client_mean_tail_sd_mean",
                              "client_mean_tail_abs_change_mean"), "Stability summary over seeds"),
    "client_stability": Source("results/stability/client_stability_summary.csv",
                               ("dataset", "analysis", "strategy", "client", "tail_sd_mean", "small_class_flag"),
                               "Per-client stability"),
    "seed_stability_detail": Source("results/stability/per_seed_stability.csv",
                                    ("dataset", "analysis", "strategy", "seed", "rounds_R", "tail_window"),
                                    "Per-seed stability (defines the tail window)"),
    "stability_tests": Source("results/stability/stability_tests.csv",
                              ("dataset", "analysis", "comparison", "metric", "mean_diff_b_minus_a", "t_p"),
                              "Paired stability tests"),
    "het_perf": Source("results/heterogeneity_association/client_heterogeneity_performance.csv",
                       ("dataset", "client", "n_train", "n_test", "jsd_vs_rest", "mean_pairwise_jsd", "feature_mmd2",
                        "fedavg_bacc"), "Per-client heterogeneity and performance"),
    "associations": Source("results/heterogeneity_association/associations_spearman.csv",
                           ("dataset", "measure", "outcome", "n_clients", "spearman_rho", "exact_perm_p_two_sided",
                            "min_attainable_p"), "Exploratory Spearman associations"),
    "client_ci": Source("results/client_uncertainty/per_client_ci.csv",
                        ("dataset", "method", "client", "n_test", "bacc_seed_mean", "ci95_low", "ci95_high",
                         "min_class_support"), "Per-client bootstrap CIs (test-set sampling)"),
    "summary_ci": Source("results/client_uncertainty/client_summary_ci.csv",
                         ("dataset", "quantity", "estimate", "ci95_low", "ci95_high"), "Bootstrap CIs of summaries"),
    "literature": Source("results/final_validation_additions/literature_comparison.csv",
                         ("id", "authors", "year", "title", "venue", "task_and_data", "methods", "metric",
                          "reported_result", "this_project_comparable_result", "comparability", "reason", "doi_or_url",
                          "partition", "n_clients", "verified_from"),
                         "Verified literature comparison (Phase 3)"),
    "flamby_benchmark": Source("results/final_validation_additions/flamby_benchmark_comparison.csv",
                               ("dataset", "test_set", "flamby_method", "flamby_mean", "flamby_std_ddof1",
                                "this_project_method", "this_project_mean", "this_project_std_ddof1",
                                "metric_flamby_definition"), "This project vs FLamby's shipped benchmark"),
    "supp_pooled": Source("results/final_validation_additions/supplementary_heart_pooled_flamby_norm/"
                          "supplementary_pooled_summary.csv",
                          ("test_set", "supp_A_pooled_norm_acc_mean", "flamby_pooled_training_acc_mean"),
                          "Supplementary Heart pooled run (FLamby normalisation)"),
}

# per-dataset files: "{key}" is replaced by heart_disease / isic2019
DATASET_SOURCES = {
    "loco": Source("results/{key}/loco_results.csv", ("held_out_client", "method", "seed", "balanced_accuracy"),
                   "Leave-one-client-out results"),
    "heterogeneity": Source("results/{key}/heterogeneity_report.csv", ("client", "n_train", "jsd_vs_pooled"),
                            "Training-data heterogeneity report"),
    "pairwise_jsd": Source("results/heterogeneity_association/{key}_pairwise_jsd_train.csv", (),
                           "Pairwise label JSD between clients (training data)"),
    "label_counts": Source("results/heterogeneity_association/{key}_label_counts_train.csv", ("client",),
                           "Training label counts per client"),
    "mu_selection": Source("results/{key}/mu_selection.csv", ("strategy", "mu", "seed",
                                                              "val_client_mean_balanced_accuracy"),
                           "FedProx mu selection on validation data"),
    "membership": Source("results/{key}/membership_inference_summary.csv", ("method", "mean", "std", "count"),
                         "Membership-inference attack AUC"),
}

JSON_SOURCES = {
    "selected_mu": "results/{key}/fedprox_selected_mu.json",
    "config": "configs/{cfg}_config.json",
    "integrity": "results/data_integrity_report.json",
}


class LoadResult:
    """A loaded table (or None) plus the path it came from and any problem found."""

    def __init__(self, data, path: str, error: str | None = None):
        self.data, self.path, self.error = data, path, error

    @property
    def ok(self) -> bool:
        return self.data is not None and self.error is None


def _read_csv(src: Source, path: str) -> LoadResult:
    p = ROOT / path
    if not p.exists():
        return LoadResult(None, path, f"{NOT_AVAILABLE}: file not found ({path})")
    try:
        df = pd.read_csv(p, encoding="utf-8")
    except Exception as exc:  # malformed file: report, do not guess
        return LoadResult(None, path, f"Could not read {path}: {exc}")
    missing = [c for c in src.required if c not in df.columns]
    if missing:
        return LoadResult(None, path, f"{path} lacks required columns: {', '.join(missing)}")
    return LoadResult(df, path)


def load(name: str) -> LoadResult:
    src = SOURCES[name]
    return _read_csv(src, src.path)


def load_dataset(name: str, key: str) -> LoadResult:
    src = DATASET_SOURCES[name]
    return _read_csv(src, src.path.format(key=key))


def load_json(name: str, key: str | None = None) -> LoadResult:
    path = JSON_SOURCES[name].format(key=key or "", cfg=CONFIG_NAME.get(key or "", ""))
    p = ROOT / path
    if not p.exists():
        return LoadResult(None, path, f"{NOT_AVAILABLE}: file not found ({path})")
    try:
        return LoadResult(json.loads(p.read_text(encoding="utf-8")), path)
    except Exception as exc:
        return LoadResult(None, path, f"Could not read {path}: {exc}")


def method_family(label: str) -> str:
    """Map the result files' strategy labels to the four approaches."""
    s = str(label).lower()
    if s.startswith("local"):
        return "Local"
    if s.startswith("pooled"):
        return "Pooled"
    if s.startswith("fedprox"):
        return "FedProx"
    if s.startswith("fedavg"):
        return "FedAvg"
    return str(label)


def all_source_paths() -> list[str]:
    paths = [s.path for s in SOURCES.values()]
    for s in DATASET_SOURCES.values():
        paths += [s.path.format(key=k) for k in DATASETS.values()]
    for name, p in JSON_SOURCES.items():
        if "{key}" in p or "{cfg}" in p:
            paths += [p.format(key=k, cfg=CONFIG_NAME[k]) for k in DATASETS.values()]
        else:
            paths.append(p)
    return sorted(set(paths))
