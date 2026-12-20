"""Phase 8: estimated communication cost and convergence logs.

Estimated cost of full-model transmission: C = 2 * R * K * d * b. Each of the K
participating clients downloads the global model and uploads its update in each of
R rounds. d is the number of transmitted parameters and b = 4 bytes (float32).
Assumptions: no compression, no protocol or encryption overhead, full participation,
and the frozen ISIC backbone is deployed once at every client and never transmitted.
These are estimates from parameter counts, not measured network traffic. The size of
the serialised payload (torch.save of the state_dict) is also reported, measured in
memory. FedProx transmits exactly what FedAvg transmits, because mu changes only the
local objective.
"""
import io
import json

import pandas as pd
import torch

from src.common.config import COMPARISON, results_dir, results_root

from .evaluate import DATASET_NAMES, KEYS, _replace_rows


def payload_bytes(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def communication_and_convergence(ds, cfg, profile, log=print):
    key, dname = KEYS[ds], DATASET_NAMES[ds]
    out = results_dir(key, profile)
    comp = COMPARISON if profile == "full" else results_root(profile) / "comparison"
    comp.mkdir(parents=True, exist_ok=True)
    mu = json.loads((out / "fedprox_selected_mu.json").read_text())["selected_mu"]
    if ds == "heart":
        from flamby.datasets.fed_heart_disease import Baseline
        model = Baseline()
    else:
        from src.isic2019.data_loader import Head
        model = Head()
    d = sum(p.numel() for p in model.parameters())
    pb = payload_bytes(model)
    K = 4 if ds == "heart" else 6
    rows = []
    for analysis, R in (("primary (FLamby budget)", cfg["federated"]["nrounds"]),
                        ("secondary (extended rounds)", cfg["extended_rounds"]["nrounds"])):
        for strategy in ("FedAvg", f"FedProx(mu={mu:g})"):
            C = 2 * R * K * d * 4
            rows.append({"dataset": dname, "analysis": analysis, "strategy": strategy, "rounds_R": R,
                         "clients_per_round_K": K, "transmitted_parameters_d": d, "bytes_per_parameter_b": 4,
                         "estimated_total_bytes": C, "estimated_total_MB": C / 1e6,
                         "per_client_per_round_upload_bytes": d * 4,
                         "serialized_payload_bytes_measured_in_memory": pb,
                         "estimated_total_MB_serialized_payload": 2 * R * K * pb / 1e6,
                         "local_updates_per_round": cfg["federated"]["num_updates"],
                         "note": "estimated, not measured network traffic"})
    if ds == "isic":
        from efficientnet_pytorch import EfficientNet
        full = EfficientNet.from_name("efficientnet-b0")
        full._fc = torch.nn.Linear(1280, 8)
        dfull = sum(p.numel() for p in full.parameters())
        R = cfg["federated"]["nrounds"]
        rows.append({"dataset": dname, "analysis": "hypothetical: full EfficientNet-B0 fine-tuning (not run)",
                     "strategy": "FedAvg or FedProx", "rounds_R": R, "clients_per_round_K": K,
                     "transmitted_parameters_d": dfull, "bytes_per_parameter_b": 4,
                     "estimated_total_bytes": 2 * R * K * dfull * 4,
                     "estimated_total_MB": 2 * R * K * dfull * 4 / 1e6,
                     "per_client_per_round_upload_bytes": dfull * 4,
                     "note": "reference only: what transmitting the whole model would cost"})
    _replace_rows(comp / "communication_cost.csv", pd.DataFrame(rows), dname)

    # convergence log: primary and extended runs, both strategies, all seeds
    frames = []
    for tag, analysis in (("", "primary"), ("_extended", "extended")):
        for s in ("fedavg", "fedprox"):
            p = out / f"{s}{tag}_log.csv"
            if p.exists():
                f = pd.read_csv(p)
                f["analysis"] = analysis
                frames.append(f)
    conv = pd.concat(frames, ignore_index=True)
    conv["dataset"] = dname
    _replace_rows(comp / "convergence_log.csv", conv, dname)
    from src.visualization.convergence_plots import plot_convergence
    plot_convergence(ds, conv, profile)
    log(f"{dname}: d={d} params, payload {pb} B; wrote communication_cost.csv, convergence_log.csv")
