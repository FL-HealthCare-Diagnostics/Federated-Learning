"""Theoretical communication cost (items A-H) and run-record audit, from the existing run records only.

Usage: python communication_and_run_audit.py <repo_root> <out_dir>
Reads results/<dataset>/runs/*.json, configs/*.json and the model classes; writes only into <out_dir>.
No training. Cost = parameters actually exchanged in FLamby's simulated protocol (float32), not measured traffic.
"""
import io, json, sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(ROOT))
from flamby.datasets.fed_heart_disease import Baseline as HeartModel  # noqa: E402
from src.isic2019.data_loader import Head  # noqa: E402

MODELS = {"heart_disease": HeartModel(), "isic2019": Head()}


def model_facts(m):
    ps = list(m.parameters())
    buf = io.BytesIO(); torch.save(m.state_dict(), buf)
    return {"d_parameters": sum(p.numel() for p in ps), "trainable": sum(p.numel() for p in ps if p.requires_grad),
            "tensor_shapes": str([tuple(p.shape) for p in ps]), "dtype": ",".join(sorted({str(p.dtype) for p in ps})),
            "bytes_per_parameter": ps[0].element_size(), "buffers": len(list(m.buffers())),
            "raw_payload_bytes": sum(p.numel() * p.element_size() for p in ps),
            "torch_save_state_dict_bytes": buf.getbuffer().nbytes}


def analysis_of(exp):
    if exp.startswith("val-loco-"):
        return "mu selection inside LOCO (validation)"
    if exp.startswith("val_"):
        return "mu selection (validation)"
    if exp.startswith("sens_"):
        return "post-hoc mu sensitivity (test, descriptive)"
    if exp.startswith("loco-"):
        return "LOCO (unseen client)"
    if "_R" in exp.rsplit("_s", 1)[0]:
        return "secondary: extended rounds"
    return "primary comparison"


facts, cost_rows, audit = {}, defaultdict(lambda: defaultdict(float)), []
for key, cfgname in (("heart_disease", "heart"), ("isic2019", "isic")):
    f = model_facts(MODELS[key]); facts[key] = f
    cfg = json.loads((ROOT / f"configs/{cfgname}_config.json").read_text(encoding="utf-8"))
    for p in sorted((ROOT / f"results/{key}/runs").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        exp = r["experiment_id"][len(key) + 1:]
        hp = r.get("hyperparameters", {})
        # post-hoc sensitivity records do not store train_clients; they train on all clients (= evaluated clients)
        tc_recorded = "train_clients" in r
        if not tc_recorded:
            r["train_clients"] = list(r["per_client"])
        held = r.get("held_out_client")
        if exp.startswith("val-loco-"):
            held = exp.split("val-loco-")[1].rsplit("_fed", 1)[0]
        audit.append({"dataset": key, "experiment_id": r["experiment_id"], "analysis": analysis_of(exp),
                      "method": r["method"], "seed": r["seed"], "eval_split": r["eval_split"], "profile": r["profile"],
                      "status": r["status"], "mu": r.get("mu"), "n_train_clients": len(r["train_clients"]), "train_clients_recorded": tc_recorded,
                      "held_out_client": held, "held_out_in_train_clients": (held in r["train_clients"]) if held else None,
                      "held_out_in_evaluated_clients": (held in r.get("per_client", {})) if held and exp.startswith("val-loco-") else None,
                      "local_trains_only_own_client": (len(r["train_clients"]) == 1 and r["train_clients"][0] in exp) if r["method"] == "local" else None,
                      "nrounds": hp.get("nrounds"), "round_log_rounds": (len(r["round_log"]) - 1) if r.get("round_log") else None,
                      "lr": hp.get("learning_rate"), "batch_size": hp.get("batch_size"),
                      "num_updates": hp.get("num_updates"), "epochs": hp.get("epochs"), "optimizer": hp.get("optimizer"),
                      "hp_match_config": all(hp.get(k) == cfg["federated" if r["method"] in ("fedavg", "fedprox") else "pooled"][k]
                                             for k in (("optimizer", "learning_rate", "batch_size", "num_updates")
                                                       if r["method"] in ("fedavg", "fedprox") else ("optimizer", "learning_rate", "batch_size", "epochs"))),
                      "torch": r["environment"]["torch"], "flamby_commit": r["environment"]["flamby_commit"][:7],
                      "torch_threads": r["environment"]["torch_threads"], "checkpoint_exists": (ROOT / r["checkpoint"]).exists() if r.get("checkpoint") else None})
        if r["method"] not in ("fedavg", "fedprox"):
            continue
        R, K, d, b = hp["nrounds"], len(r["train_clients"]), f["d_parameters"], f["bytes_per_parameter"]
        g = cost_rows[(key, analysis_of(exp), r["method"])]
        g["runs"] += 1; g["client_rounds"] += R * K
        g["upload_bytes"] += R * K * d * b; g["download_bytes"] += R * K * d * b
        g["final_broadcast_bytes"] += K * d * b
        g["R"] = R if g.get("R") in (None, R) else -1; g["K"] = K if g.get("K") in (None, K) else -1

rows = []
for (key, an, meth), g in cost_rows.items():
    f = facts[key]; per = f["d_parameters"] * f["bytes_per_parameter"]
    rows.append({"dataset": key, "analysis": an, "strategy": meth, "n_runs": int(g["runs"]),
                 "rounds_R": int(g["R"]) if g["R"] != -1 else "varies", "clients_per_round_K": int(g["K"]) if g["K"] != -1 else "varies",
                 "participation": "all clients every round", "d_parameters": f["d_parameters"], "dtype": f["dtype"],
                 "upload_bytes_per_client_per_round": per, "download_bytes_per_client_per_round": per,
                 "upload_bytes_per_run": g["upload_bytes"] / g["runs"], "download_bytes_per_run": g["download_bytes"] / g["runs"],
                 "total_bytes_per_run": (g["upload_bytes"] + g["download_bytes"]) / g["runs"],
                 "total_bytes_per_run_incl_final_broadcast": (g["upload_bytes"] + g["download_bytes"] + g["final_broadcast_bytes"]) / g["runs"],
                 "upload_bytes_all_runs": g["upload_bytes"], "download_bytes_all_runs": g["download_bytes"],
                 "total_MB_all_runs": (g["upload_bytes"] + g["download_bytes"]) / 1e6,
                 "serialized_state_dict_bytes_per_message": f["torch_save_state_dict_bytes"],
                 "label": "theoretical: raw float32 parameters exchanged in FLamby's simulated protocol; not measured network traffic"})
order = ["primary comparison", "secondary: extended rounds", "LOCO (unseen client)", "mu selection (validation)",
         "mu selection inside LOCO (validation)", "post-hoc mu sensitivity (test, descriptive)"]
cost = pd.DataFrame(rows)
cost["_o"] = cost.analysis.map(order.index); cost = cost.sort_values(["dataset", "_o", "strategy"]).drop(columns="_o")
OUT.mkdir(parents=True, exist_ok=True)
cost.to_csv(OUT / "communication_cost_detailed.csv", index=False, encoding="utf-8")
(OUT / "model_payload_facts.json").write_text(json.dumps(facts, indent=1), encoding="utf-8")
aud = pd.DataFrame(audit)
aud.to_csv(OUT / "run_record_audit.csv", index=False, encoding="utf-8")

summary = {}
for key, a in aud.groupby("dataset"):
    summary[key] = {"records": len(a), "status": a.status.value_counts().to_dict(), "profile": a.profile.value_counts().to_dict(),
                    "held_out_in_train_clients_any": bool(a.held_out_in_train_clients.fillna(False).astype(bool).any()),
                    "held_out_in_evaluated_clients_val_loco_any": bool(a.held_out_in_evaluated_clients.fillna(False).astype(bool).any()),
                    "local_records": int(a.local_trains_only_own_client.notna().sum()),
                    "local_trains_only_own_client_all": bool(a.local_trains_only_own_client.dropna().astype(bool).all()),
                    "hp_match_config_all": bool(a.hp_match_config.all()),
                    "selection_runs_eval_split": sorted(a[a.analysis.str.startswith("mu selection")].eval_split.unique().tolist()),
                    "checkpoints_missing": int((a.checkpoint_exists == False).sum()),  # noqa: E712
                    "torch_threads": {int(k): int(v) for k, v in a.torch_threads.value_counts().items()},
                    "seeds_by_analysis": {an: sorted(int(s) for s in x.seed.unique()) for an, x in a.groupby("analysis")}}
(OUT / "run_record_audit_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
pd.set_option("display.width", 250)
print(json.dumps(facts, indent=1))
print(cost[["dataset", "analysis", "strategy", "n_runs", "rounds_R", "clients_per_round_K", "upload_bytes_per_run",
            "download_bytes_per_run", "total_bytes_per_run", "total_bytes_per_run_incl_final_broadcast", "total_MB_all_runs"]].to_string())
print(json.dumps(summary, indent=1))
