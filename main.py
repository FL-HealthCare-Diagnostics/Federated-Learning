"""Pipeline orchestrator: Federated Learning for Privacy-Preserving Healthcare Diagnostics.

Usage (PowerShell, repository root):
    .\\.venv\\Scripts\\python.exe main.py <stage> [--dataset heart|isic|both] [--profile smoke|dev|full]

Stages, in order (`all` runs them in sequence):
    integrity      Phase 3: data validation (and ISIC preprocessing). Writes results/data_integrity_report.json
    features       ISIC only: frozen EfficientNet-B0 feature extraction (long; resumable)
    verify_features ISIC only: integrity of every feature file, index, partition and validation split
    heterogeneity  Phase 4: JSD and feature heterogeneity
    baselines      Phase 5: pooled, local and cross-client baselines
    select_mu      Phase 6: training-only mu range pilot, then validation-based FedProx mu selection
    federated      Phase 6: FedAvg and FedProx(mu*) final runs, matched seeds
    loco           Phase 7: leave-one-client-out unseen-client evaluation
    sensitivity    post-hoc, descriptive: FedProx at every grid mu on the test set (never used for selection)
    evaluate       Phase 7: extended metrics, client-wise and worst-client tables
    communication  Phase 8: estimated communication cost and convergence logs/plots
    compare        Phase 9: final comparison table and paired statistics
    privacy        Phase 10: loss-threshold membership-inference evaluation
    lesion_sensitivity  ISIC only: re-score the trained models on the lesion-disjoint test subset
    figures        Phase 11: remaining figures (confusion matrices, distributions)

Each stage refuses to run if a prerequisite stage has not passed. Completed experiment runs
are skipped (results/<dataset>/runs/*.json), so rerunning a stage resumes it.
"""
import argparse
import datetime as dt
import json
import sys
import time

from src.common.config import LOGS, load_config, results_dir, results_root, write_json

STAGES = ["integrity", "features", "verify_features", "heterogeneity", "baselines", "select_mu", "federated", "loco",
          "sensitivity", "evaluate", "communication", "compare", "privacy", "lesion_sensitivity", "figures"]
PREREQ = {"features": ["integrity"], "verify_features": ["features"],
          "heterogeneity": ["integrity", "verify_features"],
          "baselines": ["integrity", "verify_features"], "select_mu": ["integrity", "verify_features"],
          "federated": ["select_mu"], "loco": ["select_mu"], "sensitivity": ["select_mu"], "evaluate": ["baselines", "federated"],
          "communication": ["federated"], "compare": ["evaluate"], "privacy": ["federated", "baselines"],
          "figures": ["evaluate", "heterogeneity"], "lesion_sensitivity": ["federated", "baselines"]}
DS = {"heart": "heart_disease", "isic": "isic2019"}


class Log:
    def __init__(self, profile):
        LOGS.mkdir(exist_ok=True)
        self.f = open(LOGS / f"pipeline_{profile}_{dt.date.today()}.log", "a", encoding="utf-8")

    def __call__(self, msg):
        line = f"{dt.datetime.now():%H:%M:%S} {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def mem():
    import psutil
    vm = psutil.virtual_memory()
    return (f"[RAM available {vm.available / 2**20:.0f} MB of {vm.total / 2**20:.0f} MB; "
            f"this process {psutil.Process().memory_info().rss / 2**20:.0f} MB]")


def status_path(profile):
    return results_root(profile) / "pipeline_status.json"


def read_status(profile):
    p = status_path(profile)
    return json.loads(p.read_text()) if p.exists() else {}


def set_status(profile, stage, ds, state, **extra):
    st = read_status(profile)
    st.setdefault(stage, {})[ds] = {"status": state, "time": dt.datetime.now().isoformat(timespec="seconds"), **extra}
    write_json(status_path(profile), st)


SHARED = ("integrity", "features", "verify_features")  # data stages are profile-independent: status kept in the full profile


def stage_profile(stage, profile):
    return "full" if stage in SHARED else profile


def check_prereq(profile, stage, ds):
    for pre in PREREQ.get(stage, []):
        if pre in ("features", "verify_features") and ds == "heart":
            continue
        s = read_status(stage_profile(pre, profile)).get(pre, {}).get(ds, {}).get("status")
        if s != "passed":
            raise SystemExit(f"Stage '{stage}' for {ds} needs '{pre}' to pass first (status: {s}).")


def build(ds, cfg, mode="test"):
    if ds == "heart":
        from src.heart_disease.data_loader import build_task
    else:
        from src.isic2019.data_loader import build_task
    return build_task(cfg, mode)


def selected_mu(ds, profile):
    p = results_dir(DS[ds], profile) / "fedprox_selected_mu.json"
    return json.loads(p.read_text())


# ------------------------------------------------------------------ stages
def stage_integrity(ds, cfg, profile, log):
    from src.common.config import RESULTS, DATA
    path = RESULTS / "data_integrity_report.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    if ds == "heart":
        from src.heart_disease.preprocessing import validate
        rep = validate()
    else:
        from src.isic2019.preprocessing import preprocess_images, validate
        from flamby.utils import create_config, write_value_in_config
        from src.isic2019.preprocessing import PROCESSED
        prep = preprocess_images(n_jobs=4)
        log(f"ISIC preprocessing: {prep}")
        rep = validate(n_jobs=4)
        rep["preprocessing"] = prep
        # readable names: metadata strings without the "nan" suffix FLamby's merge adds to non-HAM centres
        names = {str(k): v.replace("_nan", "").replace("nan", "") for k, v in rep["checks"]["centre_names"].items()}
        write_json(DATA / "partitions" / "isic_centre_names.json", names)
        # register the processed folder with FLamby (as its scripts would)
        _, cf = create_config(str(PROCESSED), False, "fed_isic2019")
        write_value_in_config(cf, "download_complete", True)
        write_value_in_config(cf, "preprocessing_complete", rep["passed"])
    rep["validated_at"] = dt.datetime.now().isoformat(timespec="seconds")
    report[DS[ds]] = rep
    write_json(path, report)
    log(f"{ds} integrity passed={rep['passed']}; warnings: {len(rep['warnings'])}")
    return rep["passed"]


def stage_features(ds, cfg, profile, log):
    if ds == "heart":
        return True
    from src.isic2019.feature_extraction import run_all
    run_all(cfg, threads=6, log=log)
    return True


def stage_verify_features(ds, cfg, profile, log):
    if ds == "heart":
        return True
    from src.isic2019.feature_verification import verify
    return verify(cfg, log=log)


def stage_lesion_sensitivity(ds, cfg, profile, log):
    from src.evaluation.lesion_sensitivity import run_lesion_sensitivity
    run_lesion_sensitivity(ds, cfg, profile, build, log)
    return True


def stage_heterogeneity(ds, cfg, profile, log):
    out = results_dir(DS[ds], profile)
    if ds == "heart":
        from src.heart_disease.heterogeneity import analyse
        df, smd, meta = analyse()
        smd.to_csv(out / "feature_smd_by_client.csv", index=False)
    else:
        from src.isic2019.heterogeneity import analyse
        df, meta = analyse(build(ds, cfg).client_names)
    df.to_csv(out / "heterogeneity_report.csv", index=False)
    write_json(out / "heterogeneity_report.json", {"meta": meta, "clients": df.to_dict(orient="records")})
    from src.visualization.heterogeneity_plots import plot_heterogeneity
    plot_heterogeneity(ds, df, meta, profile)
    log(df[["client", "n_train", "jsd_vs_pooled"]].to_string(index=False))
    return True


def stage_baselines(ds, cfg, profile, log):
    from src.common.experiments import run_baselines
    run_baselines(build(ds, cfg), results_dir(DS[ds], profile), cfg["seeds"], log)
    return True


def stage_select_mu(ds, cfg, profile, log):
    from src.common.experiments import mu_range_pilot, select_mu
    out = results_dir(DS[ds], profile)
    vt = build(ds, cfg, "validation")
    pilot = mu_range_pilot(vt, out, seed=cfg["selection_seeds"][0], log=log)
    grid = list(cfg["fedprox"]["mu_grid"] or pilot["mu_grid"])
    best, df = select_mu(vt, out, grid, cfg["selection_seeds"], log=log)
    # Boundary rule (validation only): if the best mu sits at the lower edge of the grid, extend the
    # grid one decade down (at most 3 times); at the upper edge, extend up while mu <= 1/lr.
    for _ in range(3):
        if best == min(grid):
            grid = [float(f"{min(grid) / 10:.0e}")] + grid
        elif best == max(grid) and max(grid) * 10 <= pilot["mu_stability_cap"]:
            grid = grid + [float(f"{max(grid) * 10:.0e}")]
        else:
            break
        log(f"best mu at grid boundary -> extended grid {grid}")
        best, df = select_mu(vt, out, grid, cfg["selection_seeds"], log=log)
    df.to_csv(out / "mu_selection.csv", index=False)
    summ = df.groupby(["strategy", "mu"], dropna=False)[
        ["val_client_mean_balanced_accuracy", "val_client_worst_balanced_accuracy"]].agg(["mean", "std"])
    write_json(out / "fedprox_selected_mu.json", {
        "selected_mu": best, "grid": grid, "selection_metric": cfg["fedprox"]["selection_metric"],
        "selection_seeds": cfg["selection_seeds"], "tie_break": "smaller mu",
        "data": "validation split held out from each client's training data; test data not used",
        "summary": {f"{s}|{m}": {f"{a}_{b}": v for (a, b), v in row.items()} for (s, m), row in summ.iterrows()}})
    log(f"selected mu = {best}\n{summ.to_string()}")
    return True


def stage_federated(ds, cfg, profile, log):
    from src.common.experiments import run_fl_comparison
    mu = selected_mu(ds, profile)["selected_mu"]
    task, out = build(ds, cfg), results_dir(DS[ds], profile)
    run_fl_comparison(task, out, mu, cfg["seeds"], log)
    ext = cfg["extended_rounds"]
    run_fl_comparison(task, out, mu, ext["seeds"], log, nrounds=ext["nrounds"], tag="_extended")
    return True


def stage_loco(ds, cfg, profile, log):
    from src.common.experiments import run_loco
    out = results_dir(DS[ds], profile)
    grid = selected_mu(ds, profile)["grid"]
    run_loco(build(ds, cfg), build(ds, cfg, "validation"), out, grid, cfg["selection_seeds"], cfg["seeds"], log)
    return True


def stage_sensitivity(ds, cfg, profile, log):
    from src.common.experiments import run_mu_sensitivity
    grid = selected_mu(ds, profile)["grid"]
    df = run_mu_sensitivity(build(ds, cfg), results_dir(DS[ds], profile), grid, cfg["seeds"], log)
    from src.visualization.convergence_plots import plot_mu_sensitivity
    plot_mu_sensitivity(ds, df, profile)
    return True


def stage_evaluate(ds, cfg, profile, log):
    from src.evaluation.evaluate import build_tables
    build_tables(ds, cfg, profile, log)
    return True


def stage_communication(ds, cfg, profile, log):
    from src.evaluation.communication_cost import communication_and_convergence
    communication_and_convergence(ds, cfg, profile, log)
    return True


def stage_compare(ds, cfg, profile, log):
    from src.evaluation.compare import compare
    compare(ds, cfg, profile, log)
    return True


def stage_privacy(ds, cfg, profile, log):
    from src.evaluation.membership_inference import run_mia
    run_mia(ds, cfg, profile, build, log)
    return True


def stage_figures(ds, cfg, profile, log):
    from src.visualization.performance_plots import make_figures
    make_figures(ds, cfg, profile, log)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES + ["all", "status"])
    ap.add_argument("--dataset", choices=["heart", "isic", "both"], default="both")
    ap.add_argument("--profile", choices=["smoke", "dev", "full"], default="full")
    a = ap.parse_args()
    if a.stage == "status":
        print(json.dumps(read_status(a.profile), indent=2))
        return
    log = Log(a.profile)
    stages = STAGES if a.stage == "all" else [a.stage]
    for ds in (["heart", "isic"] if a.dataset == "both" else [a.dataset]):
        cfg = load_config(ds, a.profile)
        for stage in stages:
            sp = stage_profile(stage, a.profile)
            if a.stage == "all" and read_status(sp).get(stage, {}).get(ds, {}).get("status") == "passed":
                log(f"[skip] {stage}/{ds} already passed")
                continue
            check_prereq(a.profile, stage, ds)
            log(f"=== {stage} / {ds} / profile={a.profile} === {mem()}")
            set_status(sp, stage, ds, "running")
            t0 = time.time()
            try:
                ok = globals()[f"stage_{stage}"](ds, cfg, a.profile, log)
            except Exception as exc:
                set_status(sp, stage, ds, "failed", error=repr(exc))
                log(f"FAILED {stage}/{ds}: {exc!r}")
                raise
            set_status(sp, stage, ds, "passed" if ok else "failed",
                       duration_seconds=round(time.time() - t0, 1))
            if not ok:
                log(f"{stage}/{ds} did not pass; stopping dependent stages")
                sys.exit(1)


if __name__ == "__main__":
    main()
