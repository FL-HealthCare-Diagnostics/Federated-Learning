import json

import numpy as np
import torch

from src.common.experiments import run_baselines
from src.common.reproducibility import ExperimentRecord
from src.common.task import predict
from tests.conftest import make_toy_task


def test_experiment_record_lifecycle_and_skip(tmp_path):
    rec = ExperimentRecord(tmp_path, "x", {"seed": 1}).start()
    assert ExperimentRecord.completed(tmp_path, "x") is None
    rec.finish(metric=0.5)
    d = ExperimentRecord.completed(tmp_path, "x")
    assert d["metric"] == 0.5 and d["status"] == "completed" and "torch" in d["environment"]


def test_failed_record_is_not_treated_as_completed(tmp_path):
    ExperimentRecord(tmp_path, "y", {}).start().fail("boom")
    assert ExperimentRecord.completed(tmp_path, "y") is None


def test_baselines_resume_and_checkpoint_roundtrip(tmp_path, monkeypatch):
    import src.common.experiments as ex
    monkeypatch.setattr(ex, "CHECKPOINTS", tmp_path / "ckpt")
    task = make_toy_task()
    df1 = run_baselines(task, tmp_path, seeds=[0], log=lambda *a: None)
    runs = sorted((tmp_path / "runs").glob("*.json"))
    assert len(runs) == 3  # pooled + 2 local
    mtimes = [p.stat().st_mtime for p in runs]
    df2 = run_baselines(task, tmp_path, seeds=[0], log=lambda *a: None)  # all skipped
    assert [p.stat().st_mtime for p in runs] == mtimes
    assert df1.equals(df2)
    rec = json.loads((tmp_path / "runs" / "toy_pooled_s0.json").read_text())
    # restoring the checkpoint reproduces the recorded pooled-test metrics exactly
    m = task.model_fn()
    m.load_state_dict(torch.load(tmp_path / "ckpt" / "_test" / "toy" / "toy_pooled_s0.pt"))
    ys, ps = [], []
    for d in task.test:
        y, p, _ = predict(task, m, d)
        ys.append(y)
        ps.append(p)
    restored = task.metric_fn(np.concatenate(ys), np.concatenate(ps))
    assert restored["accuracy"] == rec["pooled"]["accuracy"]
    assert restored["roc_auc"] == rec["pooled"]["roc_auc"]
