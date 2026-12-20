"""Seeding, environment snapshots and persistent experiment records.

Determinism: all runs use CPU, fixed seeds for python/numpy/torch, seeded
DataLoader generators, num_workers=0 for training, and
torch.use_deterministic_algorithms(True). Bit-identical results are expected on
this machine and software stack; they are not guaranteed across different CPUs,
thread counts or library versions (floating-point reduction order can differ).
"""
import datetime as dt
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .config import ROOT, write_json

TORCH_THREADS = int(os.environ.get("FLH_TORCH_THREADS", "8"))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(TORCH_THREADS)
    torch.use_deterministic_algorithms(True, warn_only=True)


def seeded_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def environment_info() -> dict:
    import sklearn, scipy, pandas
    try:
        import flamby  # noqa: F401
        import subprocess
        rev = subprocess.run(["git", "-C", str(ROOT / "third_party" / "FLamby"), "rev-parse", "HEAD"],
                             capture_output=True, text=True).stdout.strip()
    except Exception:
        rev = "unknown"
    return {
        "python": sys.version.split()[0],
        "os": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "sklearn": sklearn.__version__,
        "scipy": scipy.__version__,
        "flamby_commit": rev,
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
    }


class ExperimentRecord:
    """One JSON file per experiment: results/<dataset>/runs/<exp_id>.json.

    A record with status 'completed' makes the experiment skippable, which keeps
    the pipeline idempotent and resumable after interruptions.
    """

    def __init__(self, runs_dir: Path, exp_id: str, info: dict):
        self.path = Path(runs_dir) / f"{exp_id}.json"
        self.data = {"experiment_id": exp_id, **info, "status": "running",
                     "environment": environment_info(),
                     "start_time": dt.datetime.now().isoformat(timespec="seconds")}
        self._t0 = time.perf_counter()

    @staticmethod
    def completed(runs_dir: Path, exp_id: str):
        p = Path(runs_dir) / f"{exp_id}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            if d.get("status") == "completed":
                return d
        return None

    def start(self):
        write_json(self.path, self.data)
        return self

    def finish(self, **results):
        self.data.update(results)
        self.data["end_time"] = dt.datetime.now().isoformat(timespec="seconds")
        self.data["duration_seconds"] = round(time.perf_counter() - self._t0, 3)
        self.data["status"] = "completed"
        write_json(self.path, self.data)
        return self.data

    def fail(self, error: str):
        self.data["status"] = "failed"
        self.data["error"] = error
        self.data["end_time"] = dt.datetime.now().isoformat(timespec="seconds")
        write_json(self.path, self.data)
