"""Configuration loading and project paths.

Configurations live in configs/*.json, separate from code. Every experiment
record stores the full configuration it was run with.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
COMPARISON = RESULTS / "comparison"
CHECKPOINTS = ROOT / "checkpoints"
LOGS = ROOT / "logs"
DATA = ROOT / "data"


PROFILES = ("smoke", "dev", "full")


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(name: str, profile: str = "full") -> dict:
    """Load configs/<name>_config.json (name: 'heart' or 'isic').

    profile 'full' is the research configuration. 'smoke' and 'dev' apply the
    overrides in the config's "profiles" section, and their outputs go to
    results/_smoke or results/_dev so they can never be mistaken for full results.
    """
    assert profile in PROFILES, profile
    path = CONFIG_DIR / f"{name}_config.json"
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    profiles = cfg.pop("profiles", {})
    if profile != "full":
        cfg = _merge(cfg, profiles[profile])
    cfg["_config_path"] = str(path.relative_to(ROOT))
    cfg["profile"] = profile
    return cfg


def results_root(profile: str = "full") -> Path:
    return RESULTS if profile == "full" else RESULTS / f"_{profile}"


def results_dir(dataset_key: str, profile: str = "full") -> Path:
    """results/heart_disease or results/isic2019 (full profile)."""
    d = results_root(profile) / dataset_key
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")
    tmp.replace(path)  # atomic on the same volume: no half-written records


def _json_default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")
