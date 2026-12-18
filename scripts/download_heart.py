"""Download the UCI Heart Disease files used by FLamby's Fed-HeartDisease benchmark.

Non-interactive equivalent of
third_party/FLamby/flamby/datasets/fed_heart_disease/dataset_creation_scripts/download.py:
same source URLs and the same MD5 hashes that FLamby publishes. It also records
SHA-256 hashes and provenance in a JSON manifest and registers the folder in
FLamby's dataset config, so FLamby's loaders find it.

The data is released under CC BY 4.0 (no click-through terms):
https://archive.ics.uci.edu/dataset/45/heart+disease

Usage:
    .venv\\Scripts\\python.exe scripts\\download_heart.py [--output-folder data/raw/heart]
"""
import argparse
import datetime as dt
import hashlib
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
# MD5 hashes copied from FLamby's official download script.
FILES = {
    "processed.cleveland.data": "2d91a8ff69cfd9616aa47b59d6f843db",
    "processed.hungarian.data": "22e96bee155b5973568101c93b3705f6",
    "processed.switzerland.data": "9a87f7577310b3917730d06ba9349e20",
    "processed.va.data": "4249d03ca7711e84f4444768c9426170",
}
MAX_RETRIES = 4
MIN_FREE_BYTES = 50 * 1024 * 1024


def file_hash(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            print(f"  downloading {url} (attempt {attempt})")
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            tmp.replace(dest)
            return
        except Exception as exc:  # network errors: bounded retry with backoff
            print(f"  failed: {exc}")
            if attempt == MAX_RETRIES:
                raise
            time.sleep(2 ** attempt)


def main(output_folder: Path) -> int:
    output_folder = output_folder.resolve()
    output_folder.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output_folder).free < MIN_FREE_BYTES:
        print("Insufficient disk space.")
        return 1

    manifest = {
        "dataset": "UCI Heart Disease (for FLamby Fed-HeartDisease)",
        "source": "https://archive.ics.uci.edu/dataset/45/heart+disease",
        "license": "CC BY 4.0",
        "citation": "Janosi, A., Steinbrunn, W., Pfisterer, M., Detrano, R. (1988). "
        "Heart Disease. UCI Machine Learning Repository.",
        "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "files": [],
    }
    ok = True
    for name, md5 in FILES.items():
        dest = output_folder / name
        if dest.exists() and file_hash(dest, "md5") == md5:
            print(f"{name}: already present, MD5 verified")
            status = "verified_existing"
        else:
            download(BASE_URL + name, dest)
            status = "downloaded"
        actual_md5 = file_hash(dest, "md5")
        valid = actual_md5 == md5
        ok &= valid
        print(f"{name}: md5 {'OK' if valid else 'MISMATCH'}")
        manifest["files"].append({
            "name": name, "url": BASE_URL + name, "bytes": dest.stat().st_size,
            "md5_expected": md5, "md5_actual": actual_md5,
            "sha256": file_hash(dest, "sha256"), "md5_valid": valid, "status": status,
        })

    manifest["all_valid"] = ok
    (output_folder / "download_manifest.json").write_text(json.dumps(manifest, indent=2))
    if not ok:
        print("Checksum verification failed; FLamby config not marked complete.")
        return 1

    # Register with FLamby, as its own script does on success.
    from flamby.utils import create_config, write_value_in_config
    _, config_file = create_config(str(output_folder), False, "fed_heart_disease")
    write_value_in_config(config_file, "download_complete", True)
    write_value_in_config(config_file, "preprocessing_complete", True)
    print(f"Registered with FLamby: {config_file}")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output-folder", type=Path,
                   default=Path(__file__).resolve().parents[1] / "data" / "raw" / "heart")
    sys.exit(main(p.parse_args().output_folder))
