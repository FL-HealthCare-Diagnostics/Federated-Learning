"""Download and extract the ISIC 2019 training files required by FLamby Fed-ISIC2019.

FLamby's official script (third_party/FLamby/flamby/datasets/fed_isic2019/
dataset_creation_scripts/download_isic.py) points at
https://isic-challenge-data.s3.amazonaws.com/2019/, which now serves only a
"file has moved" HTML stub. This script downloads the same files from the new
official location, isic-archive.s3.amazonaws.com/challenges/2019/.

Features: disk-space check, HTTP Range resume of partial downloads, bounded
retries, size check against Content-Length, MD5 check where the S3 ETag is a
plain MD5 (single-part uploads), SHA-256 recording, zip integrity test, extraction
that refuses path traversal, skipping of completed steps, and a JSON manifest.

HAM10000 metadata: FLamby ships it (fed_isic2019/dataset_creation_scripts/
HAM10000_metadata), so no HAM10000 download is needed.

License of the ISIC 2019 data: CC BY-NC 4.0, see https://challenge.isic-archive.com/data/#2019

Usage:
    .venv\\Scripts\\python.exe scripts\\download_isic2019.py [--output-folder data/raw/isic2019]
"""
import argparse
import datetime as dt
import hashlib
import json
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://isic-archive.s3.amazonaws.com/challenges/2019/"
FILES = [
    "ISIC_2019_Training_GroundTruth.csv",
    "ISIC_2019_Training_Metadata.csv",
    "ISIC_2019_Training_Input.zip",
]
MAX_RETRIES = 8
CHUNK = 1 << 20
EXTRACT_DIR = "ISIC_2019_Training_Input"
EXPECTED_IMAGES = 25331  # images in the official ISIC 2019 training set


def head(url: str) -> dict:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return {"size": int(r.headers["Content-Length"]),
                "etag": r.headers.get("ETag", "").strip('"')}


def file_hash(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK * 8), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, size: int) -> None:
    """Download url to dest, resuming from dest.part if it exists."""
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, MAX_RETRIES + 1):
        have = part.stat().st_size if part.exists() else 0
        if have == size:
            break
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab") as f:
                if have and r.status != 206:
                    raise RuntimeError("server ignored Range header")
                done, t0, last = have, time.time(), 0.0
                while chunk := r.read(CHUNK):
                    f.write(chunk)
                    done += len(chunk)
                    if time.time() - last > 15:
                        last = time.time()
                        rate = (done - have) / max(last - t0, 1e-6) / 1e6
                        print(f"    {dest.name}: {done / 1e9:.2f}/{size / 1e9:.2f} GB "
                              f"({100 * done / size:.1f}%) {rate:.1f} MB/s", flush=True)
        except Exception as exc:
            print(f"  attempt {attempt} interrupted: {exc}", flush=True)
            if attempt == MAX_RETRIES:
                raise
            time.sleep(min(2 ** attempt, 60))
    if part.stat().st_size != size:
        raise RuntimeError(f"{dest.name}: size {part.stat().st_size} != {size}")
    part.replace(dest)


def safe_extract(zip_path: Path, out_dir: Path) -> int:
    root = out_dir.resolve()
    with zipfile.ZipFile(zip_path) as z:
        members = z.infolist()
        for m in members:
            target = (out_dir / m.filename).resolve()
            if root not in target.parents and target != root:
                raise RuntimeError(f"unsafe path in archive: {m.filename}")
        z.extractall(out_dir)
    return len(members)


def main(out: Path) -> int:
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update({
        "dataset": "ISIC 2019 Challenge training data (for FLamby Fed-ISIC2019)",
        "source_page": "https://challenge.isic-archive.com/data/#2019",
        "base_url": BASE_URL,
        "license": "CC BY-NC 4.0",
        "note": "FLamby's original URL (isic-challenge-data.s3) now redirects here.",
    })
    files = {f["name"]: f for f in manifest.get("files", [])}

    remote = {name: head(BASE_URL + name) for name in FILES}
    need = sum(r["size"] for n, r in remote.items() if not (out / n).exists())
    need += remote["ISIC_2019_Training_Input.zip"]["size"]  # room to extract
    free = shutil.disk_usage(out).free
    print(f"Free disk: {free / 1e9:.1f} GB, needed about {need / 1e9:.1f} GB")
    if free < need * 1.1:
        print("Insufficient disk space.")
        return 1

    for name in FILES:
        dest, r = out / name, remote[name]
        rec = files.get(name, {})
        if dest.exists() and dest.stat().st_size == r["size"] and rec.get("valid"):
            print(f"{name}: already downloaded and verified")
            continue
        if not (dest.exists() and dest.stat().st_size == r["size"]):
            print(f"{name}: downloading {r['size'] / 1e6:.1f} MB", flush=True)
            download(BASE_URL + name, dest, r["size"])
        valid = dest.stat().st_size == r["size"]
        md5 = None
        if "-" not in r["etag"]:  # single-part upload: ETag is the MD5
            md5 = file_hash(dest, "md5")
            valid &= md5 == r["etag"]
        if name.endswith(".zip"):
            with zipfile.ZipFile(dest) as z:
                bad = z.testzip()
            valid &= bad is None
            print(f"{name}: zip CRC test {'passed' if bad is None else 'FAILED at ' + bad}")
        files[name] = {"name": name, "url": BASE_URL + name, "bytes": dest.stat().st_size,
                       "etag": r["etag"], "md5": md5, "sha256": file_hash(dest, "sha256"),
                       "valid": valid,
                       "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
        print(f"{name}: {'verified' if valid else 'VERIFICATION FAILED'}")
        manifest["files"] = list(files.values())
        manifest_path.write_text(json.dumps(manifest, indent=2))
        if not valid:
            return 1

    img_dir = out / EXTRACT_DIR
    n_jpg = len(list(img_dir.glob("*.jpg"))) if img_dir.exists() else 0
    if n_jpg != EXPECTED_IMAGES:
        print("Extracting ISIC_2019_Training_Input.zip ...", flush=True)
        safe_extract(out / "ISIC_2019_Training_Input.zip", out)
        n_jpg = len(list(img_dir.glob("*.jpg")))
    manifest["extracted_images"] = n_jpg
    manifest["extraction_valid"] = n_jpg == EXPECTED_IMAGES
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Extracted images: {n_jpg} (expected {EXPECTED_IMAGES})")
    return 0 if n_jpg == EXPECTED_IMAGES else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output-folder", type=Path,
                   default=Path(__file__).resolve().parents[1] / "data" / "raw" / "isic2019")
    sys.exit(main(p.parse_args().output_folder))
