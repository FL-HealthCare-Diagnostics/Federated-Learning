"""Phase 3.2 / 3.3: Fed-ISIC2019 preparation and integrity validation.

Preparation follows FLamby's official procedure (fed_isic2019/dataset_creation_scripts):
  1. Build ISIC_2019_Training_Metadata_FL.csv. Centres come from the ISIC 2019 metadata
     lesion_id prefix, expanded with the HAM10000 metadata that FLamby ships. This uses
     exactly the logic of download_isic.py and is used here to verify FLamby's shipped
     train_test_split file.
  2. Resize every image so its shorter side is 224 px (bilinear) and apply colour
     constancy (Shades of Grey), using an exact copy of FLamby's `resize_and_maintain` and FLamby's
     own `color_constancy` function.

Non-destructive deviation: FLamby's download script deletes the raw images that have no
centre information. We leave data/raw untouched and preprocess only the 23,247 images
listed in FLamby's split file. Those are the images that remain after FLamby's deletion,
so the result is the same.
Preprocessed images go to data/processed/isic2019/ISIC_2019_Training_Input_preprocessed,
keeping raw and processed data separate. The FLamby loader is pointed there via data_path.
"""
import hashlib
import importlib
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image

import flamby.datasets.fed_isic2019 as fisic
from src.common.config import DATA

RAW = DATA / "raw" / "isic2019"
PROCESSED = DATA / "processed" / "isic2019"
PRE_DIR = PROCESSED / "ISIC_2019_Training_Input_preprocessed"
FLAMBY_SCRIPTS = Path(fisic.__file__).parent / "dataset_creation_scripts"
SPLIT_FILE = FLAMBY_SCRIPTS / "train_test_split"
HAM_META = FLAMBY_SCRIPTS.parent / "HAM10000_metadata"  # download_isic.py: parent_script_directory
CLASS_NAMES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
REFERENCE = {"train": [9930, 3163, 2691, 1807, 655, 351], "test": [2483, 791, 672, 452, 164, 88]}


def build_fl_metadata() -> pd.DataFrame:
    """Exact replica of the metadata logic in FLamby's download_isic.py (minus file deletion)."""
    meta = pd.read_csv(RAW / "ISIC_2019_Training_Metadata.csv")
    gt = pd.read_csv(RAW / "ISIC_2019_Training_GroundTruth.csv")
    ham = pd.read_csv(HAM_META).rename(columns={"image_id": "image"})
    ham = ham.drop(["age", "sex", "localization", "lesion_id", "dx", "dx_type"], axis=1)
    assert (meta["image"] == gt["image"]).all(), "Metadata/GroundTruth order mismatch"
    keep = meta["lesion_id"].notna()
    meta, gt = meta[keep].copy(), gt[keep].copy()
    meta["dataset"] = meta["lesion_id"].str[:4]
    res = pd.merge(meta, ham, how="left", on="image")
    # FLamby used `res["dataset_y"].astype(str)`. Under the pandas of FLamby's era this turned NaN into
    # "nan" (giving e.g. "BCN_nan"). Recent pandas keeps NaN missing, so the string is produced explicitly
    # to keep FLamby's behaviour.
    res["dataset"] = res["dataset_x"] + res["dataset_y"].astype(object).where(res["dataset_y"].notna(), "nan").astype(str)
    res = res.drop(["dataset_x", "dataset_y", "lesion_id"], axis=1)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    res.to_csv(PROCESSED / "ISIC_2019_Training_Metadata_FL.csv", index=False)
    return res


def _flamby_resize_fn():
    """Import FLamby's resize_and_maintain without running its module-level config logic."""
    sys.path.insert(0, str(FLAMBY_SCRIPTS))
    cc = importlib.import_module("color_constancy").color_constancy

    # Exact copy of FLamby resize_images.resize_and_maintain (its module cannot be imported
    # without triggering config checks at import time). Shorter edge -> sz, bilinear, colour constancy.
    def resize_and_maintain(path, output_path, sz, use_cc):
        fn = os.path.basename(path)
        img = Image.open(path)
        size = sz[0]
        old_size = img.size
        ratio = float(size) / min(old_size)
        new_size = tuple([int(x * ratio) for x in old_size])
        img = img.resize(new_size, resample=Image.BILINEAR)
        if use_cc:
            img = cc(np.array(img))
            img = Image.fromarray(img)
        img.save(os.path.join(output_path, fn))
    return resize_and_maintain


def preprocess_images(n_jobs: int = 4) -> dict:
    """Idempotent: images already present in PRE_DIR are skipped."""
    PRE_DIR.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(SPLIT_FILE)
    todo = [i for i in split["image"] if not (PRE_DIR / f"{i}.jpg").exists()]
    print(f"Preprocessing {len(todo)} of {len(split)} images (others already done)", flush=True)
    fn = _flamby_resize_fn()
    src = RAW / "ISIC_2019_Training_Input"
    for start in range(0, len(todo), 2000):
        chunk = todo[start:start + 2000]
        Parallel(n_jobs=n_jobs)(delayed(fn)(str(src / f"{i}.jpg"), str(PRE_DIR), (224, 224), True)
                                for i in chunk)
        print(f"  {min(start + 2000, len(todo))}/{len(todo)}", flush=True)
    done = sum((PRE_DIR / f"{i}.jpg").exists() for i in split["image"])
    return {"n_expected": len(split), "n_preprocessed": done}


def _check_image(path: Path, full_decode: bool):
    try:
        with Image.open(path) as im:
            size, mode = im.size, im.mode
            if full_decode:
                im.load()
            else:
                im.verify()
        return size, mode, None
    except Exception as exc:  # corrupted or unreadable
        return None, None, repr(exc)


def _md5(path: Path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def validate(n_jobs: int = 4) -> dict:
    rep = {"raw_path": "data/raw/isic2019", "processed_path": "data/processed/isic2019",
           "checks": {}, "clients": {}, "warnings": []}
    c = rep["checks"]
    raw_dir = RAW / "ISIC_2019_Training_Input"
    raw_files = sorted(p for p in raw_dir.iterdir() if p.is_file())
    c["raw_file_extensions"] = dict(Counter(p.suffix.lower() for p in raw_files))
    raw_jpg = [p for p in raw_files if p.suffix.lower() == ".jpg"]
    c["raw_image_files"] = len(raw_jpg)

    gt = pd.read_csv(RAW / "ISIC_2019_Training_GroundTruth.csv")
    meta = pd.read_csv(RAW / "ISIC_2019_Training_Metadata.csv")
    split = pd.read_csv(SPLIT_FILE)
    c["ground_truth_rows"], c["metadata_rows"], c["split_rows"] = len(gt), len(meta), len(split)
    c["ground_truth_columns"] = list(gt.columns)
    c["duplicate_ids"] = {"ground_truth": int(gt.image.duplicated().sum()),
                          "metadata": int(meta.image.duplicated().sum()),
                          "split": int(split.image.duplicated().sum())}
    raw_ids = {p.stem for p in raw_jpg}
    c["ground_truth_ids_missing_image"] = int((~gt.image.isin(raw_ids)).sum())
    c["images_without_ground_truth"] = len(raw_ids - set(gt.image))
    onehot = gt[CLASS_NAMES + ["UNK"]].values
    c["ground_truth_rows_not_one_hot"] = int((onehot.sum(1) != 1).sum())
    c["ground_truth_class_counts"] = {k: int(v) for k, v in gt[CLASS_NAMES + ["UNK"]].sum().items()}

    # Split file: labels agree with the ground truth, 8 classes, no UNK
    m = split.merge(gt, on="image", suffixes=("", "_gt"))
    c["split_ids_in_ground_truth"] = int(len(m))
    c["split_target_matches_ground_truth_argmax"] = bool(
        (m["target"].values == m[[f"{k}_gt" for k in CLASS_NAMES]].values.argmax(1)).all())
    c["split_unk_labels"] = int(m["UNK_gt"].sum())
    c["n_classes"] = int(split.target.nunique())
    c["split_ids_missing_raw_image"] = int((~split.image.isin(raw_ids)).sum())

    # Centres: reproduce FLamby's metadata pipeline and compare with the shipped split file
    fl = build_fl_metadata()
    c["metadata_rows_without_lesion_id"] = int(meta.lesion_id.isna().sum())
    c["fl_metadata_rows"] = len(fl)
    mm = split.merge(fl[["image", "dataset"]], on="image", how="left")
    c["split_images_without_reproduced_centre"] = int(mm.dataset.isna().sum())
    ct = pd.crosstab(mm.center, mm.dataset)
    c["centre_vs_metadata_dataset_crosstab"] = {int(k): {kk: int(vv) for kk, vv in row.items() if vv}
                                                for k, row in ct.iterrows()}
    one_to_one = all((row > 0).sum() == 1 for _, row in ct.iterrows()) and all((ct[col] > 0).sum() == 1 for col in ct)
    c["centre_mapping_one_to_one"] = bool(one_to_one)
    names = {int(k): row.idxmax() for k, row in ct.iterrows()}
    c["centre_names"] = names
    c["fl_images_not_in_split"] = int((~fl.image.isin(split.image)).sum())

    # Lesion-level leakage: the same lesion in both train and test of the official split
    lm = split.merge(meta[["image", "lesion_id"]], on="image", how="left")
    lt = lm.groupby("lesion_id")["fold"].nunique()
    c["lesions_total"] = int(lm.lesion_id.nunique())
    c["lesions_with_multiple_images"] = int((lm.lesion_id.value_counts() > 1).sum())
    c["lesions_in_both_train_and_test"] = int((lt > 1).sum())
    c["test_images_sharing_lesion_with_train"] = int(lm[lm.lesion_id.isin(lt[lt > 1].index) & (lm.fold == "test")].shape[0])

    # Image readability, dimensions and exact-duplicate files (split images)
    sel = [raw_dir / f"{i}.jpg" for i in split.image]
    res = Parallel(n_jobs=n_jobs)(delayed(_check_image)(p, False) for p in sel)
    bad = [str(p.name) for p, r in zip(sel, res) if r[2] is not None]
    sizes = Counter(r[0] for r in res if r[0])
    c["raw_unreadable_images"] = bad
    c["raw_image_modes"] = dict(Counter(r[1] for r in res if r[1]))
    c["raw_image_size_top10"] = {f"{w}x{h}": n for (w, h), n in sizes.most_common(10)}
    c["raw_distinct_sizes"] = len(sizes)
    hashes = Parallel(n_jobs=n_jobs)(delayed(_md5)(p) for p in sel)
    dup = pd.Series(hashes).duplicated(keep=False)
    c["raw_exact_duplicate_files"] = int(dup.sum())
    dup_ids = split.image[dup.values]
    c["raw_exact_duplicate_examples"] = dup_ids.head(10).tolist()

    pre = [PRE_DIR / f"{i}.jpg" for i in split.image]
    exists = [p.exists() for p in pre]
    c["preprocessed_missing"] = int(len(pre) - sum(exists))
    pres = Parallel(n_jobs=n_jobs)(delayed(_check_image)(p, True) for p in pre if p.exists())
    c["preprocessed_unreadable"] = int(sum(r[2] is not None for r in pres))
    short = Counter(min(r[0]) for r in pres if r[0])
    c["preprocessed_shorter_side_counts"] = {int(k): int(v) for k, v in short.items()}

    # Client-wise counts and class distributions
    ok = True
    for k in range(6):
        e = {"name": names.get(k)}
        for fold in ("train", "test"):
            s = split[(split.center == k) & (split.fold == fold)]
            e[fold] = {"n": int(len(s)), "matches_reference": int(len(s)) == REFERENCE[fold][k],
                       "class_counts": {CLASS_NAMES[t]: int((s.target == t).sum()) for t in range(8)}}
            ok &= e[fold]["matches_reference"]
        rep["clients"][str(k)] = e
    rep["totals"] = {f: int((split.fold == f).sum()) for f in ("train", "test")}

    if c["lesions_in_both_train_and_test"]:
        rep["warnings"].append(
            f"{c['lesions_in_both_train_and_test']} lesions have images in both train and test of the "
            f"official FLamby split ({c['test_images_sharing_lesion_with_train']} test images). "
            "This lesion-level overlap is a property of the benchmark split. It is kept unchanged, "
            "and test scores may be optimistic because of it.")
    if c["raw_exact_duplicate_files"]:
        rep["warnings"].append(f"{c['raw_exact_duplicate_files']} split images are byte-identical "
                               "to another image. They are kept as in the benchmark.")
    rep["passed"] = bool(
        ok and c["n_classes"] == 8 and c["split_unk_labels"] == 0 and c["duplicate_ids"]["split"] == 0
        and c["split_ids_missing_raw_image"] == 0 and not bad and c["preprocessed_missing"] == 0
        and c["preprocessed_unreadable"] == 0 and c["split_target_matches_ground_truth_argmax"]
        and c["centre_mapping_one_to_one"] and c["split_images_without_reproduced_centre"] == 0
        and len(split) == 23247)
    return rep
