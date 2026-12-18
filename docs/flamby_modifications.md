# Modifications to upstream FLamby

FLamby is cloned to `third_party/FLamby` at commit
`edacf54d5211520583b0133d55ac39b6fda8324b` (2024-06-19) and installed with
`pip install --no-deps -e third_party/FLamby`. The `--no-deps` flag skips heavy
dependencies that this project does not use (opacus, umap-learn, tensorboard, pre-commit).

| File | Change | Reason | Scientific effect |
|---|---|---|---|
| `flamby/datasets/fed_heart_disease/dataset.py` line 90 | `np.NaN` changed to `np.nan` | NumPy 2.x removed the `np.NaN` alias | None: they are the same float NaN object |

## Download-script substitutions (FLamby code unchanged)
- **Heart:** `scripts/download_heart.py` replaces FLamby's interactive `download.py`. It uses the same URLs and FLamby's published MD5 hashes, and writes the same FLamby config keys.
- **ISIC 2019:** FLamby's URL `isic-challenge-data.s3.amazonaws.com/2019/` now serves a
  "moved" HTML stub. `scripts/download_isic2019.py` downloads the same files from
  `isic-archive.s3.amazonaws.com/challenges/2019/`.
