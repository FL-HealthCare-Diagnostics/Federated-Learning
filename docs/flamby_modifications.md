# Modifications to upstream FLamby

FLamby is cloned to `third_party/FLamby` at commit
`edacf54d5211520583b0133d55ac39b6fda8324b` (2024-06-19) and installed with
`pip install --no-deps -e third_party/FLamby`. The `--no-deps` flag skips heavy
dependencies that this project does not use (opacus, umap-learn, tensorboard, pre-commit).

| File | Change | Reason | Scientific effect |
|---|---|---|---|
| `flamby/datasets/fed_heart_disease/dataset.py` line 90 | `np.NaN` changed to `np.nan` | NumPy 2.x removed the `np.NaN` alias | None: they are the same float NaN object |

## Protocol differences from FLamby (FLamby code unchanged)
- **Heart pooled baseline normalisation:** this project standardises every client with its own training statistics
  for all methods, including pooled training. FLamby's pooled mode (`FedHeartDisease(pooled=True)`) uses pooled-training
  statistics. Scientific effect: the pooled baseline is not FLamby's pooled protocol; see `docs/methodology.md` §2.
- **ISIC backbone:** frozen EfficientNet-B0 with a trained head on cached features, instead of FLamby's full
  fine-tuning (`docs/methodology.md`).

## Download-script substitutions (FLamby code unchanged)
- **Heart:** `scripts/download_heart.py` replaces FLamby's interactive `download.py`. It uses the same URLs and FLamby's published MD5 hashes, and writes the same FLamby config keys.
- **ISIC 2019:** FLamby's URL `isic-challenge-data.s3.amazonaws.com/2019/` now serves a
  "moved" HTML stub. `scripts/download_isic2019.py` downloads the same files from
  `isic-archive.s3.amazonaws.com/challenges/2019/`.

## Library-version behaviour reproduced explicitly (no FLamby file changed)
- **pandas NaN to string:** FLamby's `download_isic.py` builds the centre string as
  `dataset_x + dataset_y.astype(str)`. Under FLamby-era pandas, NaN became `"nan"`, giving centres such as
  `BCN_nan` and `MSK4nan`. pandas 3 keeps NaN missing, so `src/isic2019/preprocessing.py` maps NaN to `"nan"`
  explicitly. This only matters for cross-checking FLamby's shipped `train_test_split`, which defines the partitions.
- **albumentations:** FLamby's ISIC augmentations use the `Flip`, `always_apply` and
  `CoarseDropout(max_holes, max_height, max_width)` APIs, which albumentations 2.x removed. We therefore pin
  albumentations 1.3.1, a FLamby-era release. The augmentation pipeline code is unchanged.
- **HAM10000 metadata path:** the file ships at `flamby/datasets/fed_isic2019/HAM10000_metadata`. This is the
  parent of the scripts folder, as in FLamby's own `download_isic.py`.
