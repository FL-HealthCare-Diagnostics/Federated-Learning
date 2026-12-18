# Creates .venv, installs CPU PyTorch and the dependencies, and clones and installs FLamby at the pinned commit.
# Idempotent: steps that are already done are skipped. Run from the repository root.
$ErrorActionPreference = "Stop"
$commit = "edacf54d5211520583b0133d55ac39b6fda8324b"
if (-not (Test-Path .venv)) { py -3.12 -m venv .venv }
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements.txt
if (-not (Test-Path third_party\FLamby)) { git clone https://github.com/owkin/FLamby.git third_party\FLamby }
git -C third_party\FLamby checkout $commit
# NumPy-2 compatibility fix, recorded in docs/flamby_modifications.md (np.NaN -> np.nan, same value)
$f = "third_party\FLamby\flamby\datasets\fed_heart_disease\dataset.py"
(Get-Content $f -Raw).Replace('df.replace("?", np.NaN)', 'df.replace("?", np.nan)') | Set-Content $f -NoNewline
& $py -m pip install --no-deps -e third_party\FLamby
& $py -c "import torch, flamby, albumentations; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available(), 'albumentations', albumentations.__version__)"
