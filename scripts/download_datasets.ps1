# Downloads and verifies both raw datasets. Already-verified files are skipped, and the ISIC zip resumes if interrupted.
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
& $py scripts\download_heart.py
& $py -u scripts\download_isic2019.py
