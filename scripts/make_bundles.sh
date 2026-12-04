#!/usr/bin/env bash
# Builds the two zips to upload as Kaggle Datasets: dreis-lab-code and dreis-lab-data.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p kaggle
rm -f kaggle/dreis-lab-code.zip kaggle/dreis-lab-data.zip
zip -qr kaggle/dreis-lab-code.zip dreis_lab tests pyproject.toml docs -x '*__pycache__*' 'docs/paper/*.pdf'
zip -qj kaggle/dreis-lab-data.zip data/*.mat data/*.npz
ls -la kaggle
