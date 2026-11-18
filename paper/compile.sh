#!/usr/bin/env bash
# Rebuild main + supplementary PDFs (requires tectonic: brew install tectonic)
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v tectonic >/dev/null; then
  echo "Install tectonic: brew install tectonic"
  exit 1
fi
tectonic -X compile main.tex
tectonic -X compile supplementary_material.tex
cp -f main.pdf final/main.pdf
cp -f main.pdf final/DG-DREIS_Final_Manuscript.pdf
cp -f supplementary_material.pdf final/supplementary_material.pdf 2>/dev/null || true
echo "Done: main.pdf ($(du -h main.pdf | cut -f1)), supplementary_material.pdf"
