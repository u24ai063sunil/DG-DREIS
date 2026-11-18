#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tectonic -X compile main.tex
cp -f main.pdf ../DG-DREIS_FirstDraft_from_latex.pdf
echo "Wrote ../DG-DREIS_FirstDraft_from_latex.pdf (not line-matched to attachment until source syncs)."
