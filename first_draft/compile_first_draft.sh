#!/usr/bin/env bash
# Line-for-line FirstDraft = Kavya's PDF with only the author suffix patched (see patch_author_on_attachment.py).
# Optional: run compile_from_latex.sh to rebuild from main.tex (layout may differ until her .tex is in-repo).
set -euo pipefail
cd "$(dirname "$0")"
python3 patch_author_on_attachment.py
