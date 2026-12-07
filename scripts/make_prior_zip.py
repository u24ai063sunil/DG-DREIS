#!/usr/bin/env python3
"""Builds kaggle/results_prior_nb29.zip: the existing runs that notebook 29 pairs its new runs with, so its report is
complete on Kaggle (notebook 26's report lacked its earlier seeds for want of this). Only final.json and config.json
are packed (all the report reads); the restore step on Kaggle treats a run with final.json as finished.
Run from the project root: .venv/bin/python scripts/make_prior_zip.py"""
from __future__ import annotations

import os
import sys
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dreis_lab.experiments import NB21_FAMILY  # noqa: E402

SRC = "results/v2_all"
B, S = "burgers", "schrodinger"
NEED = ([(e, B, range(2000, 2015)) for e in ("C3q", "C1q")]
        + [("A_lit", B, range(2010, 2015))]
        + [("C3q", S, range(2000, 2010)), ("E1", S, range(2000, 2005))]
        + [(e, B, range(2000, 2010)) for e in ("C1", "C3", "E1", "E3")]
        + [(e, B, range(2000, 2005)) for g in NB21_FAMILY for e in NB21_FAMILY[g] if e.startswith("G")])


def main(out="kaggle/results_prior_nb29.zip"):
    n, missing = 0, []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for e, s, seeds in NEED:
            for sd in seeds:
                d = os.path.join(SRC, e, s, f"seed{sd}")
                if not os.path.exists(os.path.join(d, "final.json")):
                    missing.append(d); continue
                for f in ("final.json", "config.json"):
                    if os.path.exists(os.path.join(d, f)):
                        z.write(os.path.join(d, f), os.path.join("v2", e, s, f"seed{sd}", f))
                n += 1
    print(f"{out}: {n} runs" + (f"; MISSING {len(missing)}: {missing[:5]}" if missing else ""))
    return not missing


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
