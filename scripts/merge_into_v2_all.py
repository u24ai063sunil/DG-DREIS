#!/usr/bin/env python3
"""Copy run folders into results/v2_all, skipping any path that already has final.json."""
from __future__ import annotations

import argparse
import os
import shutil


def merge(src: str, dst: str = "results/v2_all") -> tuple[int, int]:
    n_new = n_skip = 0
    for dirpath, _, files in os.walk(src):
        base = os.path.basename(dirpath)
        if not base.startswith("seed") or "final.json" not in files:
            continue
        rel = os.path.join(*dirpath.split(os.sep)[-3:])
        target = os.path.join(dst, rel)
        if os.path.exists(os.path.join(target, "final.json")):
            n_skip += 1
            continue
        shutil.copytree(dirpath, target, dirs_exist_ok=True)
        n_new += 1
    return n_new, n_skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", nargs="+", help="directories containing .../exp/setting/seed*/final.json")
    p.add_argument("-d", "--dst", default="results/v2_all")
    args = p.parse_args()
    os.makedirs(args.dst, exist_ok=True)
    total_new = total_skip = 0
    for src in args.sources:
        n_new, n_skip = merge(src, args.dst)
        print(f"{src}: +{n_new} new, {n_skip} skipped")
        total_new += n_new
        total_skip += n_skip
    print(f"total: {total_new} new, {total_skip} skipped -> {args.dst}")


if __name__ == "__main__":
    main()
