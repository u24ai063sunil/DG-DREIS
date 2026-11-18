#!/usr/bin/env python3
"""Produce DG-DREIS_FirstDraft.pdf from Kavya's PDF with a clean IEEE author line."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pymupdf

ATTACHMENT = Path(__file__).resolve().parent / "DG-DREIS_FirstDraft_3.pdf"
REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "DG-DREIS_FirstDraft.pdf"
OUT_PAPER = REPO / "paper" / "DG-DREIS_FirstDraft.pdf"
AUTHOR_LINE = (
    "Abhinav Joshi, Sunil Jaat, Kavya Bhatiya, Ojas Srivastava, "
    "Tanmoy Hazra, and Anupam Shukla"
)
FONT = Path("/System/Library/Fonts/Supplemental/Times New Roman.ttf")
AUTHOR_MARK = "Abhinav Joshi"


def main() -> int:
    if not ATTACHMENT.is_file():
        print(f"Missing attachment PDF: {ATTACHMENT}", file=sys.stderr)
        return 1
    if not FONT.is_file():
        print(f"Missing font: {FONT}", file=sys.stderr)
        return 1

    doc = pymupdf.open(ATTACHMENT)
    page = doc[0]
    author_block: pymupdf.Rect | None = None
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        text = "".join(
            "".join(s["text"] for s in line["spans"]) for line in block["lines"]
        )
        if AUTHOR_MARK in text and ("Director" in text or "Hazra" in text):
            author_block = pymupdf.Rect(block["bbox"])
            break
    if author_block is None:
        hits = page.search_for(AUTHOR_MARK)
        if not hits:
            print("Author line not found on page 1", file=sys.stderr)
            doc.close()
            return 1
        author_block = hits[0]

    pad = 2.0
    r = pymupdf.Rect(
        0,
        author_block.y0 - pad,
        page.rect.width,
        author_block.y1 + pad,
    )
    page.add_redact_annot(r, fill=(1, 1, 1))
    page.apply_redactions()

    fontsize = 10.958900451660156
    font = pymupdf.Font(fontfile=str(FONT))
    text_width = font.text_length(AUTHOR_LINE, fontsize=fontsize)
    x0 = (page.rect.width - text_width) / 2.0
    baseline = author_block.y1 - 1.0

    writer = pymupdf.TextWriter(page.rect, color=(0, 0, 0))
    writer.append((x0, baseline), AUTHOR_LINE, font=font, fontsize=fontsize)
    writer.write_text(page)

    doc.save(OUT, garbage=4, deflate=True)
    doc.close()
    OUT_PAPER.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT, OUT_PAPER)
    print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
