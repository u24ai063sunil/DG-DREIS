# DG-DREIS conference FirstDraft

## Canonical PDF (line-matched to Kavya's draft)

```bash
./compile_first_draft.sh
```

This runs `patch_author_on_attachment.py`: copies attachment **`DG-DREIS_FirstDraft_3.pdf`**, replaces only `Director of SVNIT` → `Anupam Shukla`, and writes root **`DG-DREIS_FirstDraft.pdf`** (7 pages, `pdftotext` identical except line 4 of the author block).

Update `ATTACHMENT` in the Python script if a newer source PDF is provided.

## LaTeX (in progress; not yet line-identical)

`main.tex` is our best-effort reconstruction. Rebuild with:

```bash
./compile_from_latex.sh
```

Output: `DG-DREIS_FirstDraft_from_latex.pdf` — use only when editing body text until Kavya's Overleaf `main.tex` lands in `first_draft/main.tex`.
