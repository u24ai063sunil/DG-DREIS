# Response to review (24 Oct 2026) — edits applied

Edits were made in `paper/main.tex`, `paper/supplementary_material.tex` (synced to `paper/final/`), and selected lines in `paper_final/main.tex`.

| Review item | Action |
|-------------|--------|
| **GM pooled equation** | Display equation for $\text{GM}_{10}=\sqrt{\text{GM}_1\cdot\text{GM}_2}\approx 0.9903$ added in supplement; footnote clarifies product $\neq$ GM. |
| **Direction-adaptive vs 1.10× rule** | Abstract, contributions, §V.D, supplement Table S7 note: wins reported but **not** “confirmed improvement” under preregistered threshold. |
| **Adjacency “necessary/essential”** | Contributions and conclusion: **area weighting** necessary; contact adjacency = chosen interface treatment; ablation already showed A_adj negligible. |
| **335 vs 343.8 leaves / 46%** | Cohort labels (10-seed vs 15-seed); leaf counts described as **partition size only**, not runtime efficiency. |
| **Sampling &lt;2%** | Replaced with **1.6–3.3%** (0.5 ms vs 15–30 ms backward). |
| **Rebuild 0.22 s vs 7.5 ms** | Text now: ~29 partition-changing rebuilds on a representative Burgers run; decisions every $K_G$ but rebuild only on topology change. |
| **“Strictly valid and unbiased”** | Softened to paired internal consistency; no global unbiasedness claim. |
| **ε bias ~10⁻¹⁰** | Removed in supplement; ε described as stabilizer only. |
| **Candidate pool refresh** | Main §IV: pool fixed at init; CSR repartition on split/merge. |

**Not done in this pass (needs data or new experiments):** independent log/hash audit ledger, matched wall-clock vs fine fixed DREIS, expanded Allen–Cahn/VCMS numbers in main text, LaTeX PDF rebuild (no `pdflatex` on this machine).

**Suggested next step for Kavya:** Rebuild `main.pdf` and `supplementary_material.pdf` locally (`pdflatex` + `bibtex`) and spot-check abstract/conclusion against Table II and Supplement Table S7.
