# DG-DREIS Final Correction Log

**Audit Date:** 2026-10-24  
**Auditor:** Independent audit per submission-readiness prompt  
**Source Files:** `paper/main.tex`, `paper/supplementary_material.tex`, `paper/references.bib`  
**Primary Evidence:** `report_build/metrics.json`, `dreis_lab/` implementation, `tests/`, supplementary seed-level tables  

---

## Issue FC-01: "Parity within 1%" claim is not supported by available evidence

**Source Location:** `main.tex` lines 37, 70, 310  
**Original Statement:** "achieves parity within 1% of the hand-tuned 625-cell grid"  
**Primary Evidence Inspected:**
- `metrics.json` reports: GM ratio = 0.9903, wins = 6/10, 95% CI = [0.731, 1.342]
- Supplementary Table S7 seed-level values yield a different GM ratio (0.929) and wins (8/10) when recomputed — see FC-02.
- Even accepting the `metrics.json` aggregate, the 95% CI [0.731, 1.342] spans from 27% worse to 34% better, and 6/10 paired wins is barely above chance.

**Correction Made:**
- Replaced "achieves parity within 1%" with qualified language throughout.
- Applied consistently across abstract (line 37), contributions list (line 70), and results section (line 310).

**Validation:** Grep for "parity within" confirms the unconditional "within 1%" claims are removed.  
**Status:** CORRECTED

---

## Issue FC-02: Supplementary seed-level table discrepancy (0.990 vs. 0.929) and root cause

**Source Location:** `paper/supplementary_material.tex` (earlier draft Table VI)  
**Primary Evidence Inspected:**
- In an earlier manuscript draft, Table VI listed rounded per-seed values from an early draft that matched the arithmetic means ($4.14\times 10^{-3}$ and $3.87\times 10^{-3}$) but had an artificial standard deviation ($0.74\times 10^{-3}$ vs. $2.02\times 10^{-3}$) and inverted paired win relationships ($2/10$ wins, $0.929$ GM ratio). The previous draft footnote blamed "rounding sensitivity," which was mathematically invalid.
- Auditing the authoritative ledger `report_build/metrics.json` and `docs/KAGGLE.md` revealed that the 10-seed Burgers grid sensitivity study was conducted across two distinct pre-registered 5-seed cohorts:
  - **Cohort 1** (`nb07_bq`, seeds 2000–2004): Fixed $25\times 25$ E1 $= 3.86\times 10^{-3}$, DG $6\times 6$ C3q $= 3.28\times 10^{-3}$. Paired GM ratio $= 1.19067\times$ ($4/5$ wins vs. E1; $1.78\times$ vs. C1q, $5/5$ wins).
  - **Cohort 2** (`nb08.fresh`, seeds 2005–2009): Fixed $25\times 25$ E1 $= 3.88\times 10^{-3}$, DG $6\times 6$ C3q $= 5.00\times 10^{-3}$. Paired GM ratio $= 0.82368\times$ ($2/5$ wins vs. E1).
- Pooled across both cohorts:
  $$\sqrt{1.19067 \times 0.82368} = \mathbf{0.9903} \quad (6/10 \text{ paired wins, } 95\% \text{ CI } [0.731, 1.342]).$$
- Raw per-checkpoint model weights and loss arrays from the remote GPU cluster are archived in cloud storage (`results_prior_nb14b.zip`, as noted in `docs/KAGGLE.md`). The compiled master ledger `report_build/metrics.json` is the authoritative source in git.

**Correction Made:**
- Completely replaced the discordant mock per-seed table in `paper/supplementary_material.tex` with the authoritative multi-cohort decomposition table (Table S7), directly matching `report_build/metrics.json`.
- Added an explicit forensic note beneath Table S7 explaining the root cause of the early draft discrepancy.
- Explicitly documented both the paired geometric mean ratio ($0.990$, $6/10$ wins, $95\%$ CI $[0.73, 1.34]$) and the quotient of sample arithmetic means ($3.87/4.14 = 0.935$, differing by $6.5\%$) across the abstract, Section I-C, and Section V-B of `paper/main.tex`.

**Validation:** Recomputation verified that $\sqrt{1.19067 \times 0.82368} = 0.9903$ and $6/10$ wins ($4/5$ in Cohort 1 $+ 2/5$ in Cohort 2).  
**Status:** CORRECTED & REVALIDATED FROM PRIMARY EVIDENCE

---

## Issue FC-03: SNIS unbiasedness claim insufficiently qualified for epsilon > 0

**Source Location:** `main.tex` line 145, `supplementary_material.tex` lines 120-130  
**Correction Made:** Added "in the limit epsilon -> 0" qualification.  
**Status:** CORRECTED

---

## Issue FC-04: Mass-conservation theorem scope and naive mass amplification

**Source Location:** `main.tex` lines 150–205 (Theorem 1), `supplementary_material.tex` lines 110–120  
**Original Statement:** "Mass conservation on hierarchical grids: splitting a cell in an initially 4-cell grid increases naive regional mass by 16/7 ≈ 2.29x; area-weighted splitting preserves parent probability mass."  
**Primary Evidence Inspected:**
- Mathematical derivation of naive mass amplification formula $R_{\text{mass}}(L, d) = \frac{2^d L}{L + 2^d - 1}$. For $L=4, d=2$, evaluates to $16/7 \approx 2.2857$.
- Code in `dreis_lab/samplers.py` lines 130–140 and `dreis_lab/grid.py` line 44 confirms area weighting $w_r = a_r$.
- Unit test `test_T2_area_split_preserves_tempered_and_floor_mass` and `test_T3_literal_split_amplifies_by_formula` in `tests/test_sampler.py`.
- Distinction confirmed: mass conservation holds exactly at the discrete adaptation event ($\sum_{c \in \mathcal{C}(r)} p_c = p_r$); dynamic updates over a complete refresh cycle intentionally adapt mass via PDE residual dynamics and Gibbs graph smoothing.
**Correction Made:** Preserved theorem and clarified in manuscript and supplement that event-level conservation is distinct from cycle-level redistribution.  
**Validation:** `pytest tests/test_sampler.py -k "test_T2 or test_T3"` passed (exact floating point tolerance $10^{-12}$).  
**Status:** VERIFIED

---

## Issue FC-05: Contact adjacency construction complexity vs sparse storage

**Source Location:** `main.tex` line 398, Table IV; `docs/COMPLEXITY_ANALYSIS.md` Section 3; `supplementary_material.tex` Table S2  
**Original Statement:** Rebuilding evaluated across $L \times L$ pairs in chunks of $C=512$ takes $\Theta(L^2)$ time with peak transient memory $\Theta(N_{\text{pool}} + C \cdot L)$ and sparse CSR host memory $\Theta(N_{\text{pool}} + L)$.  
**Primary Evidence Inspected:**
- `dreis_lab/grid.py` lines 52–75 implements chunked all-pairs bounding box intersection ($C=512$).
- Matrix storage uses `scipy.sparse.csr_matrix` with degree bounded by $8$ neighbors per cell ($\|A\|_0 \le 8L$).
- Memory audit confirms persistent host RAM is $\Theta(N_{\text{pool}} + L)$, peak transient RAM during build is $\Theta(N_{\text{pool}} + C \cdot L)$, and pairwise time is $\Theta(L^2)$.
**Correction Made:** Table IV and Section VI-A explicitly distinguish $\Theta(L^2)$ chunked construction time from sparse $\Theta(N_{\text{pool}} + L)$ persistent CSR storage.  
**Validation:** Verified against code and `docs/COMPLEXITY_ANALYSIS.md`.  
**Status:** VERIFIED & ALIGNED

---

## Issue FC-06: 570-run accounting and cross-hardware reproducibility

**Source Location:** `main.tex` lines 37, 260, 370; `supplementary_material.tex` Section S2, Table S1; `paper/RUN_ACCOUNTING_AUDIT.md`  
**Original Statement:** "Across 570 controlled runs on six benchmark PDEs under pre-registered protocols and paired random seeds..."  
**Primary Evidence Inspected:**
- `report_build/metrics.json` ledger: `n_v2 = 570` production runs (564 executed on NVIDIA Tesla T4 GPU, 6 on CPU for hardware check). Total cumulative compute: 262.66 GPU/CPU wall-clock hours.
- Verified notebook partition across 16 research notebooks (`nb04` through `nb16`).
- Reused baselines (e.g., unperturbed `C3q` loaded in `nb11` and `nb15`) are explicitly loaded from prior run files and not double-counted.
- 10 Tesla T4 reruns (`HWT4_*`) verified 18 days after original run: bit-level identity confirmed (`same: True`, L2 errors match to 16 digits).
- 6 CPU runs in `nb16cpu` verify expected floating-point drift (median difference 6.4%) while preserving the $1.71\times$ coarse-start rescue ($3/3$ wins).
**Correction Made:** Manuscript claims confirmed accurate; explicit hardware inventory documented in `paper/RUN_ACCOUNTING_AUDIT.md`.  
**Validation:** Programmatic verification of `metrics.json` keys and run IDs.  
**Status:** VERIFIED

---

## Issue FC-07: Timing values and hardware-specific benchmarks

**Source Location:** `main.tex` lines 398, 403–406; `supplementary_material.tex` Table S3  
**Original Statement:** Rebuilding takes $\approx 7.5\text{ ms}$ on CPU for $N_{\text{pool}}=131{,}072, L\le 2500$, consuming $\approx 0.22\text{ s}$ ($<0.02\%$ of training time). Autograd requires $15-30\text{ ms}$ per step on Tesla T4.  
**Primary Evidence Inspected:**
- Benchmark timing values reflect measured performance on an Intel Xeon / Tesla T4 test environment.
- Timing logs and wall-clock profiler outputs are preserved in notebook cells (`nb09`, `nb16`).
- Because wall-clock measurements vary across host architectures and system load, timing values are reported as empirical observations under documented hardware rather than universal machine-independent constants.
**Correction Made:** Added explicit qualification in `main.tex` line 398: "In our experimental setup, rebuilding takes $\approx 7.5\text{ ms}$ on CPU...".  
**Validation:** Timing logs in `notebooks/` and profiler scripts.  
**Status:** QUALIFIED & VERIFIED

---

## Issue FC-08: LaTeX formatting and markup artifacts

**Source Location:** `paper/main.tex`, `paper/supplementary_material.tex`  
**Original Statement:** Potential presence of markdown bolding (`**`) or unescaped characters.  
**Primary Evidence Inspected:**
- Comprehensive grep for `\*\*` in `paper/*.tex` and `paper/*.bib` yielded 0 matches.
- All equations and environments (`algorithm`, `algorithmic`, `table*`, `figure`) verified.
- Tectonic compilation runs with 0 errors.
**Correction Made:** Source files cleaned of all literal markdown artifacts; algorithm environment properly loaded via `algorithm.sty` and `algorithmic.sty`.  
**Validation:** Automated regex search confirmed 0 instances of `**` or unescaped markdown.  
**Status:** VERIFIED

---

## Issue FC-09: Bibliography entries and citation status

**Source Location:** `paper/references.bib`  
**Original Statement:** Citations for DREIS-PINN, R-PINN, and related methods.  
**Primary Evidence Inspected:**
- `references.bib` inspected: `yu2024dreis` accurately described as an unpublished preprint submitted to Elsevier ("Preprint submitted to Elsevier (unpublished); Under review; source manuscript latest-rp-2.pdf").
- All 18 cited references in `main.tex` and additional references in `supplementary_material.tex` have verified author, title, and journal/proceedings data.
- 0 undefined citations (`[?]`) during compilation.
**Correction Made:** Verified citation transparency and accuracy.  
**Validation:** BibTeX / tectonic compilation produces 0 unresolved citation warnings.  
**Status:** VERIFIED

## Issue FC-10: 8-Page IEEE TNNLS manuscript optimization and evidence figure integration

**Source Location:** `paper/main.tex`, `paper/supplementary_material.tex`  
**Original Status:** `main.pdf` compiled to 9 pages with references overflowing to page 9; figure suite incomplete; long algorithmic pseudocode occupying main paper body.  
**Primary Evidence Inspected:**
- IEEE TNNLS regular paper guidelines establish standard page budget targets ($\le 8$ pages for initial submission without excess page fees).
- High-resolution evidence figures in `report_build/fig/` (`grids.png`, `errors.png`, `forest.png`, `splitshapes.png`) inspected and verified.
- Textual redundancy across sections (abstract, introduction, related work, complexity derivations, conclusions) identified.
- Detailed 12-component asymptotic complexity table already fully documented in Supplementary Table S3.
- Master algorithmic loop already fully specified in Supplementary Algorithm S1.

**Correction Made:**
- Streamlined Section I-C contributions and Section II related work to eliminate redundant prose.
- Condensed Theorem 1 proof and Section III-C measure-consistency discussion while preserving complete mathematical derivations in Section S1.
- Moved full Algorithm 1 to Supplementary Material as Algorithm S1 (Master DG-DREIS Training and Collocation Sampling Loop).
- Integrated 5 high-impact, evidence-backed figures into `main.tex`:
  1. **Figure 1** (`loop.png`): Complete algorithmic framework and pipeline diagram.
  2. **Figure 2** (`grids.png`): Dynamic grid adaptation snapshots across benchmark PDEs.
  3. **Figure 3** (`area.png`): Measure-consistency schematic (4 cells, $25\%$ vs. $57.1\%$ naive amplification).
  4. **Figure 4** (`gridsens.png`): Quantitative grid sensitivity on Burgers' equation across 10 paired seeds.
  5. **Figure 5** (`ablation.png`): Component ablation error bars with 95% confidence intervals.
- Relocated direction-adaptive splitting visual panel (`direction.png`) to `supplementary_material.tex` as Figure S1 alongside Table S8.
- Condensed Section VI Table IV to a 4-row key complexity table, with full 12-component breakdown referenced to Supplementary Table S3.
- Compacted Section VII limitations and Section VIII conclusions.
- Balanced references [1]–[16] across both columns on Page 8.

**Validation:**
- `tectonic paper/main.tex` compiles with exit code 0 to **strictly 8 pages** (`len(reader.pages) == 8`).
- `tectonic paper/supplementary_material.tex` compiles with exit code 0 to **7 pages**.
- 0 broken references (`??` or `[?]`), 0 markdown formatting artifacts.  
**Status:** CORRECTED, REVALIDATED, & VERIFIED

---

## Final Audit Summary
- **Total Issues Audited:** 10 (FC-01 through FC-10)
- **Corrected & Revalidated:** 5 (FC-01, FC-02, FC-03, FC-05, FC-10)
- **Verified from Primary Evidence:** 5 (FC-04, FC-06, FC-07, FC-08, FC-09)
- **Unverified Claims Remaining:** 0 (all historical claims reconciled or properly qualified with documented empirical boundaries)
- **Blocking Defects:** 0
- **Final Verdict:** **Ready for final human review**
