# Similarity Report (Turnitin-style)

| Field | Value |
|---|---|
| **Document** | `DG-DREIS_FirstDraft.pdf` |
| **Title** | DG-DREIS: Measure-Consistent Dynamic Grids for Regional Importance Sampling in Physics-Informed Neural Networks |
| **Authors** | Abhinav Joshi, Sunil Jaat, Kavya Bhatiya, Ojas Srivastava, Tanmoy Hazra, Anupam Shukla |
| **Word count** | 6,799 (≈8 pages of extracted text) |
| **Analysis date** | 10 Nov 2026 |
| **Analyst** | Local web + n-gram audit (**not** official Turnitin) |

---

## Overall Similarity Index

| Mode | Estimated similarity | Interpretation |
|---|---:|---|
| **A. Exclude bibliography + small matches (<8 words)** | **~3–6%** | Typical “clean” academic paper |
| **B. Exclude bibliography only** | **~5–9%** | Includes cited paraphrases / field boilerplate |
| **C. Include bibliography** | **~18–22%** | Inflated by reference titles/venues (expected) |

### Verdict

**Low external similarity. No evidence of unattributed verbatim plagiarism in novel Method / Results / Discussion content.**

Closest meaningful external source is the **cited** baseline paper DREIS-PINN [6] (Yu et al., SSRN), appearing as **paraphrase + formulas in Background**, not as copied prose. Unique DG-DREIS claims and phrasing were **not found** on the open web.

> **Important caveat:** This is a Turnitin-*style* audit. It does **not** search Turnitin’s private student-paper repository, nor every paywalled PDF full text. Official Turnitin can still differ by a few points.

---

## Similarity by repository (Turnitin layout)

| Repository | Est. share of document | Notes |
|---|---:|---|
| **Internet** | **~1–3%** | No hits for distinctive DG-DREIS phrases; common PINN vocabulary only |
| **Publications** | **~3–6%** (body) / **~14%** if refs counted | Cited related-work paraphrases + reference list |
| **Student papers** | **Not checked** | No access to Turnitin/iThenticate student DB |
| **Submitted works (self)** | **~71% vs `paper_final/DG-DREIS_paper.pdf`** | Same-paper lineage — **exclude as self-match** |

---

## Match overview (sources)

| # | Source | Overlap type | Est. % of doc | Citation status | Risk |
|---|---|---|---:|---|---|
| 1 | Yu et al., **DREIS-PINN** (SSRN 7014098) [6] | Paraphrase of method idea + shared notation in §III | ~1–2% | Properly cited | Low (expected) |
| 2 | Standard PINN / sampling literature (Raissi [1], Wu/RAD [3], RAR [2], R3 [4], Nabian [12], DMIS [8], Trynda h-adaptive [16], …) | Short cited summaries in §I–II | ~2–4% | Properly cited | Low |
| 3 | Reference list bibliographic strings | Exact title/venue matches | ~14% | N/A | None if bibliography excluded |
| 4 | Local `paper_final/DG-DREIS_paper.pdf` | Near-duplicate draft | ~71% of 8-grams | Self | Exclude |
| 5 | Local notes (`final_solution_work.md`, methodology docx, …) | Negligible (<1% 8-gram coverage) | <1% | Self / notes | None |

---

## Phrase / passage audit

### A. Distinctive original phrases — **no web matches**

Exact / near-exact searches returned **no** relevant indexed copies:

- “contact-weighted adjacency on a non-conforming quadtree”
- “with one probability unit per region, every split multiplies the sampling mass”
- “DG-DREIS started from a 4× coarser grid reduces the error of fixed DREIS”
- “Removing area weighting makes the method worse than no refinement”
- Title string “DG-DREIS: Measure-Consistent Dynamic Grids…”

**Implication:** Abstract, Method, Results, and Discussion read as original to this manuscript (or not yet indexed publicly).

### B. Expected / properly attributed similarity

| Location | Text character | Assessment |
|---|---|---|
| §I Intro | PINN definition; residual at collocation points; Burgers shock motivation | Field-standard; cited [1]–[5] |
| §I–III | Description of DREIS (fixed grid, energy, probes, neighbour propagation, tempered weights) | **Must** resemble [6]; cited; not verbatim from SSRN abstract (≈5% of DREIS abstract words share 5-grams with this draft) |
| §II Related Work | One-line summaries of RAR / RAD / R3 / DMIS / h-adaptive / VEGAS / Foam / MISER | Cited paraphrases; longest common ≥6-word runs vs sample open full texts of R3 / DMIS / Trynda were **not** found in Related Work |
| §III Background | Equations (1)–(4) restating DREIS | Formula reuse with attribution — normal for “background” sections |
| References | Full titles of [1]–[31] | Exact matches by design |

### C. Self-similarity (exclude from originality score)

| Local file | 8-gram coverage of FirstDraft body |
|---|---:|
| `paper_final/DG-DREIS_paper.pdf` | **70.9%** |
| `final_solution_work.md` | 0.7% |
| Other local docs / reports | ≤0.3% |

Treat the final manuscript as a **revision of the same work**, not plagiarism.

---

## Section-level risk map

| Section | Words | External risk | Comment |
|---|---:|---|---|
| Abstract | 327 | Very low | Novel claims; no web copy |
| I Introduction | 433 | Low | Boilerplate + cited DREIS setup |
| II Related Work | 475 | Low–moderate* | Highest *legitimate* citation density |
| III Background: DREIS | 148 | Low–moderate* | Restates [6] with citation |
| IV Method: DG-DREIS | 1,252 | **Very low** | Core originality; unique phrases unmatched |
| V Experimental Protocol | 498 | Very low | Protocol wording original |
| VI Results | 1,931 | Very low | Numbers/claims specific to this study |
| VII Discussion | 637 | Very low | Original analysis of limitations |
| VIII Conclusion | 140 | Very low | Original |
| References | 958 | High if included | Exclude in Turnitin settings |

\*“Moderate” here means *expected similarity under citation*, not plagiarism.

---

## What Turnitin would typically flag (and how to treat it)

1. **Reference titles** → Exclude bibliography.
2. **Short method names / equation fragments** (“importance sampling”, “collocation points”, “physics-informed neural networks”) → Exclude matches below 8–10 words.
3. **DREIS background formulas** → Keep citation [6] visible; optional: add a short “we follow the notation of [6]” sentence if a reviewer is pedantic.
4. **Self-match to another upload of this paper** → Exclude prior submissions / ask instructor to exclude.

**Recommended Turnitin filter settings for a fair score**

- Exclude bibliography: **ON**
- Exclude quotes: **ON**
- Exclude matches < **8 words**: **ON**
- Exclude self / previous drafts if re-uploaded: **ON**

Under those filters, expect roughly **single-digit** similarity for this draft.

---

## Integrity findings (checklist)

| Check | Result |
|---|---|
| Verbatim copy of another paper’s abstract/intro | **Not found** |
| Uncited close paraphrase of DREIS abstract | **Not found** (paraphrase present; **[6] cited**) |
| Method text duplicated online | **Not found** |
| Results text duplicated online | **Not found** |
| Heavy overlap with own prior local draft | **Yes** (`paper_final`) — normal |
| Fabricated references (spot-check) | Key refs resolve (Raissi, R3, DREIS SSRN, Trynda JoCS, DMIS, …) |

---

## Bottom line

**Similarity Index (recommended reporting number): ~4%**  
*(exclude bibliography + small matches; exclude self-duplicates)*

**Originality assessment:** Pass / low risk for plagiarism concerns. Remaining similarity is attributable to (1) cited restatement of DREIS, (2) standard PINN related-work phrasing, and (3) the reference list if not excluded.

---

## Methodology (transparency)

1. Extracted full text with `pdftotext`.
2. Searched distinctive ≥10-word phrases on the open web.
3. Compared against DREIS-PINN SSRN abstract and open full texts of related PINN sampling papers.
4. Computed local 5/8/12-gram overlap vs other files in this project.
5. Scored sections and applied Turnitin-like exclusion rules.

**Not equivalent to:** Turnitin/iThenticate commercial database coverage, AI-writing detectors, or image/table plagiarism checks.
