# Reply to the review of 6 December

Thank you for the review. Below we answer the two open comments and the formatting issue. For both new experiments,
the rules and predictions were committed and pushed to our repository before any run (commit e4b91bc, 6 Dec, 12:23 IST).
Every run started after that commit.

The updated paper is attached. New runs: 61, so 928 runs in total.

---

## 1. "Only five seeds for many experiments; pre-registration and threshold failures raise concerns."

**Seeds.** Our weakest headline result rested on five seeds: the rescue on the sharper Burgers shock, 1.87× (4/5, CI
1.03–3.38). We repeated it on 10 fresh seeds (2015–2024) that no earlier run had used. The rule and predictions were
committed before the run. The verdicts use the fresh seeds only.

| Rule (fresh seeds, fixed before the run) | Fresh 10 seeds | All 15 seeds | Verdict |
|---|---|---|---|
| The grid matters (paper grid vs. fixed 6×6) | 1.86× (9/10), CI 1.52–2.26 | 1.83× (13/15) | holds |
| Rescue (ours from 6×6 vs. fixed 6×6), primary | 1.18× (8/10), CI 0.80–1.75 | 1.37× (12/15), CI 1.01–1.87 | holds |
| Ours matches the paper grid | 0.64× (1/10) | 0.75× (3/15) | **not met** |

The rescue passed its rule, but it shrank from 1.87× to 1.18×, and its interval now includes 1. We had predicted the
interval would exclude 1, so that prediction was wrong. On two of the ten seeds our method was worse than the fixed
coarse grid (2.7× and 1.7×). It also no longer matches the hand-tuned grid on this problem.

The paper now reports this as it is:
- Table `tab:coarse` gives the 15-seed values.
- The abstract says the hand-tuned grid is matched on Burgers and Schrödinger only.
- Section VI-C calls the rescue on the sharper shock partial and unstable across seeds, and the Limitations say the same.

This is exactly the risk you pointed out. A five-seed estimate with a wide interval overstated the effect, and fresh
seeds corrected it.

The main results already rest on more than five seeds:
- Burgers rescue: 15 seeds (15/15).
- Schrödinger rescue: 10 seeds (10/10).
- Direction-adaptive gain: 15 seeds (15/15).
- Sharper-shock rescue: now 15 seeds.

The paper says which secondary results still rest on five seeds.

**Pre-registration.** For every experiment, including the two new ones, the rules and predictions were committed to
version control before the run. The timestamped commit history shows each rule was fixed before its results existed. It
is not a public registry, and the paper now says so explicitly. We can share the repository so the commit dates can be
checked.

**Thresholds.** The thresholds (> 1.10 with ≥ 4/5 wins) now serve only to label results; the evidence is the effect
size. The paper gives every ratio with its 95% CI and seed count. Narrow misses stay misses. We never move a threshold
after seeing a result, and every wrong prediction is reported. The "Decision rules" paragraph now says this explicitly.
It also gives the two cases where five-seed effects shrank on fresh seeds: 1.19× → 0.99, and 1.87× → 1.18×.

## 2. "All benchmarks are 1-D; higher-dimensional scalability is untested."

We added a test in two space dimensions plus time, (x, y, t).

**What we built.** The grid now works in any number of dimensions. Cells can be split two ways:
- as an octree, which halves every axis and gives 2^d children (8 in 3-D);
- direction-adaptively, which halves only the axes along which the residual varies.

In 2-D the new code reproduces the original quadtree exactly, and this is covered by automated tests (147 in total).

**Design, fixed before the run.** A pilot run on seed 1999 had to pick a problem where resolution matters: a fine
12³ grid must beat a coarse 3³ grid by at least 1.3×. The three candidates were:
- 2-D Burgers with an exact sharp front, R = 400;
- the same with R = 1000;
- a heat equation with a peak moving on a circle.

On the selected problem we compared five methods on seeds 2000–2004:
- uniform sampling;
- fixed DREIS on the 12³ grid;
- fixed DREIS on the 3³ grid;
- our method from 3³ with octree splits;
- our method from 3³ with direction-adaptive splits.

**Result.**
- **No candidate passed the pilot.** The fine-to-coarse ratios were 0.98–1.00. On Burgers every sampler, uniform
  included, reaches an error of about 5×10⁻⁴, so there was nothing to rescue. We had predicted the Burgers front would
  be grid-sensitive, and that was wrong. As the rule fixed before the run required, the comparison on R = 1000 became a no-harm
  check.
- **No harm against the coarse grid.** Octree 0.97×, direction-adaptive 0.99×.
- **Within our margin of the fine 12³ grid.** Octree 0.95× and direction-adaptive 0.97×; the margin is 1/1.10 ≈ 0.91.
  The octree is lower on every seed, about 5% worse, and we report this.
- **Fewer cells.** Direction-adaptive splits end with 53% of the octree's cells (639 vs. 1,207).
- **No extra cost.** A run of our method takes no longer than fixed DREIS (14.3–15.2 vs. 15.1 min on a T4).

**Cost in higher dimensions.** We also measured refinement cost without training, by refining a sharp front in
d = 2, 3, 4:
- When the front lines up with an axis, direction-adaptive splits need 22%, 3.4% and 0.5% of the octree's cells.
- When the front is oblique, the two rules need the same number of cells.
- Our neighbour computation grows with the square of the cell count: 0.1 s at 600 cells in 3-D, but 16–25 s at
  8,000 cells in 4-D.

**What we claim.** The method runs in (x, y, t), does no harm and adds no cost. Whether it rescues a coarse grid in
higher dimensions remains untested, because none of the 3-D problems we tried was grid-sensitive. The paper says this
in the new "Three dimensions" paragraph (Section VI-C) and in the Limitations (Section VII), and lists it as future work.

## 3. Reference columns on the last page

Fixed. The two reference columns on the last page are now balanced.

---

**Paper changes.**
- Abstract.
- Decision rules.
- Table `tab:coarse`: sharper shock on 15 seeds. The KdV row is updated to 5 seeds.
- Fig. `fig:rescue` regenerated. The sharper shock now falls below the fitted line (1.37 vs. 1.74 predicted).
- New "Three dimensions" paragraph (Section VI-C).
- Limitations and Conclusion.
- The inverse-problem figure was removed to keep 8 pages. Its numbers remain in the text.
