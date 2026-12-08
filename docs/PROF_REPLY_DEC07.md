# Reply to the review of 7 December

Thank you for the review. Below we answer its three points in order. The updated paper (still 8 pages) and a new
supplement with the full rule ledger are attached. New runs: 77, so 1,005 runs in total.

Both new experiments (notebooks 28 and 29) were registered publicly before any run: the rules and predictions are on
Zenodo, DOI 10.5281/zenodo.24948177 (published 7 Dec, 18:36 UTC). OSF project creation was not accessible to us, so we
used Zenodo. All earlier experiments were committed to our git repository before they ran. The paper states that this is a
private, timestamped history and not a public registry.

---

## 1. Statistics: seeds, labels, effect sizes

**Seeds.** Notebook 29 brought the three abstract claims that rested on five seeds up to 10–15 seeds. The verdicts use
the new seeds only.

| Claim (rule fixed before the run) | New seeds | Pooled | Verdict |
|---|---|---|---|
| Without area weighting, ours is worse than the full method | 2.77× (10/10), CI 2.30–3.35 | 2.54× (15/15), CI 2.19–2.95 | holds |
| ... and worse than no refinement at all | 1.64× (10/10), CI 1.41–1.90 | 1.56× (15/15), CI 1.39–1.76 | holds |
| Schrödinger: ours from 6×5 matches the tuned grid | 1.18× (4/5), CI 0.87–1.61 | 1.10× (7/10), CI 0.96–1.26 | holds (wide CI) |
| Random starting grid: ours more accurate than DREIS | 1.16× (5/5), CI 1.10–1.23 | 1.17× (10/10), CI 1.14–1.19 | holds |
| Not worse on any of the 8 starting grids (margin 10%) | — | lowest 0.94 (4/10), CI 0.86–1.03 | holds |

Every headline in the abstract now rests on 10 or 15 seeds:
- Burgers rescue: 15 seeds.
- Schrödinger rescue: 10 seeds.
- Sharper shock: 10 fresh seeds.
- Starting grids: 10 seeds.
- Direction-adaptive gain: 15 seeds.

Three things went against us or changed the wording:
- **"Never worse on any grid" was false over ten seeds.** On the tuned 25×25 grid ours is 0.94 (4/10). The paper now
  says "never more than 10% worse".
- **Grid sensitivity.** We predicted ours would again not be less grid-sensitive. On the new seeds alone it was
  (1.21 ≥ 1.15), but over ten seeds it is not (1.09). The paper says "not clearly less sensitive".
- **Schrödinger (post hoc).** On the new seeds, the coarse grid hardly hurts fixed DREIS on Schrödinger: 1.07× over ten
  seeds, CI 0.93–1.23. Our rescue (1.17×) is therefore larger than the loss it was meant to recover. The paper reports
  this, and the rescue fit in the figure changes slightly (slope 0.94 → 0.92, r 0.95 → 0.93).

**Labels.** Every result now carries one of three labels:
- **Confirmatory:** the rule was fixed before the run and tested only on seeds never used for that comparison.
- **Exploratory:** the rule was fixed before the run, but it was the first test of the idea, or it pooled seeds already
  seen.
- **Post hoc:** no rule existed before the data.

By this strict definition most of the study is exploratory. Of 145 rules run, 13 were confirmatory and 9 held. The
four that failed are listed in the paper and the supplement, and include a narrow miss (1.045 against 1.05), which
stays a miss. The Burgers 15-seed headline is itself exploratory: its first five seeds set the rule, and the later
fresh blocks were not named in advance. The supplement says so.

**Effect sizes.** Each result is now given as an effect with its 95% CI and wins. "Better" (> 1.10 with 8/10 wins)
only labels it. A new supplement lists all 145 rules, each with:
- its effect and CI;
- its bar;
- the verdict the notebook printed;
- its label.

It also lists the 12 post hoc analyses quoted in the paper. The table is generated from the raw runs, and the script
checks every ratio against the printed reports.

**Registration.** As above: notebooks 28 and 29 are publicly registered on Zenodo. For the earlier experiments the paper
says plainly that "pre-registration" means rules committed to git before running, not a public registry.

## 2. The dimensionality gap

**A higher-dimensional problem where the grid limits accuracy.** We followed your procedure: first show that coarse and
fine fixed grids differ clearly, then test the rescue. The registered pilot (notebook 28, seeds 1998–1999) tried three
Burgers shocks that form inside the (x, y, t) domain:
- one along an axis;
- one oblique;
- one oblique and sharper.

A problem passed if a fixed 16³ grid beat a 4³ grid by at least 1.3× on both seeds.

| Problem | Seed 1998 | Seed 1999 | Geometric mean |
|---|---|---|---|
| Shock along x | 1.12 | 1.39 | 1.25 |
| Oblique shock | 1.01 | 0.80 | 0.90 |
| Oblique, sharper | 1.29 | 1.19 | 1.24 |

None passed, so, as registered, the rescue tests were not run. Together with notebook 27, six 3-D candidates have now been
tried, and in none did a fine grid beat a 4× coarser one by more than 1.25×. We did not loosen the threshold after
seeing these values. **The 3-D rescue therefore remains untested**, and the abstract, limitations and conclusion say so.

**Faster neighbour search.** The O(L²) adjacency build is replaced by a sort-based face lookup. It gives output identical
to the old version, and this is tested.

| Cells | Fast lookup | All-pairs |
|---|---|---|
| 10,480 in 3-D | 0.06 s | 16 s |
| 7,500 in 4-D | 0.07 s | 13 s |
| 52,786 in 4-D | 0.67 s | out of memory |

**Pool size and points per cell.**
- **Pool size.** The supplement gives the pool needed to keep 64 points in each smallest cell after two levels from 6^d:
  37k points for d = 2, 0.9M for d = 3 and 21M for d = 4. Beyond three dimensions, points must be drawn per cell
  instead.
- **Points per cell.** Measured values were about 57 in the 2-D runs, about 19 in notebook 27 (minimum 8, the split
  floor) and 256 in notebook 28.
- **Octree vs direction-adaptive splits.** With octree splits, a cell has 2^d children. Direction-adaptive splits avoid
  this only for axis-aligned features: 22%, 3.4% and 0.5% of the octree's cells for d = 2, 3, 4, and no saving if the
  feature is oblique.

## 3. Tone of the abstract and conclusion

- The abstract states that all rescues are on 2-D (x, t) problems. It also says that two pre-specified searches found
  no 3-D problem where a coarse grid clearly limits accuracy.
- The sharper-shock result is given with its interval (1.18×, CI 0.80–1.75). The abstract also says that the method is
  not less sensitive to the grid and does not beat a tuned grid.
- The conclusion now says:
  - the rescue is full on Burgers, larger than the loss on Schrödinger, and partial on the sharper shock;
  - the error still depends on the starting grid;
  - the method is neutral where the grid does not limit accuracy;
  - most results are exploratory;
  - the 3-D rescue is untested.
- Failed rules and post hoc analyses are no longer in the background:
  - each post hoc number in the paper is labelled as such;
  - the failed rules are named where their results appear;
  - the supplement lists every rule and every post hoc analysis.
