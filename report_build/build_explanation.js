// Builds explaination_full.docx: every concept of the project explained in simple terms.
// Figures: report_build/fig_concepts/*.png (concept_figs.py) and report_build/fig/*.png (figs.py).
const fs = require('fs');
const path = require('path');
const { Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, ShadingType, AlignmentType,
  HeadingLevel, LevelFormat, BorderStyle, Footer, Header, PageNumber } = require('docx');

const HERE = __dirname;
const CW = 9026, FONT = 'Arial';
const C = { accent: '1F4E79', blue: 'E8F1FA', warn: 'FFF4E0', good: 'E6F4EA', head: 'D9E6F2' };

function runs(text, base = {}) {          // **bold** and `code`
  const out = []; const re = /(\*\*[^*]+\*\*|`[^`]+`)/g; let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    out.push(t.startsWith('**') ? new TextRun({ text: t.slice(2, -2), bold: true, ...base })
      : new TextRun({ text: t.slice(1, -1), font: 'Courier New', size: 18, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}
const body = [];
let numCount = 0; const numRefs = [];
const H1 = (t, br = true) => body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: br, children: [new TextRun(t)] }));
const H2 = t => body.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] }));
const H3 = t => body.push(new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] }));
const P = t => body.push(new Paragraph({ spacing: { after: 120 }, children: runs(t) }));
const B = (items, ref = 'bul') => items.forEach(t => body.push(new Paragraph({ numbering: { reference: ref, level: 0 }, spacing: { after: 60 }, children: runs(t) })));
const N = items => { const ref = 'num' + (numCount++); numRefs.push(ref); B(items, ref); };
function box(text, fill, label) {
  body.push(new Paragraph({
    shading: { type: ShadingType.CLEAR, fill, color: 'auto' }, border: { left: { style: BorderStyle.SINGLE, size: 18, color: C.accent, space: 6 } },
    spacing: { before: 80, after: 160 }, indent: { left: 120, right: 120 },
    children: [...(label ? [new TextRun({ text: label + '  ', bold: true, color: C.accent })] : []), ...runs(text)]
  }));
}
const IDEA = t => box(t, C.blue, 'In one sentence:');
const EX = t => box(t, C.warn, 'Example.');
const WHY = t => box(t, C.good, 'Why it matters.');
function FIG(dir, file, w, cap) {
  const buf = fs.readFileSync(path.join(HERE, dir, file));
  const W = buf.readUInt32BE(16), Hh = buf.readUInt32BE(20);
  body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120 }, keepNext: true,
    children: [new ImageRun({ type: 'png', data: buf, transformation: { width: w, height: Math.round(w * Hh / W) } })] }));
  body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [new TextRun({ text: cap, italics: true, size: 17, color: '444444' })] }));
}
const CF = (f, w, cap) => FIG('fig_concepts', f, w, cap);
const RF = (f, w, cap) => FIG('fig', f, w, cap);
function TBL(headers, rows, fr, opts = {}) {
  const tot = fr.reduce((a, b) => a + b, 0); const widths = fr.map(f => Math.floor(CW * f / tot)); widths[widths.length - 1] += CW - widths.reduce((a, b) => a + b, 0);
  const bd = { style: BorderStyle.SINGLE, size: 4, color: 'A6A6A6' }; const borders = { top: bd, bottom: bd, left: bd, right: bd };
  const cell = (t, i, hdr) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, borders, margins: { top: 50, bottom: 50, left: 80, right: 80 },
    shading: hdr ? { type: ShadingType.CLEAR, fill: C.head, color: 'auto' } : undefined,
    children: [new Paragraph({ children: runs(String(t), { size: opts.size || 17, bold: hdr ? true : undefined }) })]
  });
  body.push(new Table({ width: { size: CW, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, i, true)) }),
      ...rows.map(r => new TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, i, false)) }))] }));
  body.push(new Paragraph({ spacing: { after: 100 }, children: [] }));
}

// ================================================================ TITLE
body.push(new Paragraph({ spacing: { before: 1800, after: 200 }, alignment: AlignmentType.CENTER, children: [new TextRun({ text: 'DREIS-PINN and Dynamic Grids', bold: true, size: 52, color: C.accent })] }));
body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [new TextRun({ text: 'Every Concept Explained in Simple Terms', bold: true, size: 30 })] }));
body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 600 }, children: [new TextRun({ text: 'A companion to the project report: what each idea means, why it is there, and what we found', size: 21, color: '444444' })] }));
TBL(['Part', 'What it explains'], [
  ['1. The problem', 'PDEs, physics-informed neural networks (PINNs), training points, and why their placement matters'],
  ['2. DREIS (the paper)', 'importance sampling, cells, energy, probing, smoothing, spreading to neighbours, sampling weights'],
  ['3. Our extension (DG-DREIS)', 'coarse and fine grids, splitting, area weighting, contact weights, merging, split shapes, direction-adaptive splitting'],
  ['4. How we test fairly', 'error measures, seeds, paired comparisons, pre-registration, ablation, hyperparameter sources, reproducibility, the benchmark PDEs, experiment names, the Kaggle workflow, the sensitivity sweep'],
  ['5. What we found', 'coarse-start rescue, grid sensitivity, direction-adaptive splitting, merging, inverse problems and L-BFGS'],
  ['6. Glossary', 'every term in one or two lines']], [1.2, 3]);
P('**How to read this document.** Each concept has the same structure: a one-sentence idea (blue box), a plain explanation, often a picture, an example (orange box) and why it matters for our project (green box). Numbers come from our 570 runs in `results/v2_all` (all on Tesla T4 GPUs). The project report (`DREIS_Project_Report.docx`) has the full details and every table.');

// ================================================================ PART 1
H1('Part 1. The Problem We Are Solving');
H2('1.1 What a PDE is');
IDEA('A partial differential equation (PDE) is a rule that says how a quantity changes in space and in time.');
P('Think of the speed of a fluid along a thin pipe. We write it as **u(x, t)**: the speed at position **x** and time **t**. A PDE ties together how fast u changes in time, how it changes from place to place, and how it bends. Given a starting state (the **initial condition**, at t = 0) and what happens at the ends of the domain (the **boundary conditions**), the PDE fixes the whole solution.');
EX('Our main test problem is the **Burgers equation**: u_t + u·u_x = ν·u_xx, with x from −1 to 1, t from 0 to 1, and a small viscosity ν = 0.01/π. It starts as a smooth wave, −sin(πx), and within a short time the fast part catches up with the slow part and forms a **shock** at x = 0: u jumps from about +1 to −1 over a very thin layer. The shock then stays at x = 0 for the rest of the time.');
CF('problem.png', 600, 'Left: the Burgers solution (red = positive, blue = negative); the shock is the thin vertical line at x = 0. Middle and right: where 1,500 training points go with uniform sampling and with DREIS (a real final DREIS distribution from our runs).');
WHY('Almost all of the difficulty is in a tiny part of the domain (the shock). Any method that spends its effort evenly wastes most of it.');

H2('1.2 What a physics-informed neural network (PINN) is');
IDEA('A PINN is a neural network that learns u(x, t) by being punished whenever it breaks the PDE, the initial condition or the boundary conditions.');
P('The network takes (x, t) as input and outputs a guess for u. Ours has 4 layers of 128 neurons with tanh activations. Because the network is a formula, we can differentiate it exactly (automatic differentiation) and plug the guess into the PDE.');
B(['**Residual:** what is left over when the guess is put into the PDE. For Burgers it is u_t + u·u_x − ν·u_xx. If the guess were perfect, the residual would be zero everywhere.',
  '**Loss:** the average squared residual over a batch of points, plus the squared errors at the initial time and at the boundaries. Training makes the loss small.',
  '**Training:** the **Adam** optimiser changes the network weights a little at each step to reduce the loss. We use a learning rate of 0.001 that shrinks smoothly to 1% of that by the end (exponential decay). Burgers trains for 40,000 steps, KdV for 100,000 and the others for 60,000.']);
WHY('No solution data is needed: the PDE itself is the teacher. But the PDE can only be checked at the points we choose, which leads to the next concept.');

H2('1.3 Training points (collocation points)');
IDEA('At each training step the PDE is checked at a batch of points; which points we pick is the whole subject of this project.');
P('We create a fixed **pool** of 131,072 random candidate points in the (x, t) domain once at the start. At every training step a **batch** of 2,048 of them is chosen to compute the residual loss (plus 512 initial-condition and 512 boundary points). The pool size follows a rule: it must be large enough that even the smallest cells of our finest grid still contain enough candidates (at least 8 per new cell).');
B(['**Uniform sampling:** every pool point is equally likely. Simple and fair, but most points land where the solution is smooth and already easy.',
  '**Adaptive sampling:** choose more points where the network is currently wrong. DREIS (Part 2) is one such method, and our work extends it.']);
WHY('On Burgers, DREIS is about **3.1× more accurate than uniform sampling** (5/5 seeds) with the same number of points, only by choosing them better.');

// ================================================================ PART 2
H1('Part 2. DREIS: the Paper\'s Method');
P('DREIS stands for **Dynamic Regional Energy-based Importance Sampling** (Yu et al.). It divides the domain into a grid of rectangular cells, keeps a running difficulty score for each cell, and samples more training points from difficult cells. The sections below explain each piece.');
CF('loop.png', 620, 'One DREIS step (top row). Our extension adds the green grid event every 500 steps.');

H2('2.1 Importance sampling and weights');
IDEA('Importance sampling means drawing more points where they matter, then giving each point a weight so that the average is still fair.');
P('If we take 10× more points from the shock region, the loss would count the shock 10× too much and the rest of the domain too little. To correct this, each point gets a **weight** proportional to 1 / (its probability of being chosen): points from over-sampled cells count less, points from rarely sampled cells count more. With full weights, the weighted loss is on average the same as the uniform loss, but it is estimated more precisely where the errors are.');
B(['**τ (tau), tempering:** how strongly the weights correct. τ = 1 is full correction, τ = 0 no correction. It rises from 0 to 1 over the first 5,000 steps (warm-up), then stays at 1. We chose τ = 1 by tuning (section 4.4).',
  '**α (alpha), sharpness:** probability ∝ energy^α. Larger α concentrates the points more. We use α = 1 (tuned).']);
EX('A cell holding 1% of the domain but 10% of the sampling probability gets weight 0.1 for each of its points; a cell with 1% of the domain and 0.5% probability gets weight 2.');

H2('2.2 Cells (regions) and neighbours');
IDEA('The domain is cut into a fixed grid of rectangles, and DREIS keeps one number (the energy) and one probability per rectangle.');
P('The paper gives a grid size for each PDE, for example 25×25 = 625 cells for Burgers and 36×30 = 1,080 for KdV. Each cell has **neighbours**: either the 4 cells sharing an edge (**4-connectivity**) or also the 4 diagonal ones (**8-connectivity**), also set per PDE by the paper.');

H2('2.3 Energy: the difficulty score of a cell');
IDEA('A cell\'s energy is the average of log(1 + residual²) over the points checked in it: a high energy means the network is wrong there.');
P('The logarithm keeps a few huge residuals from dominating. For some PDEs the paper adds a **curvature** term (how sharply the solution bends, |u_xx|²), with weight **λc**; for Burgers λc = 0.');

H2('2.4 Probing: estimating energy cheaply');
IDEA('Instead of checking the error at all 131,072 pool points, DREIS checks it at 1,500 points spread over 200 cells, at every step.');
B(['**B_R = 200 cells** are chosen for probing at each refresh. Most are chosen by their current probability (hard cells get re-checked), but **ξ = 30%** of the choice is weighted toward plain area (**exploration**), so easy-looking cells are still checked now and then and cannot be forgotten.',
  '**B_P = 1,500 probe points** are divided among those cells, more in cells with higher probability and more candidate points.',
  '**K = 1**: the paper refreshes energies at every training step.']);
WHY('Probing costs about as much as one extra batch and gives a fresh, if noisy, picture of where the errors are.');

H2('2.5 Memory: smoothing over time');
IDEA('A cell\'s energy is a running average, so one noisy probe cannot swing the sampling.');
P('New estimate = 90% old value + 10% new measurement (**β_E = 0.9**). Cells that were not probed in this step move toward the average energy of their neighbours, so the picture stays smooth. The probabilities are smoothed the same way (**β_p = 0.9**).');

H2('2.6 Spreading to neighbours (propagation)');
IDEA('Part of each cell\'s probability is shared with its neighbours, so the area around a hard spot is also sampled.');
P('A fraction **γ** (gamma, set per PDE by the paper, 0.3 for Burgers) of the probability comes from a neighbourhood-smoothed version. A setting **κ** (kappa) controls how strongly hot and cool neighbours are weighted in that smoothing. We tested flipping its direction (favouring hotter neighbours instead): no effect.');
CF('propagation.png', 520, 'Left: on the paper\'s grid all neighbours are the same size and share equally. Right: on our refined grid a neighbour may be split into small cells; each gets a share proportional to the length of edge it shares (section 3.5).');

H2('2.7 From energy to probability, and sampling a batch');
IDEA('Probability ∝ energy^α, smoothed, spread to neighbours and mixed with a 5% uniform floor; then points are drawn cell by cell.');
P('In the paper every cell has the same base weight. On its fixed grid all cells have the same size, so this is the same as weighting by area. On a refined grid it is not, which is the problem our area weighting fixes (section 3.3).');
N(['Each cell gets a probability from its energy (2.3, 2.5), plus its neighbours\' share (2.6).',
  'A **5% uniform floor** (**η = 0.05**) is mixed in, so no cell ever gets zero probability.',
  'For each of the 2,048 batch points: pick a cell by its probability, then pick a random pool point inside it.',
  'Give the point its importance weight (2.1) and compute the weighted residual loss.']);
P('The full list of settings, with where each value comes from, is in Part 4.6.');

// ================================================================ PART 3
H1('Part 3. Our Extension: DG-DREIS (Dynamic Grid DREIS)');
P('DREIS uses one fixed grid chosen by hand for each PDE. Our idea: **let the grid adapt during training**, making cells smaller where the problem is hard and larger where it is easy. Getting this right needed several extra pieces, each explained below.');

H2('3.1 Coarse and fine grids');
IDEA('A coarse grid has few big cells; a fine grid has many small cells. The right size depends on the problem and is hard to guess.');
CF('grids.png', 600, 'The same Burgers domain with a coarse (6×6), the paper\'s (25×25) and a fine (50×50) grid.');
B(['**Too coarse:** a cell is much wider than the shock, so the sampler cannot put points on the shock without also wasting them on the smooth area around it. On Burgers a fixed 6×6 grid is **1.71× worse** than the paper\'s 25×25.',
  '**Too fine:** most cells sit in easy, smooth regions, and each gets only a few probe points, so its energy estimate is noisy. A fixed 100×100 grid was only mildly worse (0.89×) but needs 16× more cells.',
  '**The paper\'s grid** was tuned per PDE. A new problem has no tuned grid.']);
WHY('Our method should give good results from a poorly chosen grid, without hand-tuning. That is the robustness claim tested in Part 5.');

H2('3.2 Splitting: refining hard cells during training');
IDEA('Every 500 steps, cells that have stayed clearly harder than average are cut into smaller cells.');
P('This is called a **grid event**. The rules:');
B(['**Score S:** a cell\'s energy divided by the area-weighted average energy. S = 1 is an average cell; S = 3 is three times harder than average.',
  '**θ_split = 2:** a cell is "hot" when S is above 2.',
  '**Persistence, P_split = 2:** it must be hot at 2 grid events in a row, so one noisy reading does not trigger a split.',
  '**Warm-up, k_warm = 5,000 steps:** no grid events at the start, while the network\'s errors are still everywhere.',
  '**K_G = 500:** a grid event every 500 training steps.',
  '**Depth limit, D_max:** how many times a cell may be split (2 from the paper grid, 3 from the 4× coarser grid).',
  '**Cell cap, L_max:** the total number of cells may not exceed a limit (2.5× the starting cells by default; from the 6×6 start it was capped just below the paper grid\'s 625 cells, so ours never uses more cells than the paper).',
  '**At least 8 pool points per child (n_child):** a cell too small to hold candidates is not split.']);
P('Words used: the cells that currently exist are the **leaves**; a cell that was split is the **parent** of its **children** (siblings); **depth** counts how many splits led to a cell. Splitting every cell into 2×2 children builds a **quadtree**, the standard structure in adaptive meshes.');

H2('3.3 Area weighting (measure consistency): the essential correction');
IDEA('After a split, the children must share the parent\'s probability by area; the paper\'s formula instead gives every cell an equal share, which on a grid with many cells multiplies the split region\'s weight by about 4.');
CF('area.png', 600, 'Four equal cells; the top-left one is split. With the paper\'s "1 / number of cells" rule the split region jumps from 25% to 57% of all points. With area weighting it keeps its 25%, now spread over 4 smaller cells.');
P('The paper\'s formula was written for a fixed grid where all cells have the same size, so "each cell counts equally" and "each unit of area counts equally" are the same thing. On a refined grid they are not. Without the correction, every split quietly inflates the sampling of that region, and repeated splits compound it.');
EX('In our ablation (Part 4.5) the paper\'s literal formula on a dynamic grid (A_lit) was **0.47×**, i.e. more than twice as bad as our version and even worse than a fixed coarse grid: 92% of the points ended up on 24% of the domain, and the error away from the shock grew 2.5×.');
WHY('This is our main correctness contribution: a per-region sampler on a refined grid must be area-weighted. Adaptive Monte Carlo methods know this principle; we showed it is necessary inside DREIS and measured what happens without it.');

H2('3.4 How a parent\'s probability is passed to its children');
IDEA('Each child gets the parent\'s probability times its share of the parent\'s area (p/4 for four equal children).');
P('We also tried passing it by the share of pool points instead of area (A_cnt). With a large uniform pool these are almost the same, and indeed it made no difference.');

H2('3.5 Contact-weighted neighbours');
IDEA('On a refined grid a cell can border several smaller cells; each neighbour\'s share is weighted by the length of the edge it shares.');
P('On the paper\'s grid every neighbour shares a full edge, so equal shares are fine. After refinement a big cell may touch four small ones along one edge; without contact weights those four small cells would together get four shares instead of one. Contact weighting keeps the spreading (2.6) consistent. In the ablation, removing it made no measurable difference on Burgers, but it keeps the method correct by construction.');

H2('3.6 Merging: coarsening easy cells back');
IDEA('Merging undoes a split: if all children of one parent are easy for a while, they are joined back into the parent.');
CF('merge.png', 600, 'Left and middle: four easy siblings are merged into their parent, which gets their combined probability. Right: one child is still hard, so nothing happens.');
B(['**Merge rule:** every child below **0.5× average** difficulty (**θ_merge = 0.5**) for **3 grid events in a row** (**P_merge = 3**).',
  '**Why the gap between 2 (split) and 0.5 (merge):** a cell cannot flip between splitting and merging (hysteresis).',
  '**Only splits can be undone:** a plain fine grid has no parents. So for the fine-start test we began from the paper\'s 25×25 grid with every cell split once (**init_split = 1**, giving 50×50 cells); easy areas can merge back to 25×25, hard areas keep the fine cells or split further.']);
P('**What we found:** from a too-fine start, merging gave the same accuracy with **42% fewer cells on Burgers and 29% fewer on Schrödinger**. 83–96% of merges happen right after the warm-up: it is a one-time clean-up, because the hard region does not move. From a coarse start it never fires: the cells there were only split because they were hard, and their children stay hard. Combined with direction-adaptive splitting (3.8) it was 9.5% more accurate (5/5) with 10% fewer cells.');
WHY('Merging is a cell-saving tool, not an accuracy tool. It would matter more for problems where the hard region moves during training.');

H2('3.7 Split shapes: 2×2, x-only, t-only, 3×3');
IDEA('A cell can be cut in both directions (4 children), only across x (2 side-by-side children), only across t (2 stacked children), or into 3×3.');
CF('splits.png', 620, 'The split shapes tested. x is position (horizontal), t is time (vertical).');
B(['**x-only** gives finer resolution in space; **t-only** gives finer resolution in time; **2×2** gives both and is the standard quadtree.',
  '**Ablation on Burgers:** x-only matched 2×2 with **4.7× fewer cells** (76 vs 361); t-only was **0.65×** (it lost the whole benefit of refining); 3×3 gave no gain (0.99).']);
P('The Burgers shock is a vertical line in the (x, t) plane: the solution changes sharply across x but hardly along t. Narrow cells in x resolve it; cutting in t spends cells where nothing changes. So the **direction** of the cut matters, not the number of children.');

H2('3.8 Direction-adaptive splitting');
IDEA('Each hot cell looks at how its own errors vary along x and along t, and cuts in the direction (or directions) where they vary.');
CF('direction_rule.png', 600, 'Inside one hot cell the error is a bright vertical band. Averaged over 4 strips along x the values differ a lot; over 4 strips along t they are equal. The cell is cut along x only.');
N(['Between grid events, the probe scores (2.4) that fall inside each cell are collected in **4 strips along x** and **4 strips along t** (**dir_bins = 4**). This reuses the probe points, so it costs nothing extra.',
  'For each direction, measure how different the strip averages are (the variance between strips).',
  'Cut along every direction whose variation is at least **25%** of the stronger one (**dir_rho = 0.25**): one direction if one clearly dominates, both (2×2) if they are similar.',
  'With fewer than **64 probe points** in the cell (**dir_min**), there is not enough evidence: fall back to 2×2.',
  'Each direction has its own depth limit (D_max levels in x and D_max in t), so the smallest possible cell is the same as with 2×2. If only an already-finest direction is informative, the cell is not split.']);
RF('direction.png', 620, 'Real final grids on Burgers (seed 2000): quadtree 2×2 (357 cells) and direction-adaptive (211 cells), with the share of split directions chosen.');
P('**What happens in practice:** on Burgers the cells first split along x (70% of splits in the first 10,000 steps) until x reaches its finest level, then continue along t in those same shock cells. **Result:** at the same number of cells it is about **10% more accurate** on Burgers, on 15 of 15 seeds and confirmed on 5 fresh seeds; from the 6×6 start it needs about half the added cells. On Schrödinger it changes nothing (1.01), because its sharp peak is localised in both x and t.');

// ================================================================ PART 4
H1('Part 4. How We Test Fairly');
H2('4.1 Reference solution and error measures');
IDEA('We compare the network with a highly accurate reference solution on a fine grid of points and summarise the difference in one number.');
B(['**L2RE (relative L2 error):** the size of the whole error relative to the size of the solution. 0.01 means "1% wrong overall". This is our main measure.',
  '**MAE:** the average absolute error. **ME:** the largest error anywhere (usually at the shock).',
  '**Median of the last 20%:** the error jumps around a bit from one evaluation to the next, so we report the median of the evaluations in the last 20% of training (`l2re_med`) instead of the very last value. This was introduced after the first runs showed large end-of-training swings.']);
P('The references come from the standard data files (Burgers, KdV, Schrödinger, Allen–Cahn) or from our own accurate solvers for the two VCMS problems.');

H2('4.2 Seeds, paired comparisons, ratios and wins');
IDEA('Training is random; we repeat every comparison over several random seeds and compare methods seed by seed.');
P('A **seed** fixes all the randomness of a run: the pool, the network\'s starting weights, the batches and the probes. Changing the seed alone can change the final error by up to 2.8× on Burgers, so a single run proves nothing.');
B(['**Paired comparison:** methods A and B are run with the same seeds, so each seed gives one fair head-to-head.',
  '**Ratio:** error of B / error of A. Above 1 means A is better: 1.10 means A has 10% lower error.',
  '**Wins:** on how many seeds A beat B, written like (15/15).',
  '**Geometric mean:** the average of the ratios on a log scale, the fair way to average ratios (a 2× win and a 2× loss cancel).']);
CF('paired.png', 600, 'Direction-adaptive (D3) against the quadtree (E3) on Burgers: each line is one seed; all 15 improve. Geometric mean ratio 1.095.');

H2('4.3 Pre-registration and fresh seeds');
IDEA('Before each experiment we wrote down the pass/fail rules and our predictions, and we never changed them after seeing the results.');
P('Each notebook\'s report prints its rules and predictions with the date they were fixed. A typical rule: "ours beats the other method by more than 10% on at least 4 of 5 seeds". If a result misses by a hair, it is reported as a miss.');
EX('The grid-sensitivity rule S2 asked for ours to be within 10% of the best fixed grid; it came out at 0.905 against a bar of 0.909 and was recorded as failed. The direction-adaptive gain from the 6×6 start was 1.045 on fresh seeds against a bar of 1.05: also recorded as not confirmed.');
P('**Fresh seeds:** a promising result found on some seeds is re-tested on seeds never used for that method. This guards against luck: an earlier "1.19× better than the paper" on 5 seeds fell to 0.99 on 10 seeds, while the direction-adaptive gain held (1.098 on the fresh seeds).');
WHY('With many comparisons, some will look good by chance. Fixing the rules in advance and re-testing on fresh seeds makes the positive results believable.');

H2('4.4 Tuning without cheating');
IDEA('Settings we had to choose ourselves were tuned on a separate seed, using a criterion that never looks at the true solution.');
P('α and τ were chosen on seed 1999 (never used in the main comparisons) by the **validation residual**: the PDE residual on 4,096 fixed random points that are never used for training. A real user would not have the reference solution, so we did not use it for tuning either.');

H2('4.5 Ablation study');
IDEA('An ablation removes or changes one part of the method at a time to see which parts matter.');
P('Starting from our best configuration on Burgers (C3q, from the 6×6 grid), 15 variants each changed one thing, on 5 new seeds. Results relative to the full method:');
TBL(['Change', 'Ratio', 'Meaning'], [
  ['paper\'s literal formula instead of area weighting (A_lit)', '0.47', 'essential: without it the method fails'],
  ['split only along t (A_b2t)', '0.65', 'wrong direction loses the whole benefit'],
  ['split only along x (A_b2x)', '1.03', 'same accuracy with 4.7× fewer cells'],
  ['3×3 split (A_b9)', '0.99', 'no gain from more children'],
  ['less or later refinement (depth 2, θ 3, K_G 2000)', '0.91–0.92', 'about 80% of the benefit kept'],
  ['count-based child mass, plain neighbours, no persistence, no warm-up, θ 1.5, K_G 100, κ sign', '≈ 1', 'no measurable effect']], [3.2, 0.8, 2.2]);

H2('4.6 Where every setting comes from');
IDEA('Each setting in the code is tagged by its source: the paper, our assumption (tested or not), or our method (tested by the ablation).');
TBL(['Setting', 'Value', 'Source'], [
  ['B_R, B_P, ξ, K', '200, 1500, 0.3, 1', 'paper, Table 1 caption (p. 5)'],
  ['grid size, neighbours, γ, λc per PDE', 'e.g. Burgers 25×25, 4, 0.3, 0', 'paper, Table 1'],
  ['network size, Adam, iterations, learning rate', '4×128, 40k–100k, 1e-3', 'inside the paper\'s stated ranges (Sec. 4.1)'],
  ['α, τ', '1, 1', 'our tuning on seed 1999 (validation residual)'],
  ['learning-rate decay', 'smooth, to 1%', 'ours: step decay caused 13× error swings late in training'],
  ['pool size N', '131,072', 'ours: enough candidates in the smallest cells'],
  ['κ, β_E, β_p, η, batch, IC/BC weights', '1, 0.9, 0.9, 0.05, 2048, 1', 'assumptions, then tested one at a time in notebook 15 (section 4.11)'],
  ['θ_split, P_split, K_G, k_warm, D_max', '2, 2, 500, 5000, 2–3', 'ours; supported by the ablation'],
  ['θ_merge, P_merge', '0.5, 3', 'ours; set below θ_split for hysteresis; untested'],
  ['dir_bins, dir_rho, dir_min', '4, 0.25, 64', 'ours; checked offline; sensitivity untested']], [2.6, 1.6, 2.4]);

H2('4.7 Reproducibility and machine dependency');
IDEA('The same code, settings, seed and machine give exactly the same numbers; different hardware changes the last digits, which can grow over a long run.');
B(['Each random stream (pool, network start, batches, probes, observations) has its own seed, so adding a feature does not shift the others.',
  'A run that is stopped and resumed from its **checkpoint** gives exactly the same result as an uninterrupted one (automated tests check this).',
  'Runs from different Kaggle sessions, on different T4 machines and days, are bit-identical. Notebook 16 reran 10 runs 18 days later with a newer code version (0.12.0 instead of 0.4.0) on another T4: all 10 matched the originals in every one of their 80 logged evaluations; only the wall-clock time differed.',
  'Changing the number of CPU threads changed results by about 1 part in 10 million after 400 steps. Over a full run such tiny differences can grow: two code paths doing the same maths ended 25% apart on one seed. This is why every claim uses 5–15 paired seeds, and why all comparison runs used the same GPU type (Tesla T4).',
  'On **different hardware** (our laptop CPU instead of a T4 GPU) the runs start almost identical (one example: 0.03% apart after 500 steps) but drift apart, and end like different seeds (median 6% different, at most 24%). The conclusion still holds: ours beats the fixed 6×6 grid 1.71× on the CPU (3/3 seeds) against 1.77× on the T4.']);

H2('4.8 The benchmark PDEs');
IDEA('We used the six problems of the paper, each with a different kind of difficulty.');
TBL(['PDE', 'What it models', 'Where the difficulty is'], [
  ['Burgers', 'fluid speed with small viscosity', 'a thin, stationary shock at x = 0'],
  ['Schrödinger (nonlinear)', 'a wave packet (complex-valued)', 'a sharp peak in the middle, localised in x and t'],
  ['KdV', 'shallow-water solitary waves', 'interacting waves spread over the domain; the grid size hardly matters'],
  ['Allen–Cahn', 'phase separation', 'thin interfaces, but the grid size hardly matters'],
  ['VCMS-FL and VCMS-SD', 'a moving source in a medium (our own reference solver)', 'a diagonal band in (x, t) and a thin layer at t ≈ 0']], [1.4, 2.2, 2.6]);

H2('4.9 Experiment names');
TBL(['Name', 'Meaning'], [
  ['E0 / E1', 'uniform sampling / fixed DREIS on the paper\'s grid'],
  ['E3', 'ours (dynamic grid) from the paper\'s grid'],
  ['C1q / C3q', 'fixed DREIS / ours from a 4× coarser grid (Burgers 6×6)'],
  ['C1 / C3', 'the same from a 2× coarser grid'],
  ['E4, F1', 'fixed DREIS on a 2× / 4× finer grid'],
  ['F3 / F3m', 'ours from a 2× finer (pre-split) start, without / with merging'],
  ['A_*', 'ablation variants of C3q (section 4.5)'],
  ['D3q / D3 / D3m', 'direction-adaptive splitting from 6×6 / the paper grid / the 2× finer start with merging'],
  ['I0, I1, I1q, I3q, ID3q', 'inverse Burgers with the samplers of E0, E1, C1q, C3q, D3q'],
  ['I0L … ID3qL', 'the same inverse runs finished with L-BFGS'],
  ['H_*', 'C3q with one untuned setting changed (sensitivity sweep, section 4.11)'],
  ['HWT4_C1q, HWT4_C3q', 'C1q and C3q rerun on another GPU session (hardware check, section 4.7)']], [1.4, 4.6]);

H2('4.10 How the runs are done');
P('The code is a Python package (`dreis_lab`, version 0.12.0, 85 automated tests). Experiments run on Kaggle\'s free GPUs (2× Tesla T4, about 30 GPU-hours per week): each experiment is a notebook that installs the code and data from uploaded Kaggle datasets, runs 4 trainings in parallel, prints a REPORT block with the pre-registered verdicts and saves the results. Earlier runs needed for a comparison are attached as a third dataset, so nothing is recomputed. Locally, every new run is merged into `results/v2_all`.');

H2('4.11 Testing the settings we never tuned (sensitivity sweep)');
IDEA('A sensitivity sweep changes one setting at a time, a little up and a little down, and checks whether the result moves.');
P('Notebook 15 changed each untuned setting of our main configuration (C3q, Burgers from 6×6) to a lower and a higher value, on 5 seeds, with the same pass/fail rules as always (within 10% = insensitive).');
TBL(['Setting (default)', 'Lower', 'Higher', 'Reading'], [
  ['batch size (2048)', '1024: 0.82×, worse', '4096: **1.52× better, 5/5**', 'more points per step clearly help (only 6% slower)'],
  ['IC/BC weight (1)', '0.3: **0.52×, much worse**', '3: 1.63×, but only 3/5', 'never weaken the conditions; stronger is promising'],
  ['β_E, energy memory (0.9)', '0.8: 0.88×', '0.95: 1.22×, 4/5', 'smoother energies help'],
  ['β_p, probability memory (0.9)', '0.8: 1.13×, 4/5', '0.95: 0.93×', 'faster-reacting probabilities help'],
  ['κ, neighbour weighting (1)', '0.5: 1.06×', '2: 1.13×, 4/5', 'probably noise: κ hardly changes the sampling'],
  ['η, uniform floor (0.05)', '0.02: 1.02×', '0.10: 1.00×', 'no effect']], [1.6, 1.3, 1.4, 2.0]);
WHY('The settings of the sampler itself are robust. The settings of the loss (batch size, condition weights) matter most; they are shared by every method, so our comparisons stay fair, but all methods could be about 1.5× more accurate with a larger batch. My prediction that no setting would be clearly better was wrong. "Better" results must be confirmed on fresh seeds before a default is changed, because any small change moves single runs by up to ±30%.');

// ================================================================ PART 5
H1('Part 5. What We Found');
H2('5.1 Rescue from a too-coarse grid (the main robustness result)');
IDEA('From a grid that is too coarse, our method refines where needed and recovers the accuracy that a fixed coarse grid loses.');
P('On Burgers, from the 6×6 grid, ours is **1.63× more accurate** than fixed DREIS on the same 6×6 grid (15/15 seeds) and matches the paper\'s tuned 25×25 grid while using about half its cells. On Schrödinger the rescue is smaller (1.16×, 5/5) because the coarse grid hurts less there. On KdV even a fixed 9×7 grid (63 cells) is within about 12% of the paper\'s 1,080-cell grid, so there is nothing to rescue: ours refines a little and leaves the error unchanged (1.00).');

H2('5.2 Grid sensitivity');
IDEA('Fixed DREIS is sensitive to the grid size; ours much less so.');
P('Across grids from 4× coarser to 2× finer than the paper\'s, fixed DREIS on Burgers varied by **1.71×** between its worst and best grid; ours varied by about **1.09×**. Our pre-registered rule asked for ours to be within 10% of the best fixed grid from every start; it missed narrowly (0.905), and we report it as missed. On Schrödinger even fixed DREIS is barely grid-sensitive (1.14×). At the paper\'s own tuned grid our quadtree version gives no accuracy gain.');

H2('5.3 Direction-adaptive splitting');
P('About **10% more accurate at the same number of cells on Burgers** (1.095, 15/15 seeds, confirmed on fresh seeds at 1.098, 5/5). From the 6×6 start the gain was smaller (1.079 over 15 seeds; 1.045 on the fresh seeds, just under our bar) with about half the added cells. Neutral on Schrödinger (1.01). This is the one confirmed accuracy gain of our method over the quadtree. It was not made the default because a rule fixed in advance (fewer cells from the paper grid) could not be met: both methods hit the same cell cap.');

H2('5.4 Merging');
P('A cell-saving tool: 29–42% fewer cells at equal accuracy from a too-fine start; no effect from a coarse start (section 3.6).');

H2('5.5 Inverse problems and L-BFGS');
IDEA('In an inverse problem the PDE contains an unknown number, and the network must find it from measured data while it learns the solution.');
P('We made the Burgers viscosity ν unknown (starting guess 0.05; true value 0.01/π ≈ 0.00318) and gave the network **2,000 measurements of u** at random points, with **1% random noise** added. The network learns u and ν together: the loss now has a third part, the mismatch with the measurements. The samplers choose only where the PDE residual is checked; all measurements are used at every step.');
B(['**Adam phase (40,000 steps):** the same ordering as before. DREIS beats uniform (1.65× on u, 1.80× on ν), ours rescues the 6×6 start (1.37×, 1.44×), and ours matches the paper grid with about half the cells; all 5/5. But no method had found ν yet (errors 42–79%): every run was still improving.',
  '**L-BFGS:** an optimiser that uses the history of recent gradients to estimate the curvature of the loss and take much better steps. It needs the same loss at every step, so it works on a **fixed** set of points (10,000 drawn once from each run\'s final sampling distribution). It is the standard way to finish inverse PINNs.',
  '**After up to 5,000 L-BFGS iterations (about 6 minutes per run):** every method found ν to about **0.5%** (worst single run 1.5%), and the error in u fell to about 6×10⁻⁴, better than any of our forward results. But the sampler no longer mattered: uniform was even slightly better than DREIS.']);
RF('inverse.png', 600, 'Learned ν and error during training (geometric mean over 5 seeds); the shaded part is the L-BFGS finish.');
WHY('Adaptive sampling makes the first, stochastic phase converge faster; a deterministic L-BFGS finish then removes the difference. Our method was never worse than the paper\'s and used about half the cells.');

H2('5.6 Summary');
TBL(['Question', 'Answer'], [
  ['Is ours better than DREIS on its own tuned grid?', 'No accuracy gain with the quadtree; about 10% better on Burgers with direction-adaptive splitting at the same number of cells.'],
  ['Does it protect against a badly chosen grid?', 'Yes: 1.63× better than a fixed 6×6 grid on Burgers (15/15), 1.16× on Schrödinger; much less grid-sensitive overall.'],
  ['What is essential in the method?', 'Area weighting (without it 0.47×) and splitting in the right direction (t-only 0.65×).'],
  ['Does merging help?', 'It saves 29–42% of cells from a too-fine start at equal accuracy.'],
  ['Does it work for inverse problems?', 'It speeds up the Adam phase; after L-BFGS all samplers find ν to ~0.5% with no difference between them.'],
  ['Is it novel?', 'To our knowledge, for the DREIS-specific version; the closest prior work (Trynda et al. 2025) still has to be read in full. The DREIS paper itself lists an adaptive grid as future work.'],
  ['Does it help on every PDE?', 'Only where the grid size matters (Burgers, Schrödinger). On KdV, Allen–Cahn and the VCMS cases the grid hardly matters, and ours is neutral (KdV 1.00 with a quarter of the paper\'s cells).'],
  ['Are the untuned settings a problem?', 'The sampler settings are robust. The batch size and IC/BC weights matter (batch 4096 is 1.52× better for every method alike); comparisons stay fair.'],
  ['Does it depend on the machine?', 'On the same GPU type it is exactly reproducible (10/10 runs identical 18 days later). On a CPU single runs differ like different seeds (median 6%), but the conclusions do not change (1.71× vs 1.77×).'],
  ['What is still open?', 'Confirming the better settings on fresh seeds; new PDEs with sharp features.']], [2.2, 3.8]);

// ================================================================ PART 6
H1('Part 6. Glossary');
TBL(['Term', 'Meaning'], [
  ['Ablation', 'removing or changing one part of a method to see if it matters'],
  ['Adam', 'the standard stochastic optimiser used to train the network, one small step per batch'],
  ['Area weighting', 'giving each cell probability in proportion to its area (times its energy); our essential correction'],
  ['Batch', 'the 2,048 residual points used in one training step'],
  ['Boundary / initial condition', 'what the solution must be at the ends of the domain / at t = 0'],
  ['Cell (region, leaf)', 'one rectangle of the grid; leaves are the cells that currently exist'],
  ['Checkpoint', 'a saved state of a run, from which it can resume exactly'],
  ['Coarse / fine grid', 'few large cells / many small cells'],
  ['Collocation point', 'a point where the PDE residual is checked'],
  ['Contact weight', 'a neighbour\'s share in proportion to the length of the shared edge'],
  ['Depth (D_max)', 'how many times a cell has been split (the limit)'],
  ['Direction-adaptive splitting', 'each hot cell chooses to cut along x, t or both from its own residuals'],
  ['DREIS', 'Dynamic Regional Energy-based Importance Sampling, the paper\'s method'],
  ['DG-DREIS', 'our Dynamic-Grid DREIS'],
  ['Energy', 'a cell\'s running average of log(1 + residual²): its difficulty'],
  ['Exploration (ξ)', 'the share of probing that ignores difficulty, so easy cells are still checked'],
  ['Fresh seeds', 'seeds never used before for a method, to confirm a result found on other seeds'],
  ['Geometric mean', 'the average of ratios on a log scale'],
  ['Grid event', 'the split/merge decision, every 500 steps after the warm-up'],
  ['Importance weight', 'a point\'s weight, ∝ 1 / its sampling probability, so the loss stays fair'],
  ['Inverse problem', 'finding an unknown quantity in the PDE from measured data'],
  ['L-BFGS', 'an optimiser that uses curvature information; works on a fixed point set; used to finish inverse runs'],
  ['L2RE', 'relative L2 error: overall error relative to the size of the solution'],
  ['L_max', 'the cap on the total number of cells'],
  ['Merging', 'joining easy sibling cells back into their parent'],
  ['Paired comparison', 'comparing two methods seed by seed'],
  ['Persistence (P_split, P_merge)', 'how many grid events in a row a cell must be hot (or cold) before it is split (merged)'],
  ['PINN', 'physics-informed neural network: a network trained to satisfy the PDE'],
  ['Pool', 'the 131,072 fixed candidate points from which batches and probes are drawn'],
  ['Pre-registration', 'fixing the pass/fail rules and predictions before running'],
  ['Probing', 'checking the residual at 1,500 points in 200 cells to update the energies'],
  ['Propagation (γ, κ)', 'sharing part of a cell\'s probability with its neighbours'],
  ['Quadtree', 'a grid built by splitting cells into 2×2 children, repeatedly'],
  ['Residual', 'what is left when the network\'s guess is put into the PDE; zero for an exact solution'],
  ['Seed', 'the number that fixes all randomness of a run'],
  ['Shock', 'a very thin layer where the solution jumps (Burgers, x = 0)'],
  ['Splitting (θ_split)', 'cutting a cell that stays more than 2× harder than average'],
  ['Tempering (τ)', 'how strongly importance weights correct for uneven sampling'],
  ['Validation residual', 'the PDE residual on fixed held-out points; used for tuning without the true solution'],
  ['Warm-up (k_warm)', 'the first 5,000 steps, with no grid events'],
  ['x-only / t-only split', 'cutting a cell into 2 side-by-side (finer in space) / 2 stacked (finer in time) children']], [1.8, 4.2], { size: 16 });

// ================================================================ DOCUMENT
const numbering = { config: [{ reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
  ...numRefs.map(r => ({ reference: r, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 320 } } } }] }))] };
const doc = new Document({
  creator: 'DREIS project', title: 'DREIS-PINN and Dynamic Grids: Every Concept Explained',
  styles: { default: { document: { run: { font: FONT, size: 20 } } },
    paragraphStyles: [
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { size: 30, bold: true, color: C.accent, font: FONT }, paragraph: { spacing: { before: 240, after: 140 }, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { size: 24, bold: true, color: C.accent, font: FONT }, paragraph: { spacing: { before: 220, after: 90 }, outlineLevel: 1, keepNext: true } },
      { id: 'Heading3', name: 'Heading 3', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { size: 21, bold: true, color: '333333', font: FONT }, paragraph: { spacing: { before: 140, after: 70 }, outlineLevel: 2, keepNext: true } }] },
  numbering,
  sections: [{ properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, bottom: 1200, left: 1440, right: 1440 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: 'DREIS-PINN and Dynamic Grids — Every Concept Explained', size: 16, color: '808080' })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: ['Page ', PageNumber.CURRENT], size: 16, color: '808080' })] })] }) },
    children: body }]
});
Packer.toBuffer(doc).then(b => { const out = path.join(HERE, '..', 'explaination_full.docx'); fs.writeFileSync(out, b); console.log('wrote', out, b.length); });
