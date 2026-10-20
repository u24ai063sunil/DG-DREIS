// Builds report_implementation_DREIS_OUR_solution.docx (mentor report, <= 10 pages) from metrics.json + fig/*.png
const fs = require('fs');
const path = require('path');
const { Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, ShadingType, AlignmentType,
  HeadingLevel, LevelFormat, BorderStyle, Footer, Header, PageNumber } = require('docx');

const HERE = __dirname;
const M = JSON.parse(fs.readFileSync(path.join(HERE, 'metrics.json')));
const CW = 9026, FONT = 'Arial';
const C = { accent: '1F4E79', blue: 'E8F1FA', warn: 'FFF4E0', good: 'E6F4EA', bad: 'FDECEA', head: 'D9E6F2' };
const e2 = x => (x === null || x === undefined) ? '-' : Number(x).toExponential(2);
const f2 = x => (x === null || x === undefined) ? '-' : Number(x).toFixed(2);
const rw = s => (s && s.ratio !== undefined) ? `${f2(s.ratio)}× (${s.wins}/${s.npair})` : '-';
const f3 = x => (x === null || x === undefined) ? '-' : Number(x).toFixed(3);
const inv = s => (s && s.ratio) ? (1 / s.ratio).toFixed(2) + '×' : '-';
const ci = s => (s && s.lo !== undefined) ? `${f2(s.lo)}–${f2(s.hi)}` : '-';
const KP = M.nb13b.pairs, K13 = M.nb13b;
const S15 = M.nb15, H16 = M.nb16;
const sv = e => `${f2(S15[e].ratio)} (${S15[e].wins}/${S15[e].npair})`;
const N10 = M.nb10, N11 = M.nb11, NB = M.nb10b, NBP = M.nb10b_pairs, N12 = M.nb12, Q5 = M.q5, N13 = M.nb13, N14 = M.nb14;
const P13 = N13.pairs, I14 = N14.stats, J14 = N14.pairs, L14 = M.nb14b.stats, K14 = M.nb14b.pairs;
const pc2 = x => (100 * x).toFixed(2) + '%';
const ruvL = k => `${f2(K14[k].u.ratio)} (${K14[k].u.wins}/${K14[k].u.npair})`;
const rnuL = k => `${f2(K14[k].nu.ratio)} (${K14[k].nu.wins}/${K14[k].nu.npair})`;
const ruv = k => `${f2(J14[k].u.ratio)} (${J14[k].u.wins}/${J14[k].u.npair})`, rnu = k => `${f2(J14[k].nu.ratio)} (${J14[k].nu.wins}/${J14[k].nu.npair})`;
const pc = x => Math.round(100 * x) + '%';
const shp = v => `${pc(v[0])} / ${pc(v[1])} / ${pc(v[2])}`;
const SPREAD_FIX = N10.C1q.gm / N10.E1.gm;
const NAME = { allen_cahn: 'Allen–Cahn', burgers: 'Burgers', kdv: 'KdV', schrodinger: 'Schrödinger', vcms_fl: 'VCMS-FL', vcms_sd: 'VCMS-SD' };
const S6 = ['allen_cahn', 'burgers', 'kdv', 'schrodinger', 'vcms_fl', 'vcms_sd'];

function runs(text, base = {}) {
  const out = []; const re = /(\*\*[^*]+\*\*|`[^`]+`)/g; let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    out.push(t.startsWith('**') ? new TextRun({ text: t.slice(2, -2), bold: true, ...base })
      : new TextRun({ text: t.slice(1, -1), font: 'Courier New', size: 17, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}
const body = []; let numCount = 0; const numRefs = [];
const H1 = (t, br = true) => body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: br, children: [new TextRun(t)] }));
const H2 = t => body.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] }));
const P = t => body.push(new Paragraph({ spacing: { after: 100 }, children: runs(t) }));
const B = (items, ref = 'bul') => items.forEach(t => body.push(new Paragraph({ numbering: { reference: ref, level: 0 }, spacing: { after: 50 }, children: runs(t) })));
const N = items => { const ref = 'num' + (numCount++); numRefs.push(ref); B(items, ref); };
function box(text, fill, label) {
  body.push(new Paragraph({ shading: { type: ShadingType.CLEAR, fill, color: 'auto' }, border: { left: { style: BorderStyle.SINGLE, size: 18, color: C.accent, space: 6 } },
    spacing: { before: 60, after: 120 }, indent: { left: 120, right: 120 },
    children: [...(label ? [new TextRun({ text: label + '  ', bold: true, color: C.accent })] : []), ...runs(text)] }));
}
function FIG(file, w, cap) {
  const buf = fs.readFileSync(path.join(HERE, 'fig', file)); const W = buf.readUInt32BE(16), Hh = buf.readUInt32BE(20);
  body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 80 }, children: [new ImageRun({ type: 'png', data: buf, transformation: { width: w, height: Math.round(w * Hh / W) } })] }));
  body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 140 }, children: [new TextRun({ text: cap, italics: true, size: 16, color: '444444' })] }));
}
function TBL(headers, rows, fr, fills = null) {
  const tot = fr.reduce((a, b) => a + b, 0); const widths = fr.map(f => Math.floor(CW * f / tot)); widths[widths.length - 1] += CW - widths.reduce((a, b) => a + b, 0);
  const bd = { style: BorderStyle.SINGLE, size: 4, color: 'A6A6A6' }; const borders = { top: bd, bottom: bd, left: bd, right: bd };
  const cell = (t, i, hdr, fill) => new TableCell({ width: { size: widths[i], type: WidthType.DXA }, borders, margins: { top: 45, bottom: 45, left: 80, right: 80 },
    shading: hdr ? { type: ShadingType.CLEAR, fill: C.head, color: 'auto' } : (fill ? { type: ShadingType.CLEAR, fill, color: 'auto' } : undefined),
    children: [new Paragraph({ children: runs(String(t), { size: 17, bold: hdr ? true : undefined }) })] });
  body.push(new Table({ width: { size: CW, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, i, true)) }),
      ...rows.map((r, k) => new TableRow({ children: r.map((t, i) => cell(t, i, false, fills ? fills[k] : null)) }))] }));
  body.push(new Paragraph({ spacing: { after: 80 }, children: [] }));
}

// ============================================================ PAGE 1: title + summary
body.push(new Paragraph({ spacing: { before: 200, after: 80 }, alignment: AlignmentType.CENTER, children: [new TextRun({ text: 'Implementation of DREIS-PINN and Our Dynamic-Grid Solution', bold: true, size: 36, color: C.accent })] }));
body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: [new TextRun({ text: 'Progress report for faculty review', size: 22, color: '444444' })] }));
body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [new TextRun({ text: 'October 2026 — updated 20 October with the review follow-ups, notebooks 12–16, related work and answers to the new questions', size: 20, color: '666666' })] }));
H2('Summary');
P('We implemented the DREIS sampler from **“DREIS-PINN: Dynamic Regional Energy-Based Importance Sampling for Physics-Informed Neural Networks”** (Yu et al.) and reproduced it on six benchmark settings. We then designed and tested **DG-DREIS**, our extension that replaces the paper’s fixed regional grid with a dynamic quadtree grid, the limitation the paper itself names as future work.');
TBL(['Question', 'Short answer'], [
  ['Did we reproduce the paper’s method?', `**Yes, in mechanism.** DREIS beats uniform sampling ${f2(M.E1_vs_E0_burgers.ratio)}× on Burgers (all seeds); energy fields match the paper’s figures. Absolute errors differ because the paper omits most training settings.`],
  ['Is our dynamic grid more accurate than DREIS?', `**No, with one exception.** At the paper’s own grid the quadtree is equal or slightly worse (Burgers, 10 seeds: ${f2(N10.E3.ratio)}×, CI ${ci(N10.E3)}). Choosing the split direction per cell makes it ~10% more accurate than the quadtree on Burgers at the same cell count, confirmed on fresh seeds (Section 6.5).`],
  ['Where is our method better?', `**When the grid is too coarse.** From a 4× coarser grid it beats fixed DREIS on the same grid by ${f2(M.C3q_vs_C1q_all.ratio)}× (${M.C3q_vs_C1q_all.wins}/${M.C3q_vs_C1q_all.npair} seeds) and comes within 1% of the paper’s tuned grid with ~${Math.round(M.nb09.C3q.leaves)} instead of 625 cells.`],
  ['Review follow-ups', `**Done (Section 6).** Too-fine grids (50×50, 100×100) cost little; “why 4 children”: the split direction matters, not the number; ablation: area weighting is essential (paper formulas: ${inv(N11.A_lit)} our error). Choosing the split direction per cell keeps the accuracy with about half the added cells (Section 6.4). Inverse problem (unknown viscosity): the advantages carry over to Adam training; finishing with L-BFGS identifies ν to about 0.5% with every sampler, after which they end level (Section 6.6).`],
  ['Related work; questions of 14 Oct', '**Section 8.** Closest prior art: Trynda et al. (2025), only its abstract read so far; novelty claimed “to our knowledge”. Short answers to all six questions.'],
  ['What could we not improve?', `Accuracy at the paper’s grid; staying within 10% of the tuned grid from every start (12×12: ${f3(N10.C3.ratio)}, needed 0.909); VCMS and Allen–Cahn/KdV/VCMS-FL from coarse starts; probe coverage, probe reuse and merging.`],
  ['Scale of the study', `${M.n_runs} training runs, ~${Math.round(M.run_hours)} GPU run-hours on Kaggle (2× Tesla T4), 85 automated tests, decision rules fixed before each experiment.`]], [1.3, 4]);
box(`Our contribution is **protection against a poorly chosen grid**, not higher peak accuracy. The paper hand-tunes the grid for every equation; with a too-coarse grid fixed DREIS reaches ${f2(SPREAD_FIX)}× the error of the tuned grid, while ours stays within ${inv(N10.C3)} from every starting grid tested on Burgers (10 seeds). The ablation shows this needs our area-weighted (measure-consistent) formulas: with the paper’s per-region formulas the dynamic grid is worse than no refinement.`, C.good, 'Main finding.');

FIG('gridsens.png', 470, 'Burgers (10 seeds): error vs grid choice. Fixed DREIS (grey) degrades on coarse grids; DG-DREIS (red) stays close to the tuned grid from every start. Too-fine grids cost little for either.');

// ============================================================ 1 WHAT WE DID
H1('1. What We Did');
TBL(['Step', 'What', 'Outcome'], [
  ['1. Analysis', 'Studied the paper’s equations (Eq. 1–6, Algorithm 1) and found that a naive dynamic grid would silently inflate sampling mass on split cells', 'Measure-consistent design (`complete_solution.docx`)'],
  ['2. Implementation', 'Python package: 5 PDEs, reference solvers, DREIS sampler, quadtree grid, trainer, metrics', '85 tests; exact match to the paper’s equations verified'],
  ['3. Reproduction', 'Paper’s method (fixed DREIS) vs uniform sampling on all 6 settings', 'Mechanism reproduced; Burgers gain close to paper'],
  ['4. Tuning', 'Unreported values tuned once on a separate seed, by held-out PDE residual', 'α = 1, τ = 1 frozen for all runs'],
  ['5. Our method', 'DG-DREIS vs DREIS: same budget, paired seeds, pre-registered pass/fail rules', 'Equal accuracy at the paper grid; robust to coarse grids'],
  ['6. Confirmation', 'Every apparent win re-tested on fresh seeds', 'Two apparent wins retracted; one robust result kept'],
  ['7. Improvement attempts', 'Full probe coverage, probe reuse, merging', 'None improved accuracy'],
  ['8. Review follow-ups', 'Grid sensitivity from 6×6 to 100×100 incl. merging; ablation of 15 one-change variants; per-cell split direction; related-work study', 'Coarse-grid protection confirmed; area weighting and split direction matter; half the added cells with direction-adaptive splits']], [0.9, 2.6, 1.8]);
H2('Experimental protocol');
B(['Network: tanh MLP 4×128, Adam (lr 1e-3 decaying to 1e-5), 40k–100k iterations, batch 2,048, candidate pool 131,072 points.',
  'Main metric: relative L2 error (L2RE), median over the last 20% of training (robust to end-of-training spikes). MAE and max error also recorded.',
  'Fairness: same pool, network, budget and paired seeds for every method; tuning never used the reference solution.',
  '**Pass rule for any "better" claim:** more than 10% better **and** better on at least 4 of 5 (or 8 of 10) seeds, then confirmed on fresh seeds.']);
H2('Benchmarks (same as the paper)');
TBL(['Setting', 'Difficulty', 'Paper grid', 'Reference solution'], [
  ['Allen–Cahn', 'Sharp interfaces', '40×40', 'Our spectral solver (paper’s equation form)'],
  ['Burgers', 'Shock formation', '25×25', 'Raissi et al. dataset'], ['KdV', 'Dispersive solitons', '36×30', 'Raissi et al. dataset'],
  ['Schrödinger', 'Complex-valued oscillations', '25×20', 'Raissi et al. dataset'],
  ['VCMS-FL / VCMS-SD', 'Moving heat source, variable coefficient', '26×24 / 36×28', 'Our finite-volume solver (reconstructed)']], [1.1, 1.6, 0.9, 2]);

// ============================================================ 2 PAPER / ASSUMED / ADDED
H1('2. Available in the Paper, Assumed by Us, Added by Us');
TBL(['Available in the paper', 'Assumed by us (not reported)', 'Added by us'], [
  ['Full DREIS algorithm: probing, energy, neighbour fallback, EMA, sampling distribution (Eq. 1–6)', 'Candidate-pool size N = 131,072; batch size 2,048', 'Measure-consistent dynamic quadtree grid (DG-DREIS)'],
  ['Grid size, connectivity, γ, λ_c per PDE (Table 1)', 'Tempering α, softmax κ, EMA β_E, damping β_p, floor η', 'Area-weighted sampling mass, so splitting a cell does not inflate its probability'],
  ['B_R = 200, B_P = 1,500, ξ = 0.3, K = 1 or 20', 'Importance-correction schedule τ_k (we use τ rising to 1)', 'Edge-length-weighted neighbour averaging for unequal cells'],
  ['PDE equations and parameters', 'Network size, learning rate and schedule, iterations per PDE, loss weights', 'Split rule with persistence, warm-up, depth and cell-count limits'],
  ['Reported errors (Tables 2–5), mechanism diagnostics', 'Domains and boundary conditions of standard benchmarks', 'Exact reduction to the paper on a uniform grid (proved and tested)'],
  ['Qualitative VCMS description (source speed, width, domain)', 'VCMS coefficient a(x), source amplitude, initial perturbation; VCMS-FL start x₀ ≈ 0.12 read off a figure', 'Optional: merging, guaranteed probe coverage, probe reuse'],
  ['', 'Allen–Cahn: we solve the equation exactly as printed (differs from the common dataset)', 'Region metrics (shock, source band), multi-seed statistics, pre-registered rules']], [1.6, 1.6, 1.6]);
box('Because the settings in the middle column are unpublished, our absolute error values cannot be compared one-to-one with the paper’s. Comparisons **between methods** are fair: all methods share identical settings.', C.warn, 'Important.');
H2('Our modification in one picture');
TBL(['', 'Paper (fixed DREIS)', 'Ours (DG-DREIS)'], [
  ['Grid', 'Fixed, chosen by hand per PDE', 'Starts from any grid; splits persistently hard cells (quadtree)'],
  ['Probability per cell', 'Equal share per region (1/R)', 'Proportional to cell area (density view)'],
  ['Neighbour influence', 'Plain mean of neighbours', 'Weighted by shared edge length'],
  ['Cost per step', 'Probes: O(B_P) residuals', 'Same (grid bookkeeping negligible)']], [1, 2, 2.4]);

// ============================================================ 3 PAPER METHOD PERFORMANCE
H1('3. Performance of the Paper’s Solution (Our Reproduction)', false);
P('Fixed DREIS (paper method) and uniform sampling, our final protocol, seed 2000 for all six settings (median L2RE). Paper values from its Table 2.');
TBL(['Setting', 'Uniform ours', 'DREIS ours', 'Gain ours', 'Uniform paper', 'DREIS paper', 'Gain paper'],
  S6.map(s => { const d = M.v2base[s]; return [NAME[s], e2(d.E0.med), e2(d.E1.med), f2(d.E0.med / d.E1.med) + '×', e2(d.paper_u[0]), e2(d.paper_d[0]), f2(d.paper_u[0] / d.paper_d[0]) + '×']; }),
  [1.1, 1, 1, 0.8, 1, 1, 0.8], S6.map(s => (M.v2base[s].E0.med / M.v2base[s].E1.med) > 1.1 ? C.good : null));
B([`**Burgers (5 seeds):** DREIS ${e2(M.E1_vs_E0_burgers.mean)} vs Uniform ${e2(M.v2base.burgers.E0_ms.mean)}: **${f2(M.E1_vs_E0_burgers.ratio)}× better on 5/5 seeds** (paper: 3.59×).`,
  'DREIS beats Uniform on 4 of 6 settings (Burgers, KdV, Schrödinger, VCMS-FL); smaller gains than the paper on Schrödinger and VCMS; slightly worse on Allen–Cahn.',
  'Absolute errors are 1.8–12× higher than the paper on 5 settings and 4.6× **lower** on KdV, which points to unreported training differences (and a different KdV setup).',
  'Mechanism reproduced: sampling follows the energy field as tightly as in the paper (correlation 0.98–1.00 vs 0.82–1.00); our concentration on the hardest 10% of regions is weaker (0.13–0.55 vs 0.16–0.82).']);
FIG('energy.png', 600, 'Figure 1. Energy fields learned by the paper’s method in our implementation; they match the paper’s Figs. 6–7 (shock band, moving-source diagonal, interface stripes, soliton tracks).');

// ============================================================ 4 OUR METHOD PERFORMANCE
H1('4. Performance of Our Methodology (DG-DREIS vs Paper’s DREIS)', false);
H2('4.1 Starting from the paper’s grid: equal accuracy');
const r5 = (s, e, m) => rw(M.ms05[s][e][m]);
TBL(['Metric (5 seeds, ratio vs DREIS; >1 = ours better)', 'VCMS-SD', 'Burgers'], [
  ['Overall L2RE', r5('vcms_sd', 'E3', 'l2re_med'), r5('burgers', 'E3', 'l2re_med')],
  ['L2RE away from initial layer / at the shock', r5('vcms_sd', 'E3', 'l2re_t05'), r5('burgers', 'E3', 'shock_rmse')],
  ['Error in source band / outside the shock', r5('vcms_sd', 'E3', 'band_rmse'), r5('burgers', 'E3', 'outside_rmse')],
  ['Mean absolute error', r5('vcms_sd', 'E3', 'mae_t05'), r5('burgers', 'E3', 'mae')]], [2.6, 1.2, 1.2]);
P('All ratios are within 0.87–1.01: **no measurable difference**. Even a uniformly 2× finer fixed grid did not help DREIS (0.86×–1.07×), so grid resolution is not what limits accuracy at the paper’s grid on these problems.');
H2('4.2 Starting from coarser grids: ours stays accurate, fixed DREIS degrades');
TBL(['Method', 'Grid / starting grid', 'Seeds', 'Burgers L2RE (mean ± sd)', 'Cells used'],
  M.gridsens.map(r => [r.method, r.grid, r.n, `${e2(r.mean)} ± ${e2(r.sd)}`, r.leaves ? Math.round(r.leaves) : '-']), [1.2, 1.6, 0.6, 1.6, 0.8],
  M.gridsens.map(r => r.method.startsWith('Ours') ? C.blue : null));
P(`All rows 10 seeds. Error relative to the paper grid, fixed DREIS / ours: 6×6 ${inv(N10.C1q)} / ${inv(N10.C3q)}, 12×12 ${inv(N10.C1)} / ${inv(N10.C3)}, 50×50 ${inv(N10.E4)} / ${inv(N10.F3)}, 100×100 ${inv(N10.F1)} / –.`);

// ============================================================ 5 BETTER / NOT
H1('5. Where We Are Better, and What We Could Not Improve', false);
H2('5.1 Conditions where our method is better than the paper’s');
TBL(['Condition (parameter)', 'Ours vs fixed DREIS on the same grid', 'Ours vs paper’s tuned grid', 'Seeds'], [
  ['Burgers, 4× coarser grid (6×6 = 36 cells)', `**${f2(M.C3q_vs_C1q_all.ratio)}× better** (${M.C3q_vs_C1q_all.wins}/${M.C3q_vs_C1q_all.npair})`, `equal (${f2(M.nb09.C3q.ratio)}×) with ~${Math.round(M.nb09.C3q.leaves)} vs 625 cells`, '10'],
  ['Burgers, 2× coarser grid (12×12 = 144 cells)', `**${f2(M.nb10_C3_vs_C1.ratio)}× better** (${M.nb10_C3_vs_C1.wins}/${M.nb10_C3_vs_C1.npair})`, `${rw(N10.C3)}, ${Math.round(N10.C3.leaves)} vs 625 cells`, '10'],
  ['Schrödinger, 4× coarser grid (6×5)', `**${f2(NBP.C3q_C1q.ratio)}× better** (${NBP.C3q_C1q.wins}/${NBP.C3q_C1q.npair})`, rw(NB.C3q), '5'],
  ['Schrödinger, 2× coarser grid (12×10)', `${f2(NBP.C3_C1.ratio)}× better (${NBP.C3_C1.wins}/${NBP.C3_C1.npair})`, rw(NB.C3), '5'],
  ['Robustness across grid choices (Burgers)', `ours: worst start ${inv(N10.C3)} the tuned grid’s error`, `fixed DREIS: worst grid ${f2(SPREAD_FIX)}×`, '10']], [1.9, 1.5, 1.6, 0.5], [C.good, C.good, C.good, C.good, C.good]);
P('In short: **whenever the grid is coarser than the hand-tuned one, our method is better than the paper’s method on that grid, with fewer cells than the tuned grid**; at the tuned grid it is equal or slightly worse. The advantage is clear on problems with a localised difficulty (Burgers shock), milder on Schrödinger.');
H2('5.2 What we could not improve');
TBL(['Attempt / setting', 'Result (ratio vs fixed DREIS; >1 = ours better)', 'Reason'], [
  ['Accuracy at the paper’s grid (Burgers, 10 seeds)', `${f2(N10.E3.ratio)}× (CI ${ci(N10.E3)})`, 'Resolution is not the bottleneck'],
  ['Within 10% of the tuned grid from every start (pre-registered)', `failed narrowly: 12×12 start ${f3(N10.C3.ratio)}×`, 'Coarse starts still cost a little'],
  ['VCMS-SD from paper or coarse grid', '0.98–1.01× overall', 'Most error sits in an initial layer of our VCMS reconstruction'],
  ['Allen–Cahn / VCMS-FL / KdV from coarse grids', `1.00× / ${f2(M.nb07.vcms_fl.C3.ratio)}× / ${f2(KP.C3q_C1q.ratio)}× (KdV from 4× coarser, 5 seeds) vs coarse fixed`, 'Difficulty spread out; on KdV even the fixed 63-cell grid is within 12% of the paper grid'],
  ['Full probe coverage (all regions probed)', rw(M.nb09.M1), 'Earlier +26% did not replicate'],
  ['Ours + full coverage', rw(M.nb09.C3c), 'Below the pass rule'],
  ['Probe reuse (fixed / ours)', `${rw(M.nb09.E1R)} / ${rw(M.nb09.C3cR)}`, 'Hardest points dominate gradients; training slows ~6×'],
  ['Merging easy cells (from a 50×50 start)', `${rw(M.nb10_F3m_vs_F3)} vs no merging`, '42% fewer cells, same error']], [1.9, 1.6, 1.8], [null, C.bad, null, null, null, null, C.bad, null]);
FIG('forest.png', 500, 'Figure 2. All Burgers variants vs the paper’s DREIS over 10 seeds (95% CIs). No variant enters the improvement zone at the paper’s grid.');

// ============================================================ 6 REVIEW FOLLOW-UPS
H1('6. Follow-up Studies Requested in the Review', false);
P('Three points were raised in the faculty review: test our method from a 50×50 grid, justify splitting into 4 children, and run an ablation study. A fourth, a study of related methods, is in Section 8; notebook 12 (Section 6.4) followed from the ablation. Both studies ran on Burgers (the grid study also on Schrödinger) with decision rules fixed before running.');
H2('6.1 Starting from a too-fine grid (50×50 and 100×100), 10 seeds');
TBL(['Grid', 'Fixed DREIS: error vs paper grid', 'Ours: error vs paper grid', 'Ours: cells used'], [
  ['6×6 (too coarse)', inv(N10.C1q), inv(N10.C3q), Math.round(N10.C3q.leaves)], ['12×12', inv(N10.C1), inv(N10.C3), Math.round(N10.C3.leaves)],
  ['25×25 (paper)', '1.00×', inv(N10.E3), Math.round(N10.E3.leaves)], ['50×50 (too fine)', inv(N10.E4), inv(N10.F3), Math.round(N10.F3.leaves)],
  ['50×50 + merging', '—', inv(N10.F3m), Math.round(N10.F3m.leaves)], ['100×100', inv(N10.F1), '—', '—']], [1.4, 1.6, 1.6, 1]);
B([`**Answer:** a too-fine grid costs little. Fixed 50×50 and 100×100 have ${inv(N10.E4)} and ${inv(N10.F1)} the paper grid’s error (not significant), and ours from 50×50 ties fixed 50×50 (${rw(M.nb10_F3_vs_E4)}). Grid choice matters mainly on the coarse side, which is where our method helps.`,
  `**Merging** (needed to coarsen a too-fine grid; we start from the paper grid pre-split once so cells can merge back) coarsened ${Math.round(100 * (1 - M.nb10_merge.refined))}% of the domain back to paper-grid cells and used 42% fewer cells, at identical error (${rw(M.nb10_F3m_vs_F3)}).`,
  `**Pre-registered verdicts:** fixed DREIS is grid-sensitive (${f2(SPREAD_FIX)}× ≥ 1.30: passed); ours within 10% of the best fixed grid from every start: **failed narrowly** (12×12: ${f3(N10.C3.ratio)}, needed 0.909). We report it as failed.`,
  `**Schrödinger (notebook 10b, 5 seeds):** fixed DREIS is barely grid-sensitive (worst grid ${f2(NB.C1q.gm / NB.E1.gm)}× the paper grid’s error; rule ≥ 1.30 not met), so there is little to rescue. Ours from 6×5 still beats fixed 6×5 by ${rw(NBP.C3q_C1q)}, every start is within 5% of the paper grid, and merging again saved ${Math.round(100 * (1 - NB.F3m.leaves / NB.F3.leaves))}% of cells at equal error. **Grid sensitivity is problem-dependent.**`]);
H2('6.2 Why 4 children? Split shape ablation (new seeds 2010–2014)');
TBL(['Children per split', 'Error ratio vs ours (wins/5)', 'Cells', 'Gain over fixed 6×6 kept'], [
  ['4 = 2×2 (ours, quadtree)', '1.00×', Math.round(N11.C3q.leaves), '100%'], ['2, along x only', rw(N11.A_b2x), Math.round(N11.A_b2x.leaves), Math.round(100 * N11.A_b2x.kept) + '%'],
  ['2, along t only', rw(N11.A_b2t), Math.round(N11.A_b2t.leaves), Math.round(100 * N11.A_b2t.kept) + '%'], ['9 = 3×3', rw(N11.A_b9), Math.round(N11.A_b9.leaves), Math.round(100 * N11.A_b9.kept) + '%'],
  ['5', 'impossible on a regular grid (5 is prime: only thin 1×5 strips)', '—', '—']], [1.5, 1.9, 0.6, 1.1], [null, C.good, C.bad, null, null]);
FIG('splitshapes.png', 600, 'Figure 3. Final grids, seed 2010 (colour = energy). 4 children refine the shock column in both directions; 2 children along x refine only across the shock and match with about 75 cells; along t refines the wrong direction; the paper formulas refine a narrow strip and leave large hot cells.');
box('**The direction of refinement matters, not the number of children.** The Burgers shock is a static vertical line in (x, t), so only x needs refining: 2 children along x match the quadtree with 4.7× fewer cells, while 2 children along t lose the whole gain. 4 (and 9) children refine both directions, so they are the safe default when the direction is not known in advance. This motivated the direction-adaptive split rule (Section 6.4).', C.blue, 'Answer.');
H2('6.3 Ablation: which parts of our method matter? (from 6×6, 5 new seeds)');
FIG('ablation.png', 520, 'Figure 4. Each variant changes one thing in our method (ratio vs ours, >1 = variant better, 95% CI). Red: clearly worse (MATTERS by the pre-registered rule).');
B([`**Area weighting (our measure-consistent formulas) is essential.** With the paper’s per-region formulas the dynamic grid has ${inv(N11.A_lit)} our error, worse than not refining at all: ${Math.round(100 * N11.A_lit.mass_ref)}% of the sampling mass lands on ${Math.round(100 * N11.A_lit.refined)}% of the domain, starving the rest (error outside the shock ${f2(N11.A_lit.outside / N11.C3q.outside)}× higher). This is the over-concentration we predicted before writing any code.`,
  `**Refine enough, early enough:** one level less depth, a higher split threshold (3) or slower grid decisions (every 2,000 steps) each cost 8–9% on all 5 seeds (${f2(N11.A_D2.ratio)}×, ${f2(N11.A_th3.ratio)}×, ${f2(N11.A_KG2000.ratio)}×).`,
  '**No measurable effect:** child mass by count vs area, contact-weighted neighbours, persistence, warm-up, threshold 1.5, decisions every 100 steps, the softmax sign, the cell cap. The method is not fragile to these choices.',
  'All four outcomes predicted before the run held.']);

H2('6.4 Choosing the split direction per cell (notebook 12, 30 runs)');
P('Following the ablation, each hot cell now chooses to split along x, along t, or both, from how its probe residuals vary along each direction (as in the MISER Monte Carlo method; no extra cost). Compared with the 2×2 quadtree from the coarse start (6×6) and from the paper grid; rules fixed before running.');
const A12 = (s, a, b) => f2(N12[s].added[a] / N12[s].added[b]) + '×';
TBL(['Start', 'PDE (seeds)', 'Error ratio vs quadtree (wins)', 'Cells added vs quadtree', 'Splits x / t / both', 'Rules'], [
  ['6×6 (coarse)', 'Burgers (10)', rw(N12.burgers.pairs.D3q_C3q), `${A12('burgers', 'D3q', 'C3q')} (${Math.round(N12.burgers.added.D3q)} vs ${Math.round(N12.burgers.added.C3q)})`, shp(N12.burgers.shapes.D3q), 'all met'],
  ['6×5 (coarse)', 'Schrödinger (5)', rw(N12.schrodinger.pairs.D3q_C3q), `${A12('schrodinger', 'D3q', 'C3q')} (${Math.round(N12.schrodinger.added.D3q)} vs ${Math.round(N12.schrodinger.added.C3q)})`, shp(N12.schrodinger.shapes.D3q), 'all met'],
  ['Paper grid', 'Burgers (10)', rw(N12.burgers.pairs.D3_E3), A12('burgers', 'D3', 'E3'), shp(N12.burgers.shapes.D3), 'cell rule failed'],
  ['Paper grid', 'Schrödinger (5)', rw(N12.schrodinger.pairs.D3_E3), A12('schrodinger', 'D3', 'E3'), shp(N12.schrodinger.shapes.D3), 'cell rule failed']],
  [0.9, 1, 1.3, 1.3, 1.1, 0.9], [C.good, C.good, C.warn, C.warn]);
box(`**Not adopted as the default (registered verdict).** From the paper grid the rule “≤ 0.60× the added cells” failed because both methods always stop at the same cell cap, so it could not be passed: a flaw in our rule, which we keep rather than re-score. From the coarse start everything held: the same accuracy, about half the added cells, and the coarse-grid rescue kept (${f2(N12.burgers.pairs.D3q_C1q.ratio)}× and ${f2(N12.schrodinger.pairs.D3q_C1q.ratio)}× vs fixed coarse). Not pre-registered: Burgers was ~10% more accurate in all 20 paired runs; checked on fresh seeds in Section 6.5.`, C.warn, 'Verdict.');
P(`The rule refines x first (Burgers up to step 10,000: ${shp(N12.burgers.shapes10k)} x / t / both). Once the shock cells reach full depth in x (by step 8,000), it continues in t: ${pc(N12.burgers.t_full_x)} of the cells refined in t already have full x-depth.`);
FIG('direction.png', 600, 'Figure 5. Final Burgers grids from 6×6 (seed 2000): quadtree (left) and direction-adaptive (middle), which refines the shock column in x first and then in t, with about half the cells. Right: split directions chosen, up to step 10,000 and over the whole run.');

H2('6.5 Fresh-seed confirmation and merging (notebook 13, Burgers, 25 runs)');
TBL(['Comparison (rule fixed before running)', 'Fresh seeds 2010–14', 'Pooled 15 seeds', 'Verdict'], [
  ['Same cell count, paper-grid start: D3 vs quadtree E3 (> 1.05, ≥ 4/5)', rw(P13.D3_E3.fresh), rw(P13.D3_E3.pooled), '**Confirmed**'],
  ['From 6×6: D3q vs quadtree C3q (> 1.05, ≥ 4/5)', `${f3(P13.D3q_C3q.fresh.ratio)} (${P13.D3q_C3q.fresh.wins}/5)`, rw(P13.D3q_C3q.pooled), 'Narrowly not'],
  ['From 6×6 vs the paper’s DREIS grid (> 1.10)', rw(P13.D3q_E1.fresh), rw(P13.D3q_E1.pooled), 'No (predicted)'],
  [`Merging + direction rule vs merging alone (seeds 2000–04)`, `${rw(N13.merge.D3m)}, ${f2(N13.merge.D3m.cells / N13.merge.F3m.cells)}× the cells`, '—', 'Accuracy kept; cell rule (≤ 0.85×) missed']],
  [2.4, 1.1, 1, 1], [C.good, C.warn, null, C.warn]);
P(`**First accuracy gain of our method confirmed on fresh seeds:** with the same number of cells, choosing the split direction per cell lowers the Burgers error by about 10% (every fresh seed 1.06–1.13). From 6×6 the gain was smaller than first measured (${f3(P13.D3q_C3q.fresh.ratio)} vs a 1.05 bar; we do not re-score narrow misses). With merging, the saved cells were reinvested in twice as many splits, which bought ${f2(N13.merge.D3m.ratio)}× accuracy rather than the predicted cell saving. Neutral on Schrödinger, so we present it as an improvement for features aligned with an axis (Burgers’ shock is a vertical line in x–t), not as the new default.`);
H2('6.6 Inverse problem: Burgers with unknown viscosity (notebooks 14 and 14b, 50 runs)');
TBL(['Comparison (rule fixed before running; 5 seeds)', 'u error ratio', 'ν error ratio', 'Verdict'], [
  ['DREIS vs uniform (> 1.10, ≥ 4/5)', ruv('I1_I0'), rnu('I1_I0'), 'holds'],
  ['Ours vs fixed DREIS, both 6×6 (> 1.10, ≥ 4/5)', ruv('I3q_I1q'), rnu('I3q_I1q'), 'holds'],
  [`Ours from 6×6 vs paper grid (≥ 1/1.10; ${Math.round(I14.I3q.cells)} vs 625 cells)`, ruv('I3q_I1'), rnu('I3q_I1'), 'holds'],
  ['Direction-adaptive vs quadtree (reported only)', ruv('ID3q_I3q'), rnu('ID3q_I3q'), 'small, consistent'],
  [`After L-BFGS: ν error ≤ 5% (all methods: ${pc2(L14.ID3qL.gm_nu_err)}–${pc2(L14.I1qL.gm_nu_err)})`, `u ≈ ${e2(L14.I3qL.gm_u)}`, '—', 'identified'],
  ['After L-BFGS: DREIS vs uniform (> 1.10, ≥ 4/5)', ruvL('I1L_I0L'), rnuL('I1L_I0L'), 'not met'],
  ['After L-BFGS: ours vs paper grid (≥ 1/1.10)', ruvL('I3qL_I1L'), rnuL('I3qL_I1L'), 'holds']], [2.4, 1, 1, 1], [C.good, C.good, C.good, null, C.good, C.warn, C.good]);
box(`ν is learned with the network from 2,000 observations with 1% noise, starting 16× too large. **Every rule and prediction held**: the forward-problem ordering carries over, and a wrong early ν did not mislead the sampler. After 40,000 Adam steps no method had identified ν (learned ${e2(I14.I3q.nu_med)} vs true 3.18e-3). **Finishing each run with L-BFGS (notebook 14b)** identified ν to about 0.5% with every sampler and gave a u error (${e2(L14.I3qL.gm_u)}) better than any forward result, but the samplers then ended level (uniform slightly ahead). So for inverse problems the sampler speeds up the Adam phase; it does not improve the final answer.`, C.warn, 'Result.');

// ============================================================ 7 RIGOUR
H1('7. Reliability of the Results', false);
B(['**Seed noise is large:** fixed DREIS on Burgers varies 2.8× between random seeds. With 5 seeds, effects under ~20% cannot be detected reliably.',
  '**Two apparent wins were retracted after fresh-seed confirmation:** ours 1.19× better than the paper grid (fresh seeds: 0.82×, pooled 0.99×) and full probe coverage +26% (fresh seeds: 0.86×). The coarse-grid advantage (1.69×) held on every one of 10 seeds.',
  '**End-of-training fluctuations** produced a fake 3.5× DREIS gain on Allen–Cahn in our first run; we switched to the median of the last 20% of training.',
  '**Correctness checks:** 85 tests, including an exact match of our DREIS update to an independent implementation of the paper’s equations, mass conservation on splitting, and bit-identical resume after interruption.']);
H2('Limitations');
B(['Unreported paper settings prevent one-to-one comparison of absolute errors.',
  'VCMS is our own reconstruction from the paper’s description.',
  'Our method’s strongest evidence is on Burgers; other settings have 3 seeds; the ablation used 5 seeds on Burgers only, and its split-direction result is specific to a static shock.',
  'Only uniform sampling and DREIS were compared (not RAD, R3, ASM II, DMIS). The closest prior art (Trynda et al. 2025) has been read only as an abstract.',
  'All runs on one GPU type (T4); untuned defaults (κ, β_E, β_p, η, batch size) have no sensitivity sweep yet.',
  'The inverse test used one PDE, one noise level and one data size; after L-BFGS the samplers ended level.',
  'All problems are one space dimension plus time.']);

// ============================================================ APPENDIX
H2('Appendix: experiment names used in this report');
TBL(['Name', 'Meaning'], [['E0', 'Uniform sampling'], ['E1', 'Paper’s fixed DREIS at the paper’s grid'], ['E3', 'Ours (DG-DREIS) starting from the paper’s grid'],
  ['E4', 'Fixed DREIS on a 2× finer grid'], ['C1 / C3', 'Fixed / ours from a 2× coarser grid'], ['C1q / C3q', 'Fixed / ours from a 4× coarser grid'],
  ['M1', 'Fixed DREIS probing all regions every refresh'], ['C3c', 'Ours from 4× coarser grid with full probe coverage'], ['E1R / M1R / C3cR', 'Probe reuse variants'],
  ['F1 / F3 / F3m', 'Fixed 100×100 / ours from 50×50 / ours from 50×50 with merging'], ['A_…', 'Ablation variants of ours from 6×6 (Section 6.2–6.3)'], ['D3q / D3 / D3m', 'Ours from 4× coarser / from the paper grid / from 50×50 with merging, with direction-adaptive splitting (Sections 6.4–6.5)'],
  ['I0 / I1 / I1q / I3q / ID3q', 'Inverse-problem versions of E0 / E1 / C1q / C3q / D3q (Section 6.6)'], ['I0L … ID3qL', 'The same runs finished with L-BFGS (notebook 14b)']], [1, 4]);
P(`Frozen settings for all methods: B_R 200, B_P 1,500, ξ 0.3, K 1, α 1, τ 1, β_E 0.9, β_p 0.9, η 0.05, κ 1. Ours additionally: split threshold 2× average energy, persistence 2 decisions, decision every 500 steps after a 5,000-step warm-up, depth ≤ 2 (3 for 4× coarser starts), ≥ 8 points per child, cell count capped at the paper grid’s size. Full details: DREIS_Project_Report.docx and complete_solution.docx.`);

// ============================================================ 8 RELATED WORK + QUESTIONS OF 14 OCT
H1('8. Related Work and the Questions of 14 October', false);
P('Full versions: `docs/RELATED_WORK.md` (48 checked references) and `docs/PROFESSOR_QA_OCT14.md`.');
TBL(['Related work', 'Relation to our method'], [
  ['DREIS paper (Yu et al.)', 'Lists “an adaptive grid that refines high-energy regions” as future work (p. 11); its region probability has no area factor, which on a refined grid is our failing A_lit variant'],
  ['RAD, R3, ASM II (Mao & Meng 2023), DMIS (Yang, Qiu & Fu 2023)', 'DREIS’s baselines. ASM II uses fixed subdomains; DMIS uses an adaptive mesh only to interpolate scores; none splits or merges sampling cells'],
  ['VEGAS, MISER, Foam (adaptive Monte Carlo)', 'Cell probability ∝ area × density is standard there (our rule); MISER and Foam split along a data-chosen axis (our notebook 12)'],
  ['Trynda et al. 2025, h-adaptive PINN collocation', '**Closest prior art**: residual-driven mesh refinement for PINNs. Read in full (19 Oct): refine-only FEM guiding mesh, no merging, no DREIS probing or tempered weights; our novelty claim stands']], [1.6, 3.4]);
P('**Novelty, to our knowledge:** a split/merge grid inside a DREIS-style sampler, the evidence that area weighting is necessary there, and robustness to the starting grid; residual-driven refinement itself is not new.');
TBL(['Question', 'Short answer'], [
  ['1. How were hyperparameters chosen, with proof?', `Paper values cited by page and table (Table 1 and caption, p. 5; Eqs. 3, 6). α = 1, τ = 1 tuned once on a held-out seed by the PDE residual, never the reference solution (other choices 1.5–2.5× worse); smooth learning-rate decay because step decay let the error swing 13×. Our method’s settings: ablation (Section 6.3). **Swept in notebook 15:** κ, η insensitive; β_E/β_p moderate (need fresh seeds); the loss settings matter most: batch 4,096 ${sv('H_B4096')} better, IC/BC weight 0.3 ${sv('H_w0.3')}; shared by all methods, so comparisons stay fair; defaults unchanged`],
  ['2. Papers related to DREIS and our approach', 'Table above'],
  ['3. Machine dependency', `All ${M.n_v2} final-protocol runs on Tesla T4; same setup and seed are bit-identical, including across Kaggle sessions (logs identical up to the first split, 4 seeds checked). Other hardware or thread counts change the last bits (1e-7 over 400 steps), which can grow to seed-sized differences over a run, hence all claims use 5–15 paired seeds. **Notebook 16:** ${H16.n_ident}/${H16.n} reruns on another T4, 18 days later with newer code, bit-identical to the originals in every logged value; rescue reproduces (${rw(H16.hw3)}). A different GPU type (P100) is still untested`],
  ['4. Inverse problems', `**Tested (Section 6.6):** applies unchanged; DREIS vs uniform ${f2(J14.I1_I0.u.ratio)}×, coarse-grid rescue ${f2(J14.I3q_I1q.u.ratio)}×, parity with the paper grid at about half the cells, 5/5 seeds each. With L-BFGS finishing (notebook 14b) ν is identified to about 0.5% by every method, but the samplers then end level: the benefit is faster training, not a better final answer`],
  ['5. Other PDEs', `All 6 paper settings tested. Ours helps where resolution matters: Burgers ${rw(Q5.burgers.C3q_C1q)} and Schrödinger ${rw(Q5.schrodinger.C3q_C1q)} from 4× coarser; neutral on Allen–Cahn, VCMS and KdV (notebook 13b, 4× coarser: ${rw(KP.C3q_C1q)}; KdV is not grid-sensitive, fixed 63 cells vs paper grid ${rw(KP.E1_C1q)}, so nothing to rescue). Ours helps exactly where resolution matters`],
  ['6. Merging of cells', `Works from a too-fine start: equal error with 42% (Burgers) and ${Math.round(100 * (1 - NB.F3m.leaves / NB.F3.leaves))}% (Schrödinger) fewer cells, mostly right after warm-up; can never fire from a coarse start (refined cells stay hard). It saves cells, not error; combined with direction-adaptive splitting ${f2(N13.merge.D3m.ratio)}× more accurate with ${f2(N13.merge.D3m.cells / N13.merge.F3m.cells)}× the cells`]], [1.3, 4]);

// ============================================================ 9 FUTURE
H1('9. Future Options and Scope', false);
TBL(['Option', 'What it would show', 'Effort', 'Priority'], [
  ['**A. Grid-sensitivity study**', `**Done** (Section 6.1): Burgers: coarse-grid protection confirmed, 10% rule narrowly missed; Schrödinger: fixed DREIS barely grid-sensitive`, '—', 'Done'],
  ['**H. Direction-adaptive splitting**', '**Done** (Section 6.4): half the added cells at equal accuracy from coarse starts; not adopted (one rule could not be passed)', '—', 'Done'],
  ['**I. Related-work study**', '**Done** (Section 8); Trynda et al., GRAR and ASRR read in full (19 Oct); novelty claim stands', '—', 'Done'],
  ['**J. Notebook 13**', '**Done** (Section 6.5): ~10% gain at equal cells confirmed on fresh seeds; merging + direction rule works', '—', 'Done'],
  ['**K. Inverse problems (notebook 14)**', '**Done** (Section 6.6): all advantages carry over to Adam training; ν identified after L-BFGS (Option M)', '—', 'Done'],
  ['**L. KdV from 4× coarser (notebook 13b)**', '**Done:** KdV is not grid-sensitive (fixed 63 cells within 12% of the paper grid); ours no gain, no harm (0.996×); our prediction was wrong', '—', 'Done'],
  ['**M. L-BFGS polishing (notebook 14b)**', '**Done** (Section 6.6): ν identified to ~0.5%; the samplers’ head start does not survive polishing', '—', 'Done'],
  ['**N. Sensitivity sweep (notebook 15)**', `**Done:** sampler settings robust; batch 4,096 ${sv('H_B4096')}, IC/BC 0.3 ${sv('H_w0.3')}; 4 “better” variants need fresh seeds; our prediction was wrong`, '—', 'Done'],
  ['**O. Reproducibility (notebook 16)**', `**Done on T4:** ${H16.n_ident}/${H16.n} bit-identical reruns; a P100 run (different GPU type) is optional`, '~1.5 h GPU', 'Low'],
  ['**P. Fresh-seed check of notebook 15**', 'Rerun C1q/C3q/D3q with batch 4,096 (± IC/BC 3, β_E 0.95) on new seeds: do the conclusions keep their size?', '~2–3 h GPU', 'Medium'],
  ['**B. Sharper problems**', 'Burgers with 4× smaller viscosity (exact Cole–Hopf reference): a regime where resolution should matter and an accuracy gain may appear', '~1 day + 3–4 h GPU', 'High'],
  ['**C. Higher dimensions**', '2D space + time: fixed grids grow as n³, so adaptive grids should pay off most; the paper lists this as future work', 'New PDE module, 5–10 h GPU', 'Medium'],
  ['**D. Adaptive concentration**', 'Adjust α and τ during training; τ was the single most influential setting in our tuning', '~1 day + runs', 'Medium'],
  ['**E. Time-causal DREIS**', 'Paper’s second future-work item; could fix Allen–Cahn, where DREIS is weaker than uniform', 'Several days', 'Medium'],
  ['**F. Wider baselines**', 'Add RAD and ASM II for a complete comparison with the paper’s Table 2', '1–2 days + runs', 'Low–medium'],
  ['**G. Contact the authors**', 'Obtain unreported settings and VCMS definition to compare absolute numbers', 'Email', 'Now']], [1.3, 3, 1, 0.7]);
H2('Proposed scope for the next phase');
N(['Email the authors (Option G) now; the related-work reading is complete.',
  'All registered experiments are done (notebooks 15–16 were the last). Optional: the fresh-seed check of notebook 15 (Option P, ~2–3 h) and a P100 run (Option O, ~1.5 h), each with rules fixed before running.',
  'If quota allows, run the sharper Burgers test (Option B), where resolution may finally matter.',
  'Write up: reproduction study + measure-consistent dynamic grid + coarse-grid protection + ablation + direction-adaptive splitting + documented negative results (suitable for a workshop or reproducibility track).']);
box('Even if Option B shows no further gain, the project already delivers a careful open reproduction of DREIS, a mathematically consistent dynamic-grid extension whose consistency is shown to be essential by ablation, a replicated practical benefit (protection against a too-coarse grid), and one confirmed accuracy gain: about 10% on Burgers at the same cell count from direction-adaptive splitting.', C.blue, 'Expected outcome.');

// ============================================================ BUILD
const numbering = { config: [{ reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 500, hanging: 260 } } } }] },
  ...numRefs.map(r => ({ reference: r, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 500, hanging: 300 } } } }] }))] };
const doc = new Document({ creator: 'DREIS project', title: 'Implementation of DREIS-PINN and Our Dynamic-Grid Solution',
  styles: { default: { document: { run: { font: FONT, size: 19 } } },
    paragraphStyles: [
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { size: 28, bold: true, color: C.accent, font: FONT }, paragraph: { spacing: { before: 160, after: 110 }, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { size: 22, bold: true, color: C.accent, font: FONT }, paragraph: { spacing: { before: 160, after: 70 }, outlineLevel: 1, keepNext: true } }] },
  numbering,
  sections: [{ properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1150, bottom: 1100, left: 1440, right: 1440 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: 'DREIS-PINN implementation and DG-DREIS — report for review', size: 15, color: '808080' })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: ['Page ', PageNumber.CURRENT], size: 15, color: '808080' })] })] }) },
    children: body }] });
Packer.toBuffer(doc).then(b => { const out = path.join(HERE, '..', 'report_implementation_DREIS_OUR_solution.docx'); fs.writeFileSync(out, b); console.log('wrote', out, b.length); });
