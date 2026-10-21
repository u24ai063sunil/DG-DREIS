// Builds DREIS_Project_Report.docx from report_build/metrics.json and report_build/fig/*.png
const fs = require('fs');
const path = require('path');
const { Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, ShadingType, AlignmentType,
  HeadingLevel, LevelFormat, BorderStyle, Footer, Header, PageNumber } = require('docx');

const HERE = __dirname;
const M = JSON.parse(fs.readFileSync(path.join(HERE, 'metrics.json')));
const CW = 9026, FONT = 'Arial';
const C = { accent: '1F4E79', blue: 'E8F1FA', warn: 'FFF4E0', good: 'E6F4EA', head: 'D9E6F2' };

// ---------------------------------------------------------------- formatting helpers
const e2 = x => (x === null || x === undefined) ? '-' : Number(x).toExponential(2);
const f2 = x => (x === null || x === undefined) ? '-' : Number(x).toFixed(2);
const f3 = x => (x === null || x === undefined) ? '-' : Number(x).toFixed(3);
const rw = s => (s && s.ratio !== undefined) ? `${f2(s.ratio)} (${s.wins}/${s.npair})` : '-';
const ci = s => (s && s.lo !== undefined) ? `${f2(s.lo)}-${f2(s.hi)}` : '-';
const ms = s => (s && s.mean !== null) ? `${e2(s.mean)} ± ${e2(s.sd)}` : '-';
const inv = s => (s && s.ratio) ? (1 / s.ratio).toFixed(2) + '×' : '-';          // error relative to the reference
const N10 = M.nb10, N11 = M.nb11, NB = M.nb10b, NBP = M.nb10b_pairs, N12 = M.nb12, Q5 = M.q5, N13 = M.nb13, N14 = M.nb14;
const K13 = M.nb13b, KP = M.nb13b.pairs;
const S15 = M.nb15, H16 = M.nb16, HC = M.nb16cpu;
const pcd = x => (100 * x).toFixed(1) + '%';
const sv = e => `${f2(S15[e].ratio)} (${S15[e].wins}/${S15[e].npair})`;
const P13 = N13.pairs, I14 = N14.stats, J14 = N14.pairs, L14 = M.nb14b.stats, K14 = M.nb14b.pairs;
const pc2 = x => (100 * x).toFixed(2) + '%';
const ruvL = k => `${f2(K14[k].u.ratio)} (${K14[k].u.wins}/${K14[k].u.npair})`;
const rnuL = k => `${f2(K14[k].nu.ratio)} (${K14[k].nu.wins}/${K14[k].nu.npair})`;
const nuerr = e => pc(I14[e].gm_nu_err);
const ruv = k => `${f2(J14[k].u.ratio)} (${J14[k].u.wins}/${J14[k].u.npair})`;
const rnu = k => `${f2(J14[k].nu.ratio)} (${J14[k].nu.wins}/${J14[k].nu.npair})`;
const pc = x => Math.round(100 * x) + '%';
const shp = v => `${pc(v[0])} / ${pc(v[1])} / ${pc(v[2])}`;
const SPREAD_NLS = NB.C1q.gm / NB.E1.gm;
const SPREAD_FIX = N10.C1q.gm / N10.E1.gm, SPREAD_OURS = Math.max(...['C3q', 'C3', 'E3', 'F3'].map(e => N10[e].gm)) / Math.min(...['C3q', 'C3', 'E3', 'F3'].map(e => N10[e].gm));
const NAME = { allen_cahn: 'Allen–Cahn', burgers: 'Burgers', kdv: 'KdV', schrodinger: 'Schrödinger', vcms_fl: 'VCMS-FL', vcms_sd: 'VCMS-SD' };
const S6 = ['allen_cahn', 'burgers', 'kdv', 'schrodinger', 'vcms_fl', 'vcms_sd'];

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
const NOTE = (t, l = 'Note.') => box(t, C.blue, l);
const WARN = (t, l = 'Caution.') => box(t, C.warn, l);
const GOOD = (t, l = 'Result.') => box(t, C.good, l);
function FIG(file, w, cap) {
  const buf = fs.readFileSync(path.join(HERE, 'fig', file));
  const W = buf.readUInt32BE(16), Hh = buf.readUInt32BE(20);
  body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120 },
    children: [new ImageRun({ type: 'png', data: buf, transformation: { width: w, height: Math.round(w * Hh / W) } })] }));
  body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [new TextRun({ text: cap, italics: true, size: 17, color: '444444' })] }));
}
function TBL(headers, rows, fr, opts = {}) {
  const tot = fr.reduce((a, b) => a + b, 0); const widths = fr.map(f => Math.floor(CW * f / tot)); widths[widths.length - 1] += CW - widths.reduce((a, b) => a + b, 0);
  const bd = { style: BorderStyle.SINGLE, size: 4, color: 'A6A6A6' }; const borders = { top: bd, bottom: bd, left: bd, right: bd };
  const cell = (t, i, hdr, fill) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, borders, margins: { top: 50, bottom: 50, left: 80, right: 80 },
    shading: hdr ? { type: ShadingType.CLEAR, fill: C.head, color: 'auto' } : (fill ? { type: ShadingType.CLEAR, fill, color: 'auto' } : undefined),
    children: [new Paragraph({ children: runs(String(t), { size: opts.size || 17, bold: hdr ? true : undefined }) })]
  });
  body.push(new Table({ width: { size: CW, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, i, true)) }),
      ...rows.map((r, k) => new TableRow({ children: r.map((t, i) => cell(t, i, false, opts.highlight && opts.highlight(r, k) ? C.good : null)) }))] }));
  body.push(new Paragraph({ spacing: { after: 100 }, children: [] }));
}

// ================================================================ TITLE
body.push(new Paragraph({ spacing: { before: 1500, after: 200 }, alignment: AlignmentType.CENTER, children: [new TextRun({ text: 'DREIS-PINN and Dynamic Grids', bold: true, size: 52, color: C.accent })] }));
body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [new TextRun({ text: 'Project Report: Reproduction, Dynamic-Grid Extension and Experimental Findings', bold: true, size: 28 })] }));
body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 500 }, children: [new TextRun({ text: 'Complete record of the process, all observed metrics, conclusions and recommendations', size: 21, color: '444444' })] }));
TBL(['Item', 'Value'], [
  ['Date', '20 October 2026 (updated with notebooks 10–16, the related-work study and the answers to the review questions of 14 October)'],
  ['Source paper', 'Yu, Hou, He, Zhou, Feng, Lv. “DREIS-PINN: Dynamic Regional Energy-Based Importance Sampling for Physics-Informed Neural Networks” (latest-rp-2.pdf)'],
  ['Our method', 'DG-DREIS: a measure-consistent dynamic (quadtree) grid for DREIS, specified in complete_solution.docx'],
  ['Experiments', `${M.n_runs} training runs (${M.n_cpu} of them on a laptop CPU), about ${Math.round(M.run_hours)} GPU run-hours (about ${Math.round(M.run_hours / 4)} Kaggle session-hours, 4 runs in parallel on 2× Tesla T4)`],
  ['Code', '`dreis_lab` Python package (version 0.12.0), 85 automated tests, Kaggle notebooks 00–16 plus 10b, 13b and 14b (all run)'],
  ['Data', 'All runs: results/v2_all (protocol v2), results/P3 and results/P3b (earlier protocol)']], [1, 3.2]);

// ================================================================ EXECUTIVE SUMMARY (pages 1-3)
H1('Summary at a Glance');
P('This report records everything done in the project: reading and analysing the DREIS paper, designing a dynamic-grid extension, building and testing the code, reproducing the paper on Kaggle GPUs, and testing our extension in nineteen rounds of experiments, including a grid-sensitivity study, an ablation study, a direction-adaptive split rule and its fresh-seed confirmation, a KdV coarse-start test, an inverse problem with an L-BFGS finishing stage, a sensitivity sweep of the untuned settings and a reproducibility check, as requested in the faculty review, and a study of related work. These first pages summarise the whole story; the later sections give the full process, every metric and the reasoning behind each decision.');
H2('What we set out to do');
N(['**Reproduce DREIS**, a sampler that trains physics-informed neural networks (PINNs) by focusing training points on difficult regions of a fixed grid.',
  '**Remove its stated limitation**, the fixed grid, with a dynamic grid that refines difficult regions (our method, DG-DREIS).',
  '**Test fairly** whether the dynamic grid performs better, using the same budget, multiple random seeds and decision rules fixed before each experiment.']);
H2('What we found');
TBL(['Question', 'Answer', 'Key evidence'], [
  ['Does DREIS beat uniform sampling?', '**Yes, strongly on Burgers**; on 4 of 6 benchmarks overall', `Burgers: ${f2(M.E1_vs_E0_burgers.ratio)}× better, all ${M.E1_vs_E0_burgers.npair}/${M.E1_vs_E0_burgers.npair} seeds`],
  ['Did we reproduce the paper’s numbers?', '**Mechanism yes, absolute numbers no**', 'Energy fields match the paper’s Figs. 6–7; errors are 1.8–12× higher on 5/6 benchmarks because the paper does not report most settings'],
  ['Is our dynamic grid more accurate than DREIS?', '**No.** Equal or slightly worse', `Burgers, 10 seeds: from the paper grid ${f2(N10.E3.ratio)} (CI ${ci(N10.E3)}); from 6×6 ${f2(M.nb09.C3q.ratio)} (CI ${ci(M.nb09.C3q)}); no variant passed the pre-registered rule`],
  ['What does our dynamic grid reliably do?', '**Protects DREIS against a too-coarse grid**', `From a 36-cell start it comes within 1% of the paper’s tuned 625-cell grid; beats fixed DREIS on the same coarse grid by ${f2(M.C3q_vs_C1q_all.ratio)}× on ${M.C3q_vs_C1q_all.wins}/${M.C3q_vs_C1q_all.npair} seeds`],
  ['How sensitive is fixed DREIS to the grid?', '**Very, on the coarse side.** Ours much less', `Burgers, 10 seeds, five grids: fixed DREIS’s error reaches ${f2(SPREAD_FIX)}× the best grid; ours at most ${inv(N10.C3)} from any start. Our pre-registered “within 10% from every start” rule narrowly failed (12×12 start: ratio ${f3(N10.C3.ratio)}). On Schrödinger fixed DREIS is barely grid-sensitive (${f2(SPREAD_NLS)}×)`],
  ['Does a too-fine grid hurt? (review question)', '**Only mildly**', `Fixed 50×50 / 100×100: ${inv(N10.E4)} / ${inv(N10.F1)} the paper grid’s error (not significant); ours from 50×50 ties fixed 50×50; merging used 42% fewer cells at equal accuracy`],
  ['Which parts of our method matter? (ablation)', '**Area weighting and split direction**', `Paper formulas on a dynamic grid: ${inv(N11.A_lit)} our error, worse than no refinement; splitting only along t loses the whole gain; 2 children along x match 4 children with ${Math.round(N11.C3q.leaves / N11.A_b2x.leaves * 10) / 10}× fewer cells`],
  ['Does choosing the split direction per cell help? (notebooks 12–13)', '**Yes on Burgers: ~10% lower error at the same cell count, confirmed on fresh seeds.** Neutral on Schrödinger; not the default', `Burgers, paper-grid start, equal cell budget: fresh seeds ${rw(P13.D3_E3.fresh)}, pooled ${rw(P13.D3_E3.pooled)}. From 6×6: pooled ${rw(P13.D3q_C3q.pooled)} with about half the added cells (fresh seeds ${f3(P13.D3q_C3q.fresh.ratio)}, just below the 1.05 bar). Schrödinger ${f2(N12.schrodinger.pairs.D3q_C3q.ratio)}× (Sections 3.13–3.14)`],
  ['Does the method work for inverse problems? (notebooks 14, 14b)', '**It transfers and speeds up training, but gives no final advantage once L-BFGS finishes the run.** ν identified to about 0.5% by every method', `Inverse Burgers, 5 seeds, Adam phase: DREIS vs uniform ${f2(J14.I1_I0.u.ratio)}× (u) / ${f2(J14.I1_I0.nu.ratio)}× (ν); ours vs fixed 6×6 ${f2(J14.I3q_I1q.u.ratio)}× / ${f2(J14.I3q_I1q.nu.ratio)}×. After L-BFGS: ν error ${pc2(L14.ID3qL.gm_nu_err)}–${pc2(L14.I1qL.gm_nu_err)} for all methods, u L2RE ≈ ${e2(L14.I3qL.gm_u)}; uniform slightly better than DREIS (${ruvL('I1L_I0L')} on u); ours equals the paper grid with about half the cells (Sections 3.15–3.16)`],
  ['Does it help on other PDEs? (notebook 13b and earlier)', '**Only where grid resolution matters**', `Coarse-start rescue on Burgers (${rw(M.C3q_vs_C1q_all)}) and Schrödinger (${rw(NBP.C3q_C1q)}); neutral on KdV, where even a fixed 63-cell grid is within ${Math.round(100 * (KP.E1_C1q.ratio - 1))}% of the 1,080-cell paper grid (ours vs fixed 9×7: ${rw(KP.C3q_C1q)}), and on Allen–Cahn and VCMS (Sections 3.17, 8 Q5)`],
  ['Are the untuned settings safe? (notebook 15)', '**The sampler settings are; the loss settings matter most**', `κ and η insensitive; β_E / β_p moderate (${sv('H_bE0.95')}, ${sv('H_bp0.8')}; need fresh seeds). Batch 4,096 instead of 2,048: ${sv('H_B4096')} better at +${Math.round(100 * (S15.H_B4096.wall / M.nb15_base.wall - 1))}% wall time; IC/BC weight 0.3: ${sv('H_w0.3')}. Shared by every method, so comparisons stay fair (Section 3.18)`],
  ['Are the results reproducible? (notebook 16)', '**Exactly on the same GPU type; conclusions unchanged on a CPU**', `${H16.n_ident}/${H16.n} reruns on another Kaggle T4, 18 days later with newer code, are bit-identical to the originals in every logged evaluation; the coarse-start rescue reproduces (${rw(H16.hw3)}). On different hardware (laptop CPU; Kaggle offered no P100) single runs differ like seeds (median ${pcd(HC.med)}), but the rescue holds (${rw(HC.hw3)}) (Section 3.19)`],
  ['Is the idea new? (related work)', '**Partly**', 'Residual-driven mesh refinement for PINNs exists (Trynda et al. 2025, read in full: FEM-style refine-only mesh, no merging, no DREIS probing or tempered weights); area-consistent cells are standard in adaptive Monte Carlo. New, to our knowledge: the DREIS-specific split/merge grid and the evidence that area weighting is necessary'],
  ['Did any improvement idea work?', '**One: direction-adaptive splitting** (Burgers)', 'Above. Earlier ideas failed: full probe coverage 1.04×, coverage+dynamic 1.09× (4/10 seeds); probe reuse 3–7× worse']], [1.3, 1.4, 2.6]);
H2('Headline numbers');
B([`**Paper reproduction (Burgers, our protocol):** Uniform ${e2(M.v2base.burgers.E0_ms.mean)}, DREIS ${e2(M.E1_vs_E0_burgers.mean)} (relative L2 error, same 5 seeds). Paper: 4.44e-3 and 1.24e-3. Gain over Uniform ${f2(M.E1_vs_E0_burgers.ratio)}× (paper 3.59×).`,
  `**Our method vs DREIS, from the paper grid:** equal or slightly worse (Burgers ${rw(N10.E3)} over 10 seeds, CI ${ci(N10.E3)}; VCMS-SD ${rw(M.ms05.vcms_sd.E3.l2re_med)} over 5 seeds).`,
  `**Our method from a 4× coarser start (Burgers, 10 seeds):** L2RE ${e2(M.nb09.C3q.mean)} vs paper grid ${e2(M.nb09.E1.mean)} with about ${Math.round(M.nb09.C3q.leaves)} instead of 625 cells; fixed DREIS on the same 36-cell grid: ${e2(M.nb09.C1q.mean)}.`,
  `**Grid sensitivity (Burgers, 10 seeds):** error relative to the paper grid for fixed DREIS / ours: 6×6 ${inv(N10.C1q)} / ${inv(N10.C3q)}, 12×12 ${inv(N10.C1)} / ${inv(N10.C3)}, 50×50 ${inv(N10.E4)} / ${inv(N10.F3)}, 100×100 ${inv(N10.F1)} / –.`,
  `**Ablation (Burgers from 6×6, new seeds 2010–2014):** paper formulas ${f2(N11.A_lit.ratio)}× of ours, 2 children along t ${f2(N11.A_b2t.ratio)}×, along x ${f2(N11.A_b2x.ratio)}× with ${Math.round(N11.A_b2x.leaves)} instead of ${Math.round(N11.C3q.leaves)} cells, 9 children ${f2(N11.A_b9.ratio)}×.`,
  `**Direction-adaptive splitting (notebook 12, from 6×6):** Burgers ${rw(N12.burgers.pairs.D3q_C3q)} vs the quadtree with ${Math.round(N12.burgers.added.D3q)} instead of ${Math.round(N12.burgers.added.C3q)} added cells; Schrödinger ${rw(N12.schrodinger.pairs.D3q_C3q)} with ${Math.round(N12.schrodinger.added.D3q)} instead of ${Math.round(N12.schrodinger.added.C3q)}.`,
  `**Direction-adaptive splitting on fresh seeds (notebook 13, Burgers):** same cell count, paper-grid start ${rw(P13.D3_E3.fresh)} (pooled ${rw(P13.D3_E3.pooled)}); from 6×6 ${rw(P13.D3q_C3q.fresh)} (pooled ${rw(P13.D3q_C3q.pooled)}).`,
  `**Inverse Burgers (notebook 14, ν unknown, Adam only):** u error uniform ${e2(I14.I0.gm_u)}, fixed DREIS ${e2(I14.I1.gm_u)}, fixed 6×6 ${e2(I14.I1q.gm_u)}, ours from 6×6 ${e2(I14.I3q.gm_u)}; ν error ${nuerr('I0')} / ${nuerr('I1')} / ${nuerr('I1q')} / ${nuerr('I3q')} (still decreasing at the end of training).`,
  `**After L-BFGS polishing (notebook 14b):** u error ${e2(L14.I0L.gm_u)} / ${e2(L14.I1L.gm_u)} / ${e2(L14.I1qL.gm_u)} / ${e2(L14.I3qL.gm_u)} and ν error ${pc2(L14.I0L.gm_nu_err)} / ${pc2(L14.I1L.gm_nu_err)} / ${pc2(L14.I1qL.gm_nu_err)} / ${pc2(L14.I3qL.gm_nu_err)} (same order of methods): ν identified, the u error better than any forward result, and the samplers no longer differ.`,
  `**KdV from a 4× coarser grid (notebook 13b, 5 seeds):** fixed 9×7 ${e2(K13.gm.C1q)}, ours ${e2(K13.gm.C3q)} (${Math.round(K13.cells.C3q)} cells), direction-adaptive ${e2(K13.gm.D3q)} (${Math.round(K13.cells.D3q)} cells); paper grid ${e2(K13.gm.E1)} (3 seeds, 1,080 cells). KdV is not grid-sensitive at this scale, so there was nothing to rescue.`,
  `**Sensitivity of the untuned settings (notebook 15, C3q, Burgers, seeds 2010–2014):** batch 1,024 / 4,096 ${sv('H_B1024')} / ${sv('H_B4096')}; IC/BC weight 0.3 / 3 ${sv('H_w0.3')} / ${sv('H_w3')}; β_E 0.8 / 0.95 ${sv('H_bE0.8')} / ${sv('H_bE0.95')}; β_p 0.8 / 0.95 ${sv('H_bp0.8')} / ${sv('H_bp0.95')}; κ 0.5 / 2 ${sv('H_kap0.5')} / ${sv('H_kap2')}; η 0.02 / 0.1 ${sv('H_eta0.02')} / ${sv('H_eta0.1')} (ratio > 1 = variant better).`,
  `**Reproducibility (notebook 16):** ${H16.n_ident}/${H16.n} reruns of C1q/C3q (seeds 2000–2004) on another Kaggle T4 are bit-identical to the originals, all 80 logged evaluations per run included. On a laptop CPU the runs differ like different seeds (median ${pcd(HC.med)}, max ${pcd(HC.max)}), and the rescue still holds (${rw(HC.hw3)} vs ${rw(HC.t4)} on T4).`,
  '**Seed noise is large:** fixed DREIS on Burgers varies 2.8× between seeds. Two apparent wins (1.19× and 1.26×) disappeared on fresh seeds; both were caught by our confirmation runs.']);
FIG('gridsens.png', 560, 'Figure 1. Burgers accuracy versus grid choice (10 seeds). Fixed DREIS degrades on coarse grids; our dynamic grid stays close to the paper grid from every start, though not always within 10%. Too-fine grids cost little for either method.');
H2('Conclusion in one paragraph');
P(`The dynamic grid is a sound, fully tested extension of DREIS, but on these benchmarks it does **not** make DREIS more accurate: grid resolution is not what limits DREIS at the paper’s grid (2× and 4× finer fixed grids did not help). What it does reliably is **protect DREIS against an under-resolved grid**: from a 36-cell start it comes within 1% of the hand-tuned 625-cell grid, where fixed DREIS has ${inv(N10.C1q)} the error. From every starting grid tested its error stays within ${inv(N10.C3)} of the tuned grid (fixed DREIS: up to ${f2(SPREAD_FIX)}×). Our pre-registered bar of 10% was missed by a hair at one start, so we claim protection against coarse grids rather than full grid-independence. The ablation shows why it works: the gain depends on the measure-consistent (area-weighted) formulas, since transplanting the paper’s per-region formulas makes the dynamic grid worse than no refinement at all, and on refining in the right direction. Choosing the direction per cell then gave the one confirmed accuracy gain: about 10% on Burgers at the same cell count, on fresh seeds. On an inverse problem (unknown viscosity) every advantage carries over to the Adam phase with the same ordering; finishing the runs with L-BFGS identifies ν to about 0.5% with every sampler, after which the samplers no longer differ, so the benefit there is faster training, not a better final answer.`);
H2('Recommendations (details in Section 7)');
N(['**Novelty:** Trynda et al. (2025), the closest prior art, has now been read in full (19 Oct, with GRAR-PINN and ASRR-PINN); the three-point novelty claim stands, worded “to our knowledge”.',
  '**All registered experiments are done** (notebooks 15 and 16 were the last). Optional follow-ups: a fresh-seed check of the larger batch and the β settings on the main comparisons, a run on a second GPU type, and new PDEs with sharp local features (Section 7).',
  '**Inverse problems:** finish with L-BFGS (notebook 14b identified ν to about 0.5%); expect the sampler to speed up the Adam phase, not to improve the final answer.',
  '**Contact the DREIS authors** for their unreported settings, and **write up** the reproduction, the measure-consistent extension, the coarse-grid result, the ablation and the documented negative results.']);
H2('How this document is organised');
TBL(['Section', 'Content'], [['1', 'Background: the DREIS paper, our extension, related work'], ['2', 'Methods: code, tests, Kaggle workflow, protocol, decision rules'],
  ['3', 'Phase-by-phase record of all nineteen experiment rounds with every metric (3.11 grid sensitivity, 3.12 ablation, 3.13–3.14 direction-adaptive splitting, 3.15–3.16 inverse problem, 3.17 KdV coarse start, 3.18 sensitivity sweep, 3.19 reproducibility)'], ['4', 'Consolidated results and figures'],
  ['5', 'Lessons and corrections (including retracted claims)'], ['6', 'Limitations'], ['7', 'Recommendations'], ['8', 'Answers to the review questions of 14 October'],
  ['App.', 'Glossary of experiment IDs, settings, compute, file locations']], [0.5, 4]);

// ================================================================ 1 BACKGROUND
H1('1. Background');
H2('1.1 The DREIS paper');
P('A physics-informed neural network learns a PDE solution by minimising the PDE residual at sampled collocation points. Where those points are sampled matters a lot. **DREIS** divides the space-time domain into a fixed grid of regions and gives each region an "energy", a smoothed measure of how badly the network fits there. Each step it:');
N(['probes a few regions (B_R = 200 regions, B_P = 1,500 points) instead of recomputing residuals everywhere;',
  'updates region energies, letting un-probed regions borrow from their neighbours;',
  'converts energies into sampling probabilities (with smoothing and an exploration floor);',
  'samples training points from those probabilities and corrects the bias with importance weights.']);
P('The paper reports the lowest error on 5 of 6 benchmark settings (Allen–Cahn, Burgers, KdV, Schrödinger and two VCMS moving-source settings), and names the **fixed grid** as its main limitation.');
H2('1.2 Our extension: DG-DREIS');
P('Our idea: let the grid itself adapt, splitting difficult regions into four children (a quadtree), so the energy map becomes finer exactly where it is needed. While designing it we found that simply transplanting the paper’s formulas onto unequal cells is wrong: every DREIS quantity is per-region, so splitting a cell would multiply its sampling share by up to 4× per level, regardless of its difficulty. Our **measure-consistent** version weights everything by cell area and shared-edge length, and reduces exactly to the paper’s method on a uniform grid (verified by test T1). The full specification is in `complete_solution.docx`.');
TBL(['Component', 'Paper (fixed DREIS)', 'Ours (DG-DREIS)'], [
  ['Grid', 'Fixed, hand-chosen per PDE', 'Quadtree: split persistently hot cells (depth and cell-count limits)'],
  ['Mass per region', 'Equal per region (1/R)', 'Proportional to cell area'],
  ['Neighbour averaging', 'Plain mean', 'Weighted by shared-edge length'],
  ['Child cells', '—', 'Inherit energy, 1/4 of the parent’s probability'],
  ['Everything else', 'Probing, energy update, importance weights', 'Unchanged']], [1, 1.6, 2]);
H2('1.3 Related work');
P('Requested in the faculty review. The full study (48 references, each checked against its DOI or arXiv record) is in `docs/RELATED_WORK.md`; this is a summary.');
TBL(['Area', 'Methods', 'Relation to DG-DREIS'], [
  ['DREIS itself', 'Yu et al. (no public arXiv or DOI)', 'Lists “an adaptive grid that refines high-energy regions” as future work (p. 11). Its region probability has no area factor; on a refined grid that is exactly our A_lit variant (0.47× in the ablation)'],
  ['DREIS’s baselines', 'RAD (Wu et al. 2023), R3 (Daw et al. 2023), ASM II (Mao & Meng 2023), DMIS (Yang, Qiu & Fu, AAAI 2023)', 'ASM II uses fixed uniform subdomains to decide where to add points; DMIS uses an adaptive Delaunay mesh only to interpolate scores. Neither has split/merge cells as a sampling distribution'],
  ['Adaptive Monte Carlo', 'VEGAS (Lepage 1978), MISER (Press & Farrar 1990), Foam (Jadach 2003)', 'Cell probability ∝ volume × density (Foam, VEGAS) is our area-weighting rule; MISER and Foam split in two along a data-chosen axis, the model for direction-adaptive splitting'],
  ['Adaptive mesh refinement', 'Berger–Oliger 1984, Berger–Colella 1989; anisotropic refinement', 'Quadtree refinement with complete-family coarsening, as in our merge rule'],
  ['Closest prior art', 'Trynda et al., “An h-adaptive collocation method for PINNs”, J. Comput. Sci. 91 (2025) 102684', 'Residual-driven FEM-style mesh refinement for PINN collocation. **Read in full (19 Oct):** a nested h-FEM guiding mesh, refined where mean residual / element size exceeds a tolerance, never coarsened; collocation points by roulette over elements; no DREIS-style probed energy, neighbour propagation, tempered weights or area-weighted region probabilities'],
  ['Inverse problems', 'Mao & Meng 2023 (inverse Burgers), FI-PINNs, VW-PINNs', 'Residual-driven sampling already used for inverse problems; volume weighting reported to help there too']], [1, 1.7, 2.6], { size: 16 });
NOTE('Refining cells where the residual is high is not new, and neither is area-consistent sampling. What DG-DREIS adds, **to our knowledge**: (1) a split/merge grid inside a DREIS-style regional sampler (probed energy, neighbour propagation, tempered weights); (2) the evidence that area weighting is **necessary** there; (3) results framed as robustness to the starting grid, plus direction-adaptive splitting as a confirmed improvement on Burgers. After reading Trynda et al. in full (and GRAR-PINN, ASRR-PINN) on 19 October, this three-point claim stands.', 'Novelty position.');

// ================================================================ 2 METHODS
H1('2. Methods and Infrastructure');
H2('2.1 Code and tests');
B(['`dreis_lab` package: 5 PDEs (6 settings + one alternative Allen–Cahn form), reference solvers, model, grid/quadtree, samplers, trainer with checkpoint/resume, metrics, experiment registry, multi-GPU runner, analysis.',
  '**85 automated tests**, including: exact reduction to the paper’s equations (T1, against an independent loop implementation), mass conservation on split (T2), predicted amplification of the naive version (T3), chi-square test of the sampler, resume giving bit-identical results (T13), merge exactly inverting split (T15), a pre-split start merging back to the paper grid (T20), and 2×1, 1×2 and 3×3 splits tiling the parent and conserving mass (T22–T23), and the direction-adaptive split rule choosing the right direction on synthetic residual fields (T25–T29), the inverse problem resuming exactly (T31), and L-BFGS polishing drawing its points from the source run’s distribution and being deterministic (T35–T36).',
  'Reference data: Raissi et al. datasets for Burgers, KdV, Schrödinger and Allen–Cahn (standard form). VCMS (both settings) and the paper’s Allen–Cahn form were generated with our own solvers; grid-convergence errors 1.3e-6, 7.1e-7 and 4.8e-12.']);
H2('2.2 Kaggle workflow');
P('The laptop has no GPU, so code was written and tested locally (CPU) and run on Kaggle (2× Tesla T4). Each notebook is a thin driver that imports the package from a Kaggle Dataset, runs 4 trainings in parallel, resumes automatically after interruptions, checks the code version in its first cell, and prints a REPORT block plus a downloadable results zip.');
TBL(['Measured on a Tesla T4 (P1 benchmark)', 'Uniform', 'Fixed DREIS (K=1)', 'Ours'], [
  ['Milliseconds per training step', '12–23', '17–30', '17–30'], ['Overhead vs Uniform', '—', '≈ 40% (probing every step)', 'same as DREIS']], [2, 1, 1.4, 1]);
H2('2.3 Training protocol (final, "v2")');
B(['tanh MLP 4×128, Adam, learning rate 1e-3 decaying smoothly to 1e-5; 40k (Burgers), 60k, or 100k (KdV) iterations; batch 2,048; candidate pool 131,072 points.',
  'DREIS values from the paper: B_R = 200, B_P = 1,500, ξ = 0.3, K = 1, per-PDE grid, γ and λ_c. Values the paper does not report were chosen by us and tuned once (Section 3.3): α = 1, τ = 1, β_E = β_p = 0.9, η = 0.05, κ = 1.',
  '**Main metric:** relative L2 error (L2RE), taken as the median over the last 20% of training (robust to end-of-training fluctuations). MAE and max error are also reported.']);
H2('2.4 Fairness and decision rules');
B(['All methods share the same pool, network, optimiser, budget and seeds (paired comparisons).',
  'Tuning used a separate seed (1999) and the held-out PDE residual, never the reference solution.',
  '**Pre-registered rules:** before each experiment the metric and the threshold were written into the code. An improvement claim needs a ratio above 1.10 **and** wins on at least 4 of 5 (or 8 of 10) seeds.',
  'Any apparent win was **re-tested on fresh seeds** before being trusted.']);

// ================================================================ 3 PHASES
H1('3. Phase-by-Phase Record');
TBL(['Phase', 'Notebook', 'Purpose', 'Runs', 'Outcome'], [
  ['P0–P2', 'local', 'Build code, tests, reference data', '—', '55 tests pass; references converged'],
  ['P1', '00_setup', 'GPU benchmark', 'bench', 'T4 speeds; 2 workers/GPU'],
  ['P3', '02_baseline', 'Reproduce paper (first defaults)', '18', 'Training not converged; final values noisy'],
  ['P3b', '03_tune', 'Fix protocol, tune α/τ', '14', 'τ = 1 wins; α = 1, τ = 1 frozen'],
  ['v2 + P4', '04_main', 'Baseline rerun + first test of ours', '26', 'DREIS gains on 4/6; ours ≈ DREIS'],
  ['P4 multi-seed', '05_multiseed', '5 seeds, core comparison', '40', 'Nothing passes; seed-2000 win retracted'],
  ['Option 1', '06_option1', 'Coarse start + concentration control', '30', 'Coarse-start rescue on Burgers'],
  ['Coarse-all', '07_coarse_all', 'Other PDEs + 4× coarser Burgers', '46', 'Burgers 4×: 1.78× vs coarse; 1.19× vs paper grid (later not confirmed)'],
  ['Confirm', '08_confirm', 'Fresh seeds, mechanism, Schrödinger', '31', '1.19× not confirmed (0.82)'],
  ['Improve', '09_improve', 'Coverage, probe reuse', '45', 'No improvement; reuse harmful'],
  ['Grid sensitivity', '10_grid_sensitivity', 'Burgers 6×6 to 100×100, fixed vs ours, merging', '45', `Fixed up to ${f2(SPREAD_FIX)}× worse, ours up to ${inv(N10.C3)}; 10% rule missed at 12×12`],
  ['Grid sensitivity (Schrödinger)', '10b_grid_schrodinger', 'Same study, 6×5 to 50×40, 5 seeds', '30', `Fixed DREIS barely grid-sensitive (${f2(SPREAD_NLS)}×); ours within 5% of the paper grid from every start`],
  ['Ablation', '11_ablation', '15 one-change variants of ours from 6×6', '85', 'Area weighting and split direction matter; most details do not'],
  ['Direction', '12_direction_adaptive', 'Per-cell split direction (x, t or both), Burgers + Schrödinger', '30', 'About half the added cells at equal accuracy; not adopted (one rule could not be passed)']], [0.9, 1.1, 1.8, 0.5, 2.2]);

H2('3.1 P0–P2: building and verifying the code');
P('The package and tests were written and run locally. Reference solutions for VCMS and the paper’s Allen–Cahn form were generated locally and passed their convergence checks, so P2 never needed Kaggle. A CPU sanity run confirmed that training learns (Burgers L2RE falling from 0.47 to 0.24 in 3,000 steps).');
H2('3.2 P3: first reproduction attempt (protocol v1)');
P('E0 (Uniform), E1 (DREIS, K=1) and E12a (DREIS, K=20) on all six settings with our first guesses for the unreported values. The error was still swinging up to 10× near the end of training because the learning rate decayed too slowly, so final values were unreliable.');
TBL(['Setting', 'Uniform final', 'Uniform median', 'DREIS final', 'DREIS median', 'Gain (median)'],
  S6.map(s => { const d = M.p3v1[s]; return [NAME[s], e2(d.E0.final), e2(d.E0.med), e2(d.E1.final), e2(d.E1.med), f2(d.E0.med / d.E1.med)]; }), [1.2, 1, 1, 1, 1, 0.9]);
WARN('An apparent 3.5× DREIS gain on Allen–Cahn came from Uniform spiking at the very last evaluation; on medians DREIS was about 2× worse. This led to the robust median metric used from then on.', 'Lesson.');
H2('3.3 P3b: protocol fix and tuning');
P('The learning rate was made to decay to 1% by the end (late-training spread fell from up to 10× to 1.2–2×). Then α ∈ {1,2,3} × τ ∈ {0.5,1.0} were tuned on seed 1999 by held-out residual.');
TBL(['Config', 'Burgers held-out residual', 'Burgers L2RE', 'VCMS-SD held-out residual', 'VCMS-SD L2RE'],
  Object.keys(M.p3b).map(k => [k.replace('T_', ''), e2(M.p3b[k].burgers.val), e2(M.p3b[k].burgers.l2), e2(M.p3b[k].vcms_sd.val), e2(M.p3b[k].vcms_sd.l2)]),
  [1.1, 1.3, 1, 1.3, 1], { highlight: r => r[0] === 'a1_t1.0' });
GOOD('τ = 1.0 (full importance correction) won at every α. α = 1, τ = 1 was selected by the pre-agreed rule and frozen for all later runs. (α = 2 looked better on Burgers by L2RE, but choosing it would have meant tuning on the reference solution.)', 'Decision.');
H2('3.4 v2 baseline: the paper’s method under the final protocol');
TBL(['Setting', 'Uniform (ours)', 'DREIS (ours)', 'Gain ours', 'Uniform (paper)', 'DREIS (paper)', 'Gain paper'],
  S6.map(s => { const d = M.v2base[s]; return [NAME[s], e2(d.E0.med), e2(d.E1.med), f2(d.E0.med / d.E1.med), e2(d.paper_u[0]), e2(d.paper_d[0]), f2(d.paper_u[0] / d.paper_d[0])]; }),
  [1.1, 1, 1, 0.8, 1, 1, 0.8]);
P('Single seed (2000), median L2RE. DREIS beats Uniform on 4 of 6 settings; the Burgers gain (2.9×; 3.1× over 5 seeds) is close to the paper’s 3.6×. Absolute errors are higher than the paper’s except on KdV, where they are 4.6× lower, which suggests the paper used a different KdV setup.');
TBL(['Setting', 'r_pS ours', 'r_pS paper', 'top-10% share ours', 'top-10% paper'],
  S6.map(s => { const d = M.v2base[s]; return [NAME[s], f3(d.rps), f3(d.paper_t3[0]), f2(d.top10), f2(d.paper_t3[1])]; }), [1.2, 1, 1, 1.2, 1.2]);
P('Mechanism diagnostics (paper Table 3): sampling follows the energy field as tightly as in the paper (r_pS 0.98–1.00), but our concentration is weaker (top-10% share 0.13–0.55 vs 0.16–0.82).');
const iso = Object.keys(M.iso).map(k => M.iso[k].map(x => [k, x.eps, x.ours ? `${Math.round(x.ours.seconds)} s / ${x.ours.iters}` : 'not reached',
  x.paperT ? `${Math.round(x.paperT)} s / ${x.paperN}` : 'not reached'])).flat();
TBL(['Setting, K', 'Loss threshold', 'Ours: time / iterations', 'Paper: time / iterations'], iso, [1.3, 1, 1.5, 1.5]);
FIG('energy.png', 600, 'Figure 2. Energy fields of the paper’s method (our implementation, seed 2000). They match the paper’s Figs. 6–7: shock band (Burgers), diagonal source path (VCMS, dashed), interface stripes (Allen–Cahn), soliton tracks (KdV).');

H2('3.5 P4: first test of our method (seed 2000)');
const p4rows = []; ['vcms_sd', 'burgers'].forEach(s => ['E0', 'E1', 'E2', 'E3', 'E4', 'E5'].forEach(e => { const d = M.p4[s][e];
  p4rows.push([NAME[s], e, e2(d.med), s === 'vcms_sd' ? e2(d.l2re_t05) : e2(d.shock_rmse), s === 'vcms_sd' ? e2(d.band_rmse) : e2(d.outside_rmse), d.leaves || '-', d.mass_ref !== null && d.mass_ref !== undefined ? f2(d.mass_ref) : '-']); }));
TBL(['Setting', 'Exp', 'L2RE', 'L2RE t≥0.05 / shock RMSE', 'Band RMSE / outside RMSE', 'Leaves', 'Mass on refined cells'], p4rows, [1, 0.6, 1, 1.4, 1.4, 0.7, 1]);
B(['Our method splits where it should (shock column, source diagonal) but is about equal to fixed DREIS on L2RE.',
  'In VCMS-SD, **78–91% of the squared error sits in the first 5% of time** (our reconstruction’s initial perturbation and source onset). That is why region metrics (t ≥ 0.05, source band) were added.',
  'The naive version (E5) put 70–81% of all sampling mass on refined cells versus 48–58% for ours: the predicted mass amplification is real.',
  'E2 is mathematically identical to E1, yet differs by about 25% after 60k steps (round-off grows). This quantified single-seed noise.']);

H2('3.6 Multi-seed test of the core comparison (5 seeds)');
const msr = []; ['vcms_sd', 'burgers'].forEach(s => ['E0', 'E3', 'E4', 'E5'].forEach(e => { const d = M.ms05[s][e]; const k = Object.keys(d);
  msr.push([NAME[s], e, ...k.map(m => rw(d[m]))]); }));
TBL(['Setting', 'Exp', 'L2RE', 'L2RE t≥0.05 / shock', 'Band / outside', 'MAE'], msr, [1, 0.6, 1.1, 1.3, 1.3, 1.1]);
P('Cells: ratio vs fixed DREIS (E1), > 1 = better, with wins out of 5 seeds. **Nothing passes the rule.** Our method is equal to DREIS (0.87–1.01); the seed-2000 "1.6× better in the source band" became 0.87 over 5 seeds and was retracted. Uniform is about 3× worse on Burgers on every seed.');

H2('3.7 Option 1: coarse-start test and concentration control (5 seeds)');
TBL(['Comparison', 'VCMS-SD', 'Burgers'], [
  ['Fixed coarse (C1) vs paper grid (E1)', rw(M.opt1.vcms_sd.C1), rw(M.opt1.burgers.C1)],
  ['Ours from coarse (C3) vs fixed coarse (C1)', rw(M.opt1_c3_vs_c1.vcms_sd), rw(M.opt1_c3_vs_c1.burgers)],
  ['Ours from coarse (C3) vs paper grid (E1)', rw(M.opt1.vcms_sd.C3), rw(M.opt1.burgers.C3)],
  ['Concentration-matched fixed (E6) vs naive dynamic (E5)', rw(M.opt1_e6_vs_e5.vcms_sd), rw(M.opt1_e6_vs_e5.burgers)]], [2.6, 1, 1]);
GOOD('Burgers passed both coarse-start rules: from a 2× coarser grid (144 cells) our method recovered to within 6% of the paper grid using 454 instead of 625 cells, and beat coarse fixed DREIS on 5/5 seeds. The concentration explanation for the naive version’s small gain was rejected: matching its concentration with a global α made things much worse (0.59).', 'Result.');

H2('3.8 Coarse start on the other benchmarks, and a 4× coarser Burgers start');
TBL(['Setting (3 seeds)', 'Coarse hurts fixed? (E1 vs C1)', 'Ours vs coarse fixed', 'Ours vs paper grid', 'Verdict'],
  ['allen_cahn', 'schrodinger', 'vcms_fl', 'kdv'].map(s => { const d = M.nb07[s];
    const v = { allen_cahn: 'resolution irrelevant', schrodinger: 'mild positive', vcms_fl: 'no rescue', kdv: 'partial recovery' }[s];
    return [NAME[s], rw(d.E1), rw(d.C3), rw(d.C3vsE1), v]; }), [1.2, 1.3, 1.1, 1.1, 1.2]);
TBL(['Burgers, 4× coarser start (seeds 2000–2004)', 'Value'], [
  ['Fixed 6×6 (36 cells), L2RE', e2(M.nb07_bq.C1q.mean)], ['Ours from 6×6, L2RE', e2(M.nb07_bq.C3q_vs_C1q.mean)],
  ['Ours vs fixed 6×6', rw(M.nb07_bq.C3q_vs_C1q)], ['Ours vs paper grid (625 cells)', rw(M.nb07_bq.C3q_vs_E1)]], [3, 1.5]);
WARN('The 1.19× "beats the paper grid" result passed the rule on seeds 2000–2004, but it was one of several comparisons, so it was re-tested on fresh seeds before being trusted (next section).', 'Caution.');

H2('3.9 Confirmation on fresh seeds, mechanism, Schrödinger');
TBL(['Burgers, fresh seeds 2005–2009', 'Mean L2RE', 'vs paper grid E1'], ['C1q', 'C3q', 'E4', 'E1'].map(e => [
  { C1q: 'Fixed 6×6', C3q: 'Ours from 6×6', E4: 'Fixed 50×50', E1: 'Fixed 25×25 (paper)' }[e], e2(M.nb08.fresh[e].mean), e === 'E1' ? '—' : rw(M.nb08.fresh[e])]), [2, 1, 1.2]);
B([`**Not confirmed:** ours vs paper grid was ${rw(M.nb08.fresh.C3q)} on fresh seeds. Pooled over 10 seeds: ${f2(M.nb09.C3q.ratio)} (95% CI ${ci(M.nb09.C3q)}). The earlier 1.19× was a false positive.`,
  `**Robust:** ours vs fixed on the same 6×6 grid held on fresh seeds; over all 10 seeds ${f2(M.C3q_vs_C1q_all.ratio)}× better, ${M.C3q_vs_C1q_all.wins}/${M.C3q_vs_C1q_all.npair} seeds.`,
  `Probing every region (M1) gave ${f2(M.nb08.M1_old.ratio)}× on seeds 2000–2004, tested again in the next round.`,
  `Schrödinger from a 6×5 start: ours vs paper grid ${rw(M.nb08.schr.C3q)}; does not meet the bar.`]);

H2('3.10 Improvement attempts: probe coverage and probe reuse (10 seeds)');
const n9 = ['M1', 'C3q', 'C3c', 'E4', 'C1q', 'E1R', 'M1R', 'C3cR'];
const lab9 = { M1: 'Fixed, all regions probed', C3q: 'Ours from 6×6', C3c: 'Ours from 6×6 + full coverage', E4: 'Fixed 2× finer grid', C1q: 'Fixed 6×6 grid',
  E1R: 'Fixed + probe reuse', M1R: 'Full coverage + probe reuse', C3cR: 'Ours + coverage + probe reuse' };
TBL(['Exp', 'Variant', 'Mean L2RE', 'Ratio vs E1 (wins/10)', '95% CI', 'Verdict'],
  n9.map(e => [e, lab9[e], e2(M.nb09[e].mean), rw(M.nb09[e]), ci(M.nb09[e]), M.nb09[e].ratio > 1.10 && M.nb09[e].wins >= 8 ? 'improvement' : (M.nb09[e].hi < 1 ? 'worse' : 'equal')]),
  [0.6, 2, 1, 1.2, 0.9, 0.8]);
B([`Full probe coverage (M1) was **not confirmed** (fresh seeds ${f2(M.M1_fresh.ratio)}, ${M.M1_fresh.wins}/5).`,
  '**Probe reuse is harmful:** reusing the highest-residual points with full weight lets them dominate the gradient; the network learns about 6× more slowly everywhere (final training loss 10× higher). This matches the paper’s own observation that the related R3 method underperforms on Burgers.',
  '**Merging** (coarsening easy regions) was implemented and tested, but would never fire on Burgers: refined cells around the static shock stay hard throughout training (group maximum energy 4–17× the average). It was not run on Burgers from 6×6; on a pre-split fine start it does fire (Section 3.11).']);
FIG('forest.png', 560, 'Figure 3. All Burgers variants against the paper’s DREIS over 10 seeds. Nothing reaches the shaded improvement zone; probe reuse is clearly worse.');

H2('3.11 Notebook 10: grid sensitivity, including too-fine grids (Burgers, 10 seeds)');
P('Requested in the faculty review: does our method remove the need to tune the grid in **both** directions, and what happens from a 50×50 grid? Fixed DREIS and ours ran on Burgers from 6×6 to 100×100 with all 10 seeds. So that merging can coarsen a too-fine start, F3 and F3m start from the paper grid pre-split once: the cells are identical to 50×50, but each has a parent to merge back into. A plain 50×50 start has no parents, so merging could never fire on it.');
TBL(['ID', 'Grid / start', 'Geo-mean L2RE', 'Mean ± sd', 'Cells', 'Error vs paper grid', 'Ratio vs E1 (wins/10)', '95% CI'],
  [['C1q', 'Fixed 6×6'], ['C1', 'Fixed 12×12'], ['E1', 'Fixed 25×25 (paper)'], ['E4', 'Fixed 50×50'], ['F1', 'Fixed 100×100'],
   ['C3q', 'Ours from 6×6'], ['C3', 'Ours from 12×12'], ['E3', 'Ours from 25×25'], ['F3', 'Ours from 50×50'], ['F3m', 'Ours from 50×50 + merging']]
    .map(([e, l]) => [e, l, e2(N10[e].gm), ms(N10[e]), Math.round(N10[e].leaves), e === 'E1' ? '1.00×' : inv(N10[e]), e === 'E1' ? '—' : rw(N10[e]), e === 'E1' ? '—' : ci(N10[e])]),
  [0.5, 1.5, 0.9, 1.4, 0.6, 0.8, 1, 0.8], { size: 16, highlight: r => r[0].startsWith('C3') || r[0].startsWith('E3') || r[0].startsWith('F3') });
TBL(['Pre-registered rule (fixed 12 Oct, before running)', 'Result', 'Verdict'], [
  ['S1: fixed DREIS is grid-sensitive (worst/best over 6×6–50×50 ≥ 1.30)', `${f2(SPREAD_FIX)} (6×6 vs paper grid)`, '**Passed**'],
  ['S2: ours within 10% of the best fixed grid from every start (ratio ≥ 0.909)', `6×6 ${f3(N10.C3q.ratio)}, 12×12 ${f3(N10.C3.ratio)}, 25×25 ${f3(N10.E3.ratio)}, 50×50 ${f3(N10.F3.ratio)}`, '**Failed** (12×12)'],
  ['S3: merging rescues the too-fine start (F3m vs F3 > 1.10, 8/10 seeds)', rw(M.nb10_F3m_vs_F3), 'Failed'],
  ['S4: an over-fine fixed grid hurts (E1 vs F1 > 1.11, 8/10 seeds)', `${inv(N10.F1)} (${10 - N10.F1.wins}/10)`, 'Failed']], [2.6, 1.6, 0.8]);
B([`**Coarse grids are the real danger:** fixed DREIS has ${inv(N10.C1q)} the paper grid’s error at 6×6 and ${inv(N10.C1)} at 12×12; ours has ${inv(N10.C3q)} and ${inv(N10.C3)}. On the same coarse grid ours wins ${f2(M.C3q_vs_C1q_all.ratio)}× (6×6, ${M.C3q_vs_C1q_all.wins}/10) and ${f2(M.nb10_C3_vs_C1.ratio)}× (12×12, ${M.nb10_C3_vs_C1.wins}/10).`,
  `**Too-fine grids cost little:** fixed 50×50 and 100×100 have ${inv(N10.E4)} and ${inv(N10.F1)} the paper grid’s error (neither significant), and ours from 50×50 ties fixed 50×50 (${rw(M.nb10_F3_vs_E4)}). The grid choice matters mainly on the coarse side.`,
  `**Merging works mechanically but saves cells, not error:** ${Math.round(M.nb10_merge.merges)} merges per run, ${Math.round(100 * (1 - M.nb10_merge.refined))}% of the domain back at paper-grid resolution, ${Math.round(N10.F3m.leaves)} instead of ${Math.round(N10.F3.leaves)} cells, identical accuracy (${f2(M.nb10_F3m_vs_F3.ratio)}).`,
  `**From the paper grid, ours is equal or slightly worse** with 10 seeds: ${rw(N10.E3)}, CI ${ci(N10.E3)}. Seeds 2005–2009 were less favourable than 2000–2004 for both E3 and C3.`]);
WARN(`The pre-registered robustness claim (“within 10% of the best fixed grid from every start”) is **not supported**: the 12×12 start reached ${f3(N10.C3.ratio)}, just below 0.909. We report it as failed and do not move the threshold. The descriptive comparison (spread across starting grids ${f2(SPREAD_OURS)}× for ours vs ${f2(SPREAD_FIX)}× for fixed DREIS) was not pre-registered.`, 'Verdict.');
H3('Schrödinger (notebook 10b, seeds 2000–2004)');
P('The same study on a second PDE, from 6×5 to 50×40 (paper grid 25×20). A 4× finer fixed grid (100×80) was not run here.');
TBL(['ID', 'Grid / start', 'Geo-mean L2RE', 'Cells', 'Error vs paper grid', 'Ratio vs E1 (wins/5)', '95% CI'],
  [['C1q', 'Fixed 6×5'], ['C1', 'Fixed 12×10'], ['E1', 'Fixed 25×20 (paper)'], ['E4', 'Fixed 50×40'], ['C3q', 'Ours from 6×5'], ['C3', 'Ours from 12×10'],
   ['E3', 'Ours from 25×20'], ['F3', 'Ours from 50×40'], ['F3m', 'Ours from 50×40 + merging']]
    .map(([e, l]) => [e, l, e2(NB[e].gm), Math.round(NB[e].leaves), e === 'E1' ? '1.00×' : inv(NB[e]), e === 'E1' ? '—' : rw(NB[e]), e === 'E1' ? '—' : ci(NB[e])]),
  [0.5, 1.6, 0.9, 0.6, 0.9, 1.1, 0.9], { size: 16, highlight: r => r[0].startsWith('C3') || r[0].startsWith('E3') || r[0].startsWith('F3') });
B([`**S1 not met: fixed DREIS is barely grid-sensitive on Schrödinger.** Its worst grid (6×5) has only ${f2(SPREAD_NLS)}× the paper grid’s error (rule: ≥ 1.30), so there is little for our method to rescue. By the pre-registered logic the robustness claim does not apply here; S2 itself was met (every start within 10%).`,
  `**Ours still helps on coarse grids:** from 6×5 it beats fixed 6×5 by ${rw(NBP.C3q_C1q)} (CI ${ci(NBP.C3q_C1q)}) and from 12×10 fixed 12×10 by ${rw(NBP.C3_C1)}, and from both starts it is level with the paper grid (${f2(NB.C3q.ratio)}, ${f2(NB.C3.ratio)}).`,
  `**Too fine and merging, as on Burgers:** ours from 50×40 ties fixed 50×40 (${rw(NBP.F3_E4)}); merging used ${Math.round(100 * (1 - NB.F3m.leaves / NB.F3.leaves))}% fewer cells (${Math.round(NB.F3m.leaves)} vs ${Math.round(NB.F3.leaves)}) at identical error (${rw(NBP.F3m_F3)}).`,
  `**Observation on both PDEs:** ours started from the paper grid is slightly worse than the paper grid itself (Burgers ${f2(N10.E3.ratio)}, Schrödinger ${f2(NB.E3.ratio)}; neither significant). Our untested explanation: splitting cells that are already fine leaves few candidate points and few probes per cell, so their energies are noisier.`]);
GOOD(`Grid sensitivity is **problem-dependent**: strong on Burgers (localised shock, ${f2(SPREAD_FIX)}×), weak on Schrödinger (${f2(SPREAD_NLS)}×). Our method helps where a coarse grid hurts and costs little elsewhere (worst case ${inv(N10.C3)} on Burgers, ${inv(NB.E3)} on Schrödinger).`, 'Result.');

H2('3.12 Notebook 11: ablation study (Burgers from 6×6, new seeds 2010–2014)');
P('Requested in the faculty review. Each variant changes **one** thing in our method from the 6×6 Burgers start, where the method has an effect (1.69× over fixed 6×6); at the paper grid ours equals DREIS, so there is nothing to ablate there. All variants, our method and fixed 6×6 ran on **new seeds 2010–2014**, because our method was lucky on 2000–2004 and unlucky on 2005–2009. Rules fixed before running: **MATTERS** if ours beats the variant by more than 10% on at least 4 of 5 seeds; **BETTER** for the reverse; otherwise no measurable effect.');
const AB = [['(a) component', 'A_lit', 'Paper (per-region) formulas instead of area weighting'], ['(a) component', 'A_cnt', 'Child mass by point count, not area'],
  ['(a) component', 'A_adj', 'Plain neighbour mean, no contact weights'], ['(a) component', 'A_P1', 'No split persistence'], ['(a) component', 'A_warm0', 'No warm-up before splitting'],
  ['(a) component', 'A_D2', 'One refinement level less (depth 2)'], ['(a) component', 'A_Lfree', 'No cell cap'], ['(b) setting', 'A_th1.5', 'Split threshold 1.5 (default 2)'],
  ['(b) setting', 'A_th3', 'Split threshold 3'], ['(b) setting', 'A_KG100', 'Grid decision every 100 steps (default 500)'], ['(b) setting', 'A_KG2000', 'Grid decision every 2,000 steps'],
  ['(b) setting', 'A_skm', 'Neighbour-softmax sign −1'], ['(c) children', 'A_b2x', '2 children, split along x only'], ['(c) children', 'A_b2t', '2 children, split along t only'],
  ['(c) children', 'A_b9', '9 children (3×3), depth 2'], ['reference', 'C1q', 'Fixed 6×6 grid (no refinement)']];
const verdict = d => (1 / d.ratio > 1.10 && d.npair - d.wins >= 4) ? '**MATTERS**' : (d.ratio > 1.10 && d.wins >= 4 ? 'BETTER' : 'no effect');
TBL(['Group', 'Variant', 'Change from our method', 'Ratio vs ours (wins/5)', '95% CI', 'Gain kept', 'Cells', 'Verdict'],
  AB.map(([g, e, l]) => [g, e, l, rw(N11[e]), ci(N11[e]), Math.round(100 * N11[e].kept) + '%', Math.round(N11[e].leaves), e === 'C1q' ? '—' : verdict(N11[e])]),
  [0.9, 0.95, 2.1, 1, 0.8, 0.6, 0.5, 0.8], { size: 16, highlight: r => r[7] === '**MATTERS**' });
P(`Ratio > 1 means the variant is better than our method. “Gain kept” = share of our method’s improvement over fixed 6×6 that the variant retains (100% = all of it, 0% = no better than fixed 6×6). Our method on these seeds: geo-mean L2RE ${e2(N11.C3q.gm)}, ${Math.round(N11.C3q.leaves)} cells; fixed 6×6: ${e2(N11.C1q.gm)}.`);
FIG('ablation.png', 560, 'Figure 4. Ablation of our method from the 6×6 Burgers start (5 new seeds, 95% CIs). Red: variants that are clearly worse. Grey band: within 10% of our method.');
B([`**Area weighting is essential.** With the paper’s per-region formulas the dynamic grid has ${inv(N11.A_lit)} our error and is worse than no refinement at all. It puts ${Math.round(100 * N11.A_lit.mass_ref)}% of the sampling mass on ${Math.round(100 * N11.A_lit.refined)}% of the domain (ours: ${Math.round(100 * N11.C3q.mass_ref)}% on ${Math.round(100 * N11.C3q.refined)}%), so the error outside the shock rises ${f2(N11.A_lit.outside / N11.C3q.outside)}× and even the shock error rises ${f2(N11.A_lit.shock / N11.C3q.shock)}×. Plain neighbour averaging alone has no effect, so the damage comes from the per-region mass, exactly the amplification predicted in complete_solution.docx (H3).`,
  `**The split direction matters, the number of children does not.** 2 children along x match 4 children (${rw(N11.A_b2x)}) with ${Math.round(N11.A_b2x.leaves)} instead of ${Math.round(N11.C3q.leaves)} cells; 9 children also match (${rw(N11.A_b9)}); 2 children along t lose the whole gain (${rw(N11.A_b2t)}), because the Burgers shock is a static line in x. 5 children is impossible on a regular grid (5 is prime: only thin strips).`,
  `**Refine enough, and early enough.** One level less depth (${f2(N11.A_D2.ratio)}), threshold 3 (${f2(N11.A_th3.ratio)}) and decisions every 2,000 steps (${f2(N11.A_KG2000.ratio)}) each lose 8–9% on all 5 seeds, with 95% CIs excluding 1; only the last crosses the 10% bar.`,
  '**Everything else has no measurable effect:** child mass by count instead of area, persistence, warm-up, threshold 1.5, decisions every 100 steps, the softmax sign (which settles the open sign question of the specification), and the cell cap (never reached: runs bit-identical to ours).']);
FIG('splitshapes.png', 600, 'Figure 5. Final grids for seed 2010 (colour = energy). Ours refines the shock column in both directions; 2 children along x refine only across the shock and match ours with about 75 cells; 2 children along t refine the wrong direction; the paper formulas refine a narrow strip and leave large hot cells. Error ratios are 5-seed paired ratios vs ours.');
GOOD('All four predictions registered before the run held: the paper formulas hurt; splitting only along t hurts; splitting only along x matches the quadtree with fewer cells; the split-rule settings have no large effect.', 'Result.');

H2('3.13 Notebook 12: direction-adaptive splitting (Burgers 10 seeds, Schrödinger 5 seeds)');
P('The ablation showed that the split direction matters, so we let each hot cell choose it. Between two grid decisions, the probe residuals that DREIS already computes are collected in each cell in 4 strips along x and 4 along t. At a split, the cell is halved along every direction whose between-strip variance is at least 25% of the stronger direction’s: x only, t only, or both (2×2). This follows the MISER Monte Carlo method. A direction already at full depth is not split further; with fewer than 64 probe points the cell falls back to 2×2. No extra residuals are evaluated. **D3q** is our method from 6×6 (C3q) with this rule; **D3** is our method from the paper grid (E3) with this rule. The fixed 2×2 path gives bit-identical results to the previous code version.');
const d12 = (s, e, ref, pair) => { const n = N12[s]; return [NAME[s], e, e2(n.gm[e]), Math.round(n.cells[e]), n.added[e] !== undefined ? Math.round(n.added[e]) : '0',
  n.shapes[e] ? shp(n.shapes[e]) : '—', pair ? rw(n.pairs[pair]) : '—']; };
TBL(['PDE', 'ID', 'Geo-mean L2RE', 'Final cells', 'Cells added', 'Splits x / t / both', 'vs quadtree (wins)'], [
  d12('burgers', 'C1q'), d12('burgers', 'C3q'), d12('burgers', 'D3q', 'C3q', 'D3q_C3q'), d12('burgers', 'E1'), d12('burgers', 'E3'), d12('burgers', 'D3', 'E3', 'D3_E3'),
  d12('schrodinger', 'C1q'), d12('schrodinger', 'C3q'), d12('schrodinger', 'D3q', 'C3q', 'D3q_C3q'), d12('schrodinger', 'E1'), d12('schrodinger', 'E3'), d12('schrodinger', 'D3', 'E3', 'D3_E3')],
  [1, 0.6, 1, 0.8, 0.8, 1.3, 1.1], { size: 16, highlight: r => r[1].startsWith('D3') });
const R12 = (s, a, b) => f2(N12[s].added[a] / N12[s].added[b]) + '×';
TBL(['Pre-registered rule (fixed 14 Oct, before running)', 'Burgers', 'Schrödinger'], [
  ['R1: accuracy kept (D vs quadtree ≥ 1/1.10), from 6×6', `${rw(N12.burgers.pairs.D3q_C3q)} ✓`, `${rw(N12.schrodinger.pairs.D3q_C3q)} ✓`],
  ['R1: accuracy kept, from the paper grid', `${rw(N12.burgers.pairs.D3_E3)} ✓`, `${rw(N12.schrodinger.pairs.D3_E3)} ✓`],
  ['R2: cells added ≤ 0.60× the quadtree’s, from 6×6', `${R12('burgers', 'D3q', 'C3q')} ✓`, `${R12('schrodinger', 'D3q', 'C3q')} ✓`],
  ['R2: cells added ≤ 0.60× the quadtree’s, from the paper grid', `${R12('burgers', 'D3', 'E3')} **✗**`, `${R12('schrodinger', 'D3', 'E3')} **✗**`],
  ['R3: coarse-grid rescue kept (D3q vs fixed 6×6 > 1.10 with 8/10 or 4/5 wins)', `${rw(N12.burgers.pairs.D3q_C1q)} ✓`, `${rw(N12.schrodinger.pairs.D3q_C1q)} ✓`]], [2.8, 1.1, 1.1]);
WARN('**Registered verdict: not adopted as the default**, because R2 failed for the paper-grid start. The failure is a flaw in the rule, not in the method: from the paper grid both E3 and D3 stop at the same cell cap (2.5× the starting cells: 1,562 on Burgers, 1,250 on Schrödinger), and E3 reached the cap in every run, which the notebook 10 data already showed. “Cells added” therefore could not differ, so R2 could not be passed. We keep the verdict and do not re-score it afterwards.', 'Verdict.');
B([`**From the coarse start the method does what it was built for, on both PDEs:** the same or better accuracy, about half the added cells, and the coarse-grid rescue kept (${f2(N12.burgers.pairs.D3q_C1q.ratio)}× and ${f2(N12.schrodinger.pairs.D3q_C1q.ratio)}× vs fixed 6×6).`,
  `**Not predicted, not pre-registered: Burgers is about 10% more accurate at both starts, 10/10 seeds each** (${f3(N12.burgers.pairs.D3q_C3q.ratio)} and ${f3(N12.burgers.pairs.D3_E3.ratio)}). From the paper grid this is at the same number of cells. Schrödinger shows no change. D3q also has the lowest geo-mean Burgers error of all methods, but paired against the paper grid E1 it is only ${rw(N12.burgers.pairs.D3q_E1)}, within seed noise. This needed fresh seeds before becoming a claim (notebook 13, Section 3.14).`,
  `**The split-direction prediction was only half right.** Up to step 10,000 Burgers split mostly along x (${shp(N12.burgers.shapes10k)} x / t / both), as predicted from the trained models. Over the whole run it was ${shp(N12.burgers.shapes.D3q)}: by step 8,000 every D3q run had refined the shock (or peak) cells to full depth in x, after which the rule can only refine them further in t. In the final grids ${pc(N12.burgers.t_full_x)} (Burgers) and ${pc(N12.schrodinger.t_full_x)} (Schrödinger) of the cells refined in t already have full x-depth: the rule refines x first and never spends cells on t in cells that are still coarse in x.`,
  '**No measurable cost:** the rule reuses the probe points. Wall times differ more between Kaggle sessions (up to 1.8× for identical work) than between methods; a controlled CPU timing gave 801 s vs 816 s.']);
FIG('direction.png', 600, 'Figure 6. Notebook 12. Left and middle: final Burgers grids from 6×6 (seed 2000, colour = energy). The direction-adaptive rule refines the shock column in x first and then in t, with about half the cells. Right: share of split directions chosen by D3q, up to step 10,000 and over the whole run.');

H2('3.14 Notebook 13: direction-adaptive splitting on fresh seeds, and merging (Burgers)');
P('Notebook 12’s ~10% Burgers gain was not predicted, so it was re-tested on seeds 2010–2014, never used for direction-adaptive runs. From the paper grid D3 and E3 both fill the same cell cap, so D3 vs E3 is an **equal-budget** comparison (the test R2 should have been). Merging was combined with direction-adaptive splitting from the 2× finer start where merging fires (**D3m** = F3m with the direction rule, seeds 2000–2004). Rules C1–C3 and M1–M2 were fixed before the run.');
const c13 = (lab, k, rule, verdict) => [lab, rw(P13[k].old), rw(P13[k].fresh), rw(P13[k].pooled), rule, verdict];
TBL(['Comparison', 'Seeds 2000–09', 'Fresh 2010–14', 'Pooled 15', 'Rule', 'Verdict'], [
  c13('D3 vs E3 (paper grid, equal cells)', 'D3_E3', 'C2: > 1.05, ≥ 4/5 fresh', '**Confirmed**'),
  c13('D3q vs C3q (6×6 start)', 'D3q_C3q', 'C1: > 1.05, ≥ 4/5 fresh', 'Not confirmed (just below)'),
  c13('D3q vs paper DREIS E1', 'D3q_E1', 'C3: > 1.10, ≥ 12/15 pooled', 'Not better (predicted)'),
  c13('D3 vs paper DREIS E1', 'D3_E1', 'not registered', '—'),
  c13('D3q vs fixed 6×6 C1q', 'D3q_C1q', 'not registered', 'rescue kept')], [1.7, 0.9, 0.9, 0.9, 1.3, 1.1], { size: 16, highlight: r => r[5].includes('Confirmed') });
const mg = N13.merge;
TBL(['Merging, 2× finer start (seeds 2000–04)', 'vs F3m (wins)', 'Final cells', 'Splits', 'Merges'],
  ['F3', 'F3m', 'D3m'].map(e => [e === 'F3' ? 'F3 (ours, no merging)' : e === 'F3m' ? 'F3m (ours + merging)' : 'D3m (+ merging + direction rule)',
    e === 'F3m' ? '—' : rw(mg[e]), Math.round(mg[e].cells), Math.round(mg[e].splits), Math.round(mg[e].merges)]), [2.2, 1, 0.8, 0.7, 0.7]);
GOOD(`**C2 confirmed: the first accuracy gain of our method that held on fresh seeds.** With the same number of cells, direction-adaptive splitting is ${f3(P13.D3_E3.fresh.ratio)}× more accurate on the fresh seeds (every seed 1.06–1.13) and ${rw(P13.D3_E3.pooled)} pooled. M1 held too: merging + direction rule is ${rw(mg.D3m)} vs merging alone.`, 'Result.');
WARN(`**C1 narrowly not confirmed:** from 6×6 the fresh-seed gain was ${f3(P13.D3q_C3q.fresh.ratio)} (5/5), below the 1.05 bar, although all 15 seeds favour D3q (pooled ${f3(P13.D3q_C3q.pooled.ratio)}). As with S2, we do not re-score a narrow miss. **M2 failed:** D3m ended with ${f2(mg.D3m.cells / mg.F3m.cells)}× F3m’s cells, not ≤ 0.85×. The prediction behind M2 was wrong: each direction-adaptive split adds fewer cells (${pc(N13.d3m_shapes[0])} were along x only), but the run made twice as many splits (${Math.round(mg.D3m.splits)} vs ${Math.round(mg.F3m.splits)}) while merges were unchanged, so the saved cells went into finer x resolution at the shock, and that is where the accuracy gain came from.`, 'Caution.');
P(`**Claim after notebooks 12–13:** direction-adaptive splitting is about 10% more accurate on Burgers at the same cell count (confirmed on fresh seeds) and is never worse on either PDE; from a coarse start it needs about half the added cells for a small, consistent gain. It does not make our method better than the paper’s own method on its own grid from a coarse start (C3 failed, as predicted). The registered notebook 12 verdict (not adopted as default) stands; we present direction-adaptive splitting as a confirmed improvement for features aligned with an axis, such as Burgers’ shock, which is a vertical line in (x, t). On Schrödinger, where the sharp peak is localised in both x and t, it had no effect (${f2(N12.schrodinger.pairs.D3q_C3q.ratio)}×).`);

H2('3.15 Notebook 14: inverse Burgers (unknown viscosity, 5 seeds)');
P(`The viscosity ν is unknown. It is learned as log ν together with the network, from an initial guess of 0.05 (16× the true 0.01/π = 3.18e-3), using **2,000 observations** of u at random points with Gaussian noise of 1% of std(u). Initial and boundary conditions are known. The samplers choose only where the PDE residual is evaluated, exactly as in the forward problem; the observations are used in full at every step. Metrics: u L2RE and the relative error of ν (medians over the last 20% of training). Rules J1–J3 were fixed before the run.`);
TBL(['ID', 'Sampler', 'Geo-mean u L2RE', 'Geo-mean ν error', 'Median learned ν', 'Cells'],
  [['I0', 'uniform'], ['I1', 'fixed DREIS, 25×25'], ['I1q', 'fixed DREIS, 6×6'], ['I3q', 'ours from 6×6'], ['ID3q', 'ours, direction-adaptive, 6×6']].map(([e, d]) =>
    [e, d, e2(I14[e].gm_u), nuerr(e), e2(I14[e].nu_med), I14[e].cells ? Math.round(I14[e].cells) : '—']), [0.6, 1.6, 1, 1, 1, 0.6], { size: 16 });
TBL(['Pre-registered rule', 'u error ratio', 'ν error ratio', 'Verdict'], [
  ['J1: DREIS helps (I1 vs I0 > 1.10, ≥ 4/5)', ruv('I1_I0'), rnu('I1_I0'), '✓ both'],
  ['J2: coarse-start rescue (I3q vs I1q > 1.10, ≥ 4/5)', ruv('I3q_I1q'), rnu('I3q_I1q'), '✓ both'],
  ['J3: parity with the paper grid (I3q vs I1 ≥ 1/1.10)', ruv('I3q_I1'), rnu('I3q_I1'), `✓ both (${Math.round(I14.I3q.cells)} vs 625 cells)`],
  ['Reported only: direction-adaptive (ID3q vs I3q)', ruv('ID3q_I3q'), rnu('ID3q_I3q'), 'small, consistent']], [2.4, 1, 1, 1.2], { size: 16 });
GOOD('**All rules held and every registered prediction held.** The method carries over to the inverse problem with the same ordering as in the forward problem. The gains are smaller (DREIS vs uniform 1.65× here vs 3.1× forward), as predicted, because the observations already carry the shock. The feared failure, a wrong early ν flattening the energy field and misleading the sampler, did not happen.', 'Result.');
WARN(`**No method identified ν within 40,000 steps.** The learned ν ended at ${e2(Math.min(...Object.values(I14).flatMap(v => v.nu)))}–${e2(Math.max(...Object.values(I14).flatMap(v => v.nu)))} against 3.18e-3 (errors ${nuerr('ID3q')}–${nuerr('I0')}), and the u error is about 5× the forward problem’s. Both were still falling smoothly at the end in every run, and the data loss (${e2(I14.I3q.obs_loss)}) was still about 4× the noise level (${e2(N14.noise_floor)}): the runs are under-trained, not stuck. ν falls only as fast as the network sharpens the shock; a 10× learning rate for ν did not help in a CPU check. The comparisons therefore show **which sampler gets there faster**, which is fair at equal budget but not a demonstration of accurate identification. Raissi et al. reached about 1% ν error with a long L-BFGS optimisation. **Resolved in notebook 14b (Section 3.16):** finishing each run with L-BFGS identifies ν to about 0.5%.`, 'Limitation.');
H2('3.16 Notebook 14b: finishing the inverse runs with L-BFGS (5 seeds)');
P(`Each of the 25 notebook-14 runs was continued with up to 5,000 L-BFGS iterations, the standard finishing stage for inverse PINNs (Raissi et al.). The residual points are a **fixed set of 10,000 drawn once from that run’s final sampling distribution** (regions by their final probability, uniform inside each region) and keep the training importance weights, so the sampler acts only through where those points lie. Observations, IC/BC points and seeds are unchanged; L-BFGS stops early when the loss stops decreasing (on average ${Math.round(L14.I3qL.iters)} iterations). Polishing took about ${Math.round(L14.I3qL.wall / 60)} minutes per run on a T4, on top of about 20 minutes of Adam. Rules P1–P2 and J1L–J3L were fixed before the run.`);
TBL(['ID', 'Sampler of the source run', 'u L2RE: Adam → + L-BFGS', 'ν error: Adam → + L-BFGS', 'Median learned ν (true 3.183e-3)'],
  [['I0L', 'uniform'], ['I1L', 'fixed DREIS, 25×25'], ['I1qL', 'fixed DREIS, 6×6'], ['I3qL', 'ours from 6×6'], ['ID3qL', 'ours, direction-adaptive']].map(([e, d]) =>
    [e, d, `${e2(I14[e.slice(0, -1)].gm_u)} → ${e2(L14[e].gm_u)}`, `${nuerr(e.slice(0, -1))} → ${pc2(L14[e].gm_nu_err)}`, Number(L14[e].nu_med).toExponential(3)]), [0.6, 1.5, 1.4, 1.3, 0.9], { size: 16 });
TBL(['Pre-registered rule', 'u error ratio', 'ν error ratio', 'Verdict'], [
  ['P1: polishing reduces the ν error (> 1.10, ≥ 4/5, every method)', `${f2(Math.min(...['I0', 'I1', 'I1q', 'I3q', 'ID3q'].map(e => K14[e + 'L_' + e].u.ratio)))}–${f2(Math.max(...['I0', 'I1', 'I1q', 'I3q', 'ID3q'].map(e => K14[e + 'L_' + e].u.ratio)))}× (all 5/5)`, `${f2(Math.min(...['I0', 'I1', 'I1q', 'I3q', 'ID3q'].map(e => K14[e + 'L_' + e].nu.ratio)))}–${f2(Math.max(...['I0', 'I1', 'I1q', 'I3q', 'ID3q'].map(e => K14[e + 'L_' + e].nu.ratio)))}× (all 5/5)`, '✓ every method'],
  ['P2: ν identified (≤ 5%) by I1L and I3qL', '–', `${pc2(L14.I1L.gm_nu_err)} / ${pc2(L14.I3qL.gm_nu_err)}`, '✓ identified'],
  ['J1L: DREIS beats uniform (I1L vs I0L > 1.10, ≥ 4/5)', ruvL('I1L_I0L'), rnuL('I1L_I0L'), '✗ not met (uniform slightly better)'],
  ['J2L: coarse-start rescue (I3qL vs I1qL > 1.10, ≥ 4/5)', ruvL('I3qL_I1qL'), rnuL('I3qL_I1qL'), '✗ on u, ✓ on ν'],
  ['J3L: parity with the paper grid (I3qL vs I1L ≥ 1/1.10)', ruvL('I3qL_I1L'), rnuL('I3qL_I1L'), '✓ both'],
  ['Reported only: direction-adaptive (ID3qL vs I3qL)', ruvL('ID3qL_I3qL'), rnuL('ID3qL_I3qL'), '–']], [2.4, 1, 1, 1.2], { size: 16 });
GOOD(`**ν is identified.** Every method ends with a ν error of ${pc2(L14.ID3qL.gm_nu_err)}–${pc2(L14.I1qL.gm_nu_err)} (no single run above ${pc2(Math.max(...Object.values(L14).map(v => v.nu_err_max)))}), from data with 1% noise, in line with Raissi et al. The u error (about ${e2(L14.I3qL.gm_u)}) is better than any forward result in this project and better than the paper’s DREIS Burgers figure (1.24e-3), because the 2,000 observations add information. P1 and P2 held, as predicted.`, 'Result.');
WARN(`**After L-BFGS the sampler no longer matters, and uniform is at least as good.** The samplers’ advantages are real during the Adam phase (DREIS ${f2(J14.I1_I0.u.ratio)}× better than uniform, ours rescuing the coarse grid by ${f2(J14.I3q_I1q.u.ratio)}×, all 5/5), but they disappear once every method is finished by the same full-batch optimiser: J1L failed (uniform slightly better), J2L held only for ν. The per-seed ν errors move together across methods (for example, seed 2000 gives ${pc2(Math.min(...Object.values(L14).map(v => v.nu_err_seed[0])))}–${pc2(Math.max(...Object.values(L14).map(v => v.nu_err_seed[0])))} for every method), so what remains is mostly each seed’s observation noise, not the sampler. One possible reason uniform edges ahead is that the importance weights reduce the effective number of the 10,000 fixed points; this is **untested**. Ours stays level with the paper grid (J3L) with about half the cells. We predicted that the gaps between samplers would shrink; that uniform would come out slightly ahead was not predicted.`, 'Interpretation.');
FIG('inverse.png', 560, 'Figure 7. Notebooks 14 and 14b, inverse Burgers: learned ν (left, dashed line = true value) and u error (right), geometric mean over 5 seeds. Steps 0–40k: Adam (all samplers still improving, ordering as in the forward problem). Shaded: L-BFGS polishing (x axis = 40k + L-BFGS iterations), after which all samplers reach the true ν and the same u error.');

H2('3.17 Notebook 13b: KdV from a 4× coarser grid (5 seeds)');
P(`KdV was the one remaining paper PDE where grid resolution seemed to matter: the 2× coarser fixed grid had been about 1.25× worse than the paper grid, but on 3 seeds only. Notebook 13b started from a 4× coarser grid (9×7 = 63 cells instead of 36×30 = 1,080): fixed DREIS (C1q), ours with the quadtree (C3q; depth 3, cap 1,077 cells, below the paper grid) and ours with direction-adaptive splitting (D3q), seeds 2000–2004, 100,000 iterations each. Rules K1–K3 were fixed before the run, including K1, a check that the coarse grid actually hurts.`);
TBL(['ID', 'Method', 'Seeds', 'Geo-mean L2RE', 'Final cells'], [
  ['C1q', 'fixed DREIS, 9×7', K13.n.C1q, e2(K13.gm.C1q), Math.round(K13.cells.C1q)],
  ['C3q', 'ours (quadtree) from 9×7', K13.n.C3q, e2(K13.gm.C3q), `${Math.round(K13.cells.C3q)} (${K13.cells_rng.C3q[0]}–${K13.cells_rng.C3q[1]})`],
  ['D3q', 'ours (direction-adaptive) from 9×7', K13.n.D3q, e2(K13.gm.D3q), `${Math.round(K13.cells.D3q)} (${K13.cells_rng.D3q[0]}–${K13.cells_rng.D3q[1]})`],
  ['C1', 'fixed DREIS, 18×15 (2× coarser; earlier run)', K13.n.C1, e2(K13.gm.C1), Math.round(K13.cells.C1)],
  ['C3', 'ours from 18×15 (earlier run)', K13.n.C3, e2(K13.gm.C3), Math.round(K13.cells.C3)],
  ['E1', 'fixed DREIS, paper grid 36×30 (earlier run)', K13.n.E1, e2(K13.gm.E1), Math.round(K13.cells.E1)]], [0.6, 2.4, 0.6, 1, 1.2], { size: 16 });
TBL(['Pre-registered rule', 'Ratio (wins/n)', 'Verdict'], [
  ['K1: the coarse grid hurts (E1 vs C1q > 1.10 on all common seeds)', rw(KP.E1_C1q), '✗ KdV is not grid-sensitive at this scale; K2 and K3 become no-harm checks'],
  ['K2: rescue (C3q vs C1q > 1.10, ≥ 4/5)', rw(KP.C3q_C1q), '✗ no rescue (nothing to rescue)'],
  ['K3: direction-adaptive (D3q vs C3q ≥ 1/1.10 and D3q vs C1q > 1.10, ≥ 4/5)', `${rw(KP.D3q_C3q)}; vs C1q ${rw(KP.D3q_C1q)}`, '✗ not met (equal to C3q, no gain over C1q)'],
  ['Reported only: ours vs the paper grid', `C3q ${rw(KP.C3q_E1)}, D3q ${rw(KP.D3q_E1)}`, '–']], [2.6, 1.3, 2]);
WARN(`**Our prediction was wrong.** We predicted that K1 would hold, because the 2× coarser fixed grid had been 1.25× worse than the paper grid. Instead the fixed 63-cell grid is as good as the 270-cell one (on seeds 2000–2002 the 270-cell C1 was actually worse than the 63-cell C1q: C1 vs C1q ${rw(KP.C1_C1q)}, mostly because of one seed at ${e2(K13.seed.C1['2001'])}) and only ${Math.round(100 * (KP.E1_C1q.ratio - 1))}% behind the 1,080-cell paper grid (2/3 seeds). The seed-to-seed spread of the paper grid alone (${e2(Math.min(...Object.values(K13.seed.E1)))}–${e2(Math.max(...Object.values(K13.seed.E1)))}) is larger than the grid effect, so the earlier 1.25× was mostly seed noise.`, 'Caution.');
NOTE(`Our grid did refine (${K13.splits_rng.C3q[0]}–${K13.splits_rng.C3q[1]} splits, ${K13.cells_rng.C3q[0]}–${K13.cells_rng.C3q[1]} cells) but changed nothing (${f3(KP.C3q_C1q.ratio)}): KdV’s error is spread over the whole domain (interacting waves) rather than concentrated in a thin feature, so sampling resolution is not the bottleneck. KdV therefore joins Allen–Cahn and the two VCMS settings as grid-insensitive. Ours does no harm there and uses about a quarter of the paper grid’s cells. Together with Burgers and Schrödinger this completes the picture: **our method helps exactly where grid resolution matters, and is neutral elsewhere.**`, 'Interpretation.');

H2('3.18 Notebook 15: sensitivity of the untuned settings (Burgers from 6×6, seeds 2010–2014)');
P('Five settings the paper does not report were never tuned: κ (neighbour weighting), β_E and β_p (memory of energies and probabilities), η (uniform floor), the batch size, and the IC/BC loss weights. Notebook 15 changed each one at a time (halved/doubled or a nearby value) on our main configuration C3q, with the default C3q runs of notebook 11 on the same seeds as reference (60 new runs). Verdicts fixed before the run: **insensitive** if the ratio is within 10%; **MATTERS** if the default is more than 10% better on ≥ 4/5 seeds; **BETTER** if the variant is, which would still need fresh seeds before a default changes; otherwise **unclear**.');
const VV = { insensitive: 'insensitive', MATTERS: 'MATTERS (default better)', BETTER: 'BETTER (confirm on fresh seeds)', unclear: 'unclear (outside 10%, not consistent)' };
const SR = e => `${f2(Math.min(...S15[e].seed_ratio))}–${f2(Math.max(...S15[e].seed_ratio))}`;
TBL(['Setting (default)', 'Variant', 'Ratio vs default (wins/5)', 'Per-seed range', 'Registered verdict'], [
  ['batch size (2,048)', '1,024', sv('H_B1024'), SR('H_B1024'), VV[S15.H_B1024.verdict]], ['', '4,096', sv('H_B4096'), SR('H_B4096'), VV[S15.H_B4096.verdict]],
  ['IC/BC weight (1)', '0.3', sv('H_w0.3'), SR('H_w0.3'), VV[S15['H_w0.3'].verdict]], ['', '3', sv('H_w3'), SR('H_w3'), VV[S15.H_w3.verdict]],
  ['β_E, energy memory (0.9)', '0.8', sv('H_bE0.8'), SR('H_bE0.8'), VV[S15['H_bE0.8'].verdict]], ['', '0.95', sv('H_bE0.95'), SR('H_bE0.95'), VV[S15['H_bE0.95'].verdict]],
  ['β_p, probability memory (0.9)', '0.8', sv('H_bp0.8'), SR('H_bp0.8'), VV[S15['H_bp0.8'].verdict]], ['', '0.95', sv('H_bp0.95'), SR('H_bp0.95'), VV[S15['H_bp0.95'].verdict]],
  ['κ, neighbour weighting (1)', '0.5', sv('H_kap0.5'), SR('H_kap0.5'), VV[S15['H_kap0.5'].verdict]], ['', '2', sv('H_kap2'), SR('H_kap2'), VV[S15.H_kap2.verdict]],
  ['η, uniform floor (0.05)', '0.02', sv('H_eta0.02'), SR('H_eta0.02'), VV[S15['H_eta0.02'].verdict]], ['', '0.10', sv('H_eta0.1'), SR('H_eta0.1'), VV[S15['H_eta0.1'].verdict]]],
  [1.5, 0.6, 1.2, 1, 1.8], { size: 16 });
WARN('**Our prediction was wrong.** We predicted that no variant would pass the BETTER rule; four did (batch 4,096, β_E 0.95, β_p 0.8, κ 2). We also predicted that batch size and IC/BC weights would matter most, which held.', 'Caution.');
NOTE(`**The loss settings dominate.** Batch size and IC/BC weights give the large, consistent effects: 4,096 residual points per step were better on every seed (${SR('H_B4096')}) for only ${Math.round(100 * (S15.H_B4096.wall / M.nb15_base.wall - 1))}% more wall time on T4, 1,024 were worse, and weakening the initial/boundary conditions to 0.3 roughly doubled the error. These settings are shared by every method and were always identical across the methods we compared, so the comparisons stay fair; but absolute errors could be about 1.5× lower with a larger batch, for DREIS and uniform alike. **The sampler's own settings are robust:** η is insensitive; the κ = 2 "BETTER" is probably noise, because κ changes cell probabilities by at most about 2% and both directions came out "better"; β_E and β_p move in consistent directions (smoother energies, faster-reacting probabilities help) by 13–22%.`, 'Interpretation.');
WARN(`**Noise.** Any change, even one that barely touches the sampler, moves single seeds by up to about ±30%, and the default C3q runs on seeds 2013 and 2014 are among its worst (${e2(M.nb15_base.seed['2013'])} and ${e2(M.nb15_base.seed['2014'])}; seed 2000–2004 average ${e2(M.nb15_base.gm_2000_04)}), which favours any perturbed run there (regression to the mean). The registered defaults are therefore **unchanged** until a fresh-seed confirmation.`, 'Caution.');

H2('3.19 Notebook 16: reproducibility check (Burgers, seeds 2000–2004)');
P(`Notebook 16 reran C1q (fixed 6×6) and C3q (ours from 6×6), configurations identical to the originals, on whatever GPU the Kaggle session had, tagging the runs by GPU type. The plan was a P100; the session got a **Tesla T4** (runs HWT4_*), so this tests exact repeatability on the same GPU type. The comparison with the originals (HW1) was made locally, where the original runs are stored. For a different architecture (HW2), Kaggle offered no P100 (only T4 ×2 and a TPU, which our PyTorch/CUDA code cannot use), so C1q and C3q were rerun on the **laptop CPU** (Intel, 2 workers × 4 threads; runs HWCPU_*, seeds 2000–2002, so HW3 needs 3/3 wins). A CPU differs more from a T4 than a P100 does: another processor type and other maths libraries. Two CPU runs were interrupted by a shutdown and resumed from their checkpoints (resuming is exact, tests T13/T28).`);
TBL(['Run', 'Seeds', 'Bit-identical to the original?', 'Original: code / date', 'Rerun: code / date'], [
  ['C1q (fixed 6×6)', '2000–2004', `${H16.rows.C1q.filter(r => r.same && r.same_log).length}/5 (final and median error, and all ${H16.rows.C1q[0].n_eval} logged evaluations)`, `${H16.rows.C1q[0].code_o} / 1–2 Oct`, `${H16.rows.C1q[0].code_h} / 19 Oct`],
  ['C3q (ours from 6×6)', '2000–2004', `${H16.rows.C3q.filter(r => r.same && r.same_log).length}/5 (same)`, `${H16.rows.C3q[0].code_o} / 1–2 Oct`, `${H16.rows.C3q[0].code_h} / 19 Oct`]], [1.4, 0.8, 2.2, 1.1, 1.1], { size: 16 });
TBL(['Run', 'Seed', 'Error on T4', 'Error on CPU', 'CPU / T4'], ['C1q', 'C3q'].flatMap(e => HC.rows[e].map(r => [e, r.seed, e2(r.t4), e2(r.cpu), f2(r.ratio)])), [1.2, 0.8, 1.3, 1.3, 1], { size: 16 });
TBL(['Pre-registered rule', 'Result', 'Verdict'], [
  ['HW1: a repeat on the same GPU type is bit-identical', `${H16.n_ident}/${H16.n} runs identical in every logged value; only wall-clock time differs`, '✓ reproduced exactly'],
  ['HW2: size of the difference on different hardware (no pass/fail)', `laptop CPU: ${HC.n_ident}/${HC.n} identical; per-run difference median ${pcd(HC.med)}, max ${pcd(HC.max)} (predicted: a few percent up to about 25%)`, 'as predicted'],
  ['HW3: the coarse-start rescue holds on the rerun', `T4 rerun: C3q vs C1q ${rw(H16.hw3)} (originals: ${rw(H16.orig)}); CPU: ${rw(HC.hw3)} (T4, same seeds: ${rw(HC.t4)})`, '✓ holds on both']], [2.4, 2.4, 1.2]);
GOOD(`**Exact reproducibility on the same GPU type.** Runs made 18 days apart, on different Kaggle machines, with code eight versions apart (${H16.rows.C1q[0].code_o} vs ${H16.rows.C1q[0].code_h}), agree to the last bit in every one of the ${H16.rows.C1q[0].n_eval} evaluations logged during training. This confirms that each run is fully determined by its configuration and seed, and that later code versions did not change any earlier method. `, 'Result.');
NOTE(`**Across hardware, runs behave like different seeds.** The CPU and T4 versions of C1q seed 2000 agree to ${HC.drift.map(d => (100 * d.diff).toFixed(d.diff < 0.001 ? 2 : d.diff < 0.01 ? 1 : 0) + '% at step ' + d.step.toLocaleString('en-US')).join(', ')}: rounding differences between the two machines are tiny at first and grow during training until the run follows its own path. Five of the six CPU runs ended slightly worse than their T4 twin; with six runs this is not evidence of a systematic effect. The conclusion, a paired comparison over seeds, is unchanged (${rw(HC.hw3)} on CPU vs ${rw(HC.t4)} on T4). The CPU took ${f2(HC.wall_cpu[0])}–${f2(HC.wall_cpu[1])} h per run against ${Math.round(HC.wall_t4[0])}–${Math.round(HC.wall_t4[1])} min on a T4.`, 'Interpretation.');

// ================================================================ 4 CONSOLIDATED
H1('4. Consolidated Results');
H2('4.1 Accuracy versus grid choice (Burgers)');
TBL(['Method', 'Grid', 'Seeds', 'Mean L2RE ± sd', 'Cells'], M.gridsens.map(r => [r.method, r.grid, r.n, ms(r), r.leaves ? Math.round(r.leaves) : '-']), [1.3, 1.6, 0.6, 1.5, 0.7]);
P(`All rows have 10 seeds (notebook 10). Fixed DREIS’s error reaches **${f2(SPREAD_FIX)}× the best grid** when the grid is too coarse (geometric means); our dynamic grid stays within **${inv(N10.C3)}** of the paper grid from every start, but never beats it. Too-fine fixed grids (50×50, 100×100) cost only ${inv(N10.F1)}–${inv(N10.E4)}.`);
FIG('grids.png', 600, 'Figure 8. Refinement in practice. Left: a coarse fixed grid. Middle: our method from the same start refines the Burgers shock to depth 3. Right: on VCMS-SD it refines the source diagonal and the initial layer.');
FIG('errors.png', 600, 'Figure 9. Burgers error fields (seed 2000). The coarse fixed grid leaves large errors along the shock; our method from the same start matches the paper grid.');
H2('4.2 Status of the hypotheses');
TBL(['Hypothesis (from complete_solution.docx)', 'Status'], [
  ['H1: our method lowers error vs fixed DREIS at equal budget', 'Not supported (equal on all tested settings)'],
  ['H2: matches or beats a finer fixed grid with fewer cells', 'Partly: equal to the finer grid, which itself does not help; with merging, 42% fewer cells than without'],
  ['H3: naive per-region rules inflate refined mass', `Confirmed (70–81% vs 48–58% of mass on refined cells); ablation: the naive rules make the dynamic grid ${inv(N11.A_lit)} worse`],
  ['H4: refinement is localised to the difficult structure', 'Confirmed (shock column, source diagonal)'],
  ['H5: small gains where difficulty is diffuse', 'Confirmed (Allen–Cahn, KdV, VCMS-FL); KdV from 4× coarser (notebook 13b, 5 seeds): no gain and no harm'],
  ['New: robustness to an under-resolved start', `Supported on Burgers (10/10 seeds); small on Schrödinger (${rw(NBP.C3q_C1q)}), where coarse grids barely hurt`],
  ['New (pre-registered S2): within 10% of the best fixed grid from every start', `Not supported: 12×12 start ${f3(N10.C3.ratio)} (needed 0.909)`],
  ['New: split direction matters more than the number of children', 'Supported on Burgers (ablation, 5 seeds); specific to a static shock'],
  ['New (notebook 12): a per-cell split direction keeps the accuracy with far fewer cells', `Supported from the coarse start on both PDEs (${f2(N12.burgers.added.D3q / N12.burgers.added.C3q)}× / ${f2(N12.schrodinger.added.D3q / N12.schrodinger.added.C3q)}× the added cells); untestable from the paper grid (cell cap); not adopted as default`],
  ['New (notebook 13): a per-cell split direction lowers the error at the same cell count', `Confirmed on Burgers, fresh seeds (${rw(P13.D3_E3.fresh)}); neutral on Schrödinger`],
  ['New (notebook 13b): KdV is grid-sensitive and ours rescues a 4× coarser start', `Not supported: KdV is not grid-sensitive at this scale (paper grid vs fixed 9×7 ${rw(KP.E1_C1q)}); ours ${rw(KP.C3q_C1q)}`],
  ['New (notebook 14): the advantages carry over to an inverse problem', `Supported for the Adam phase (all three rules, 5/5 seeds each)`],
  ['New (notebook 15): the untuned defaults are safe', `Partly: sampler settings robust (κ, η insensitive; β_E/β_p moderate); loss settings matter (batch 4,096 ${sv('H_B4096')}; IC/BC 0.3 ${sv('H_w0.3')}). Prediction “no variant BETTER” wrong`],
  ['New (notebook 16): a repeat on the same GPU type is bit-identical', `Confirmed: ${H16.n_ident}/${H16.n} runs identical in every logged value; on a CPU runs differ like seeds (median ${pcd(HC.med)}) and the conclusion holds`],
  ['New (notebook 14b): with L-BFGS polishing ν is identified and the sampler still matters', `ν identified (${pc2(L14.I1L.gm_nu_err)} / ${pc2(L14.I3qL.gm_nu_err)}); the sampler advantage does **not** survive polishing (DREIS vs uniform ${ruvL('I1L_I0L')} on u)`]], [3, 2]);

// ================================================================ 5 LESSONS
H1('5. Lessons and Corrections');
H2('5.1 Claims we made and later retracted');
TBL(['Claim', 'Where', 'What happened'], [
  ['DREIS 3.5× better on Allen–Cahn', 'P3', 'End-of-training spike in Uniform; on medians DREIS is worse'],
  ['Ours 1.6× better in the VCMS source band', 'P4, seed 2000', '0.87 over 5 seeds'],
  ['Ours 1.19× better than the paper grid (Burgers)', 'Notebook 07', '0.82 on fresh seeds; 0.99 pooled'],
  ['Probing all regions gives +26%', 'Notebook 08', '0.86 on fresh seeds; 1.04 pooled'],
  ['Naive dynamic grid’s gain is just concentration', 'P4 analysis', 'Rejected by the E6 control'],
  ['Ours stays within 1.07× of the best grid from any start', 'Report of 4 Oct', `With 10 seeds per start: up to ${inv(N10.C3)} (12×12); the pre-registered 10% rule narrowly failed`],
  ['KdV is grid-sensitive (2× coarser fixed grid 1.25× worse)', 'Notebook 07, 3 seeds', `From the 4× coarser grid with 5 seeds the fixed grid is only ${Math.round(100 * (KP.E1_C1q.ratio - 1))}% behind the paper grid (2/3); the 1.25× was mostly seed noise (Section 3.17)`],
  ['Direction-adaptive splitting ~10% better than the quadtree from 6×6', 'Notebook 12', `${f3(P13.D3q_C3q.fresh.ratio)} on fresh seeds (below the 1.05 bar); ${f3(P13.D3q_C3q.pooled.ratio)} pooled over 15 seeds. The ~10% gain holds only at equal cell budget from the paper grid`]], [2, 1, 2.2]);
H2('5.2 Corrections to complete_solution.docx');
B(['The smoothed distribution p̄ keeps a split cell’s mass only approximately (children see different neighbours); the tempered distribution and the floor are exact.',
  'The neighbour-softmax formula as printed weights cooler neighbours more (it flattens peaks rather than spreading them). Both signs are implemented as a switch.',
  'Splitting mass by point count was suggested in the analysis; the area rule (p/4) is the consistent one and is what we use.']);
H2('5.3 Methodological lessons');
B(['**Seed noise dominates PINN comparisons:** fixed DREIS varies 2.8× between seeds on Burgers. Five seeds cannot resolve a 20% effect; confirmation on fresh seeds is essential.',
  '**End-of-training fluctuations** can create fake wins; a median over the last part of training is more reliable than the final value.',
  '**Our VCMS reconstruction** puts most of its difficulty in an initial layer rather than the moving source, so it does not test what the paper intended.',
  '**Resolution is not the bottleneck** on these benchmarks: even 4× and 16× more fixed cells do not help, and on KdV even 17× fewer cells hardly hurt.',
  '**Three seeds can invent an effect.** KdV’s apparent 1.25× grid sensitivity (3 seeds) shrank to noise-level once a 5-seed test was run (notebook 13b); our prediction based on it was wrong.',
  '**Seed blocks differ:** our method was lucky on seeds 2000–2004 and unlucky on 2005–2009, so the ablation used new seeds for every variant, including the reference.',
  '**Check that a pre-registered rule can be passed at all.** Notebook 12’s cell-count rule could not be met from the paper grid because both methods always reach the same cell cap; this was visible in earlier data and should have been caught before the run.',
  '**An outcome can hold for a different reason than predicted.** Merging + direction-adaptive splitting kept its accuracy (in fact gained 9.5%), but not by saving cells as predicted: the run reinvested the saved cells in twice as many splits. Recording the mechanism, not only the outcome, caught this.',
  '**Check the shared training settings, not only the method’s own.** In notebook 15 the batch size and the IC/BC weights moved the error far more (up to about 2×) than any sampler setting; they do not change who wins a fair comparison, but they bound how good every method can be.',
  '**An advantage in a stochastic phase can vanish under a deterministic finisher.** In the inverse problem the samplers made Adam converge 1.4–1.8× faster, but L-BFGS on a fixed point set brought every method to the same answer. A sampler should be judged at the end of the full training recipe, not only after the stochastic phase.']);

// ================================================================ 6 LIMITATIONS
H1('6. Limitations', false);
B(['The paper does not report most settings (pool size, batch, α, κ, β, η, τ schedule, networks, learning rates, VCMS definition), so absolute numbers cannot be compared directly.',
  'VCMS is our own reconstruction; Allen–Cahn has two possible forms (we use the paper’s as written).',
  'Most of our method’s tests are on Burgers; three settings have 3 seeds only (KdV now has 5 seeds for the coarse-start test). The grid-sensitivity study has 10 seeds on Burgers and 5 on Schrödinger.',
  'The ablation used 5 seeds on one PDE; the split-direction result is specific to a static shock and would differ for a moving source.',
  'Only Uniform and DREIS were compared; the paper’s other baselines (RAD, R3, ASM II, DMIS) were not implemented.',
  'Novelty is stated “to our knowledge”: the closest prior art (Trynda et al. 2025), GRAR-PINN and ASRR-PINN were read in full (19 Oct), but the literature search is not exhaustive.',
  `All comparison runs used one GPU type (Tesla T4). Results are bit-identical on that setup, even across sessions and code versions (notebook 16). On different hardware (a laptop CPU; no other GPU type was available) single runs differ like different seeds (median ${pcd(HC.med)}), so results are reproducible exactly only on the same hardware, and conclusions rest on paired multi-seed comparisons (Section 8, Q3).`,
  'The untuned defaults were swept one at a time on one configuration and 5 seeds (notebook 15); the four “better” variants are not yet confirmed on fresh seeds, and the default batch size and IC/BC weights are probably not optimal for any method (Section 3.18).',
  'The inverse-problem test used one PDE, one noise level (1%) and one data size (2,000 observations); with L-BFGS the samplers ended level, so whether a sampler can help the final inverse answer remains open (Sections 3.15–3.16).',
  'All benchmarks are one space dimension plus time; dynamic grids may matter more in higher dimensions.']);

// ================================================================ 7 RECOMMENDATIONS
H1('7. Recommendations');
H2('7.1 Completed since the last report');
B([`**Route A on Burgers (notebook 10):** fixed DREIS is grid-sensitive (S1 passed, ${f2(SPREAD_FIX)}×), ours protects against coarse grids, but the strict “within 10% from every start” rule narrowly failed (S2). Too-fine grids cost little; merging saves 42% of cells at equal accuracy.`,
  `**Route A on Schrödinger (notebook 10b):** fixed DREIS is barely grid-sensitive there (${f2(SPREAD_NLS)}×, S1 not met); ours from coarse grids beats fixed coarse grids (6×5: ${f2(NBP.C3q_C1q.ratio)}×, 5/5) and stays within 5% of the paper grid from every start.`,
  '**Ablation (notebook 11):** area weighting and the split direction are what matter; most other design details have no measurable effect.',
  `**Direction-adaptive splitting (notebook 12):** from 6×6 it keeps the quadtree’s accuracy with about half the added cells on both PDEs; Burgers was also ~10% more accurate in all 20 paired runs (not pre-registered). Not adopted as default because one rule could not be passed (Section 3.13).`,
  `**Fresh-seed confirmation (notebook 13):** at the same cell count direction-adaptive splitting is ${rw(P13.D3_E3.fresh)} more accurate on fresh seeds (confirmed); from 6×6 the gain was smaller than first measured; merging combines with it (${rw(N13.merge.D3m)}, ${f2(N13.merge.D3m.cells / N13.merge.F3m.cells)}× the cells).`,
  `**Inverse Burgers (notebook 14):** all three rules held; the ordering of the forward problem carries over; ν not yet identified within 40k steps.`,
  `**KdV from a 4× coarser grid (notebook 13b):** K1 failed, so KdV is not grid-sensitive at this scale; ours neither helps nor hurts (${rw(KP.C3q_C1q)}) with about a quarter of the paper grid’s cells. Our prediction (K1 holds) was wrong.`,
  `**L-BFGS polishing (notebook 14b):** ν identified to about 0.5% by every method (P1, P2 held); the samplers’ advantage disappears after polishing (J1L failed; J2L only on ν; J3L parity).`,
  `**Sensitivity sweep (notebook 15):** sampler settings robust; batch 4,096 ${sv('H_B4096')} and IC/BC weight 0.3 ${sv('H_w0.3')}; four BETTER variants need fresh seeds; our prediction (none BETTER) was wrong.`,
  `**Reproducibility (notebook 16):** ${H16.n_ident}/${H16.n} reruns on another T4 bit-identical to the originals; the rescue reproduces (${rw(H16.hw3)}). On a laptop CPU (no P100 offered) runs differ like seeds (median ${pcd(HC.med)}) and the rescue holds (${rw(HC.hw3)}).`,
  '**Related-work study (Section 1.3):** 48 checked references; Trynda et al., GRAR-PINN and ASRR-PINN read in full (19 Oct); closest prior art identified; several earlier citations corrected (DMIS authors are Yang, Qiu & Fu; ASM II is one method by Mao & Meng).']);
H2('7.2 Status: no registered experiment is pending');
B(['All registered experiments have been run (notebooks 15 and 16 were the last). The remaining items below are optional follow-ups; any of them would get its own pre-registered rules.']);
H2('7.3 Inverse problems: possible follow-ups (not planned)');
B(['The open question after notebook 14b is whether any sampler can improve the **final** inverse answer. Candidates: an unweighted fixed set drawn from the sampler’s distribution (tests the effective-sample-size explanation), fewer or noisier observations (where the residual must carry more of the information), or a second PDE.']);
H2('7.4 Optional follow-up experiments');
B(['**Fresh-seed confirmation of notebook 15:** rerun C1q / C3q / D3q with batch 4,096 (and possibly IC/BC weight 3, β_E 0.95) on new seeds, to check that the main conclusions keep their size with better training settings before any default changes; about 2–3 hours.',
  '**Route B / new PDEs:** Burgers with 4× smaller viscosity (exact Cole–Hopf reference) or a 2-D problem with a boundary layer, where resolution may finally matter.',
  '**Optional reading:** the remaining related methods whose details come only from abstracts (DSAIS-PINN, global–local resampling).']);
H2('7.5 Other recommendations');
N([  '**Email the DREIS authors** (corresponding author Wentao Feng, Wtfeng2021@scu.edu.cn) for their configuration, VCMS definition and code.',
  '**Write up** the work: reproduction, measure-consistent dynamic grid, protection against coarse grids, the ablation, direction-adaptive splitting, and the documented negative results with pre-registered rules.',
  '**For any future claim:** pre-register the rule, use 10 seeds, and confirm on fresh seeds.']);

// ================================================================ 8 REVIEW QUESTIONS OF 14 OCTOBER
H1('8. Answers to the Review Questions of 14 October');
P('Full answers with tables are in `docs/PROFESSOR_QA_OCT14.md`. Ratios are paired over seeds; > 1 means the first-named method has lower error.');
H2('Q1. How were the hyperparameters chosen, and what is the proof?');
P('Every value in the code carries one of three tags, and the proof differs by tag:');
TBL(['Tag', 'Values', 'Proof'], [
  ['[PAPER]', 'B_R 200, B_P 1,500, ξ 0.3, K 1; per-PDE grid, neighbourhood, γ, λ_c; PDE constants; probe allocation and energy (Eq. 3), tempered weights (Eq. 6)', 'Page and table of the paper: Table 1 and its caption (p. 5), Sec. 3.2 and Alg. 1 (p. 4–5), Sec. 4.1 (p. 5)'],
  ['[PAPER, range only]', 'Network 4×128, Adam, lr 1e-3, 40k–100k iterations', 'The paper gives ranges only (3–5 layers, width 64–256, lr 7e-4 to 2e-3); our values lie inside them and are the same for every method'],
  ['[ASSUMPTION], tuned', 'α = 1, τ = 1; smooth learning-rate decay', `Tuned once on a held-out seed (1999) by the held-out PDE residual, never the reference solution: α=1, τ=1 scored 1.06× the best on each PDE, every other choice 1.49–2.47×. Step decay let the error swing up to 13× late in training; smooth decay at most 1.4× on all 6 PDEs`],
  ['[ASSUMPTION], rule', 'Pool 131,072 points', 'N ≥ R₀·4^D_max·n_child = 129,024 for the largest grid, so every child cell keeps ≥ 8 points'],
  ['[ASSUMPTION], swept', 'κ, β_E, β_p, η, batch 2,048, IC/BC weights', `**Notebook 15 (Section 3.18):** κ and η insensitive; β_E/β_p moderate (13–22%, need fresh seeds); batch 4,096 ${sv('H_B4096')} better, 1,024 ${sv('H_B1024')}; IC/BC weight 0.3 ${sv('H_w0.3')}. Defaults unchanged pending a fresh-seed check`],
  ['[OURS]', 'Split threshold, decision interval, persistence, warm-up, depth, cap, area weighting, split shape', 'Ablation (Section 3.12): area weighting essential; depth, threshold and decision interval on the flat part of the curve; others no effect']], [0.9, 1.8, 2.6], { size: 16 });
H2('Q2. Papers related to DREIS and to our approach');
P('See Section 1.3. In short: the DREIS paper names an adaptive grid as future work; adaptive Monte Carlo (VEGAS, MISER, Foam) already uses area-consistent cells and data-chosen binary splits; the closest PINN work is Trynda et al. (2025), read in full on 19 October: a refine-only FEM-style guiding mesh without DREIS-style probing, neighbour propagation, tempered weights or merging, so our three-point novelty claim stands (to our knowledge).');
H2('Q3. Does the implementation depend on the machine?');
B([`**All ${M.n_v2 - M.n_cpu} comparison runs of the final protocol (results/v2_all) ran on the same GPU type (Tesla T4)**, so every comparison is like-for-like; the ${M.n_cpu} further runs were the CPU hardware check.`,
  '**Same setup and seed give bit-identical results.** Stopped-and-resumed runs equal uninterrupted ones (tests T13, T28). Across Kaggle sessions too: notebook 12’s runs and the matching runs from earlier notebooks, made on other days and other T4 machines, have bit-identical logs up to the first grid split at step 5,000 (4 seeds checked).',
  '**Different hardware or thread counts change the last bits.** On CPU, 1 vs 4 threads differed by ~1e-7 relative over 400 steps (final error equal to 7 digits). Over a full run such differences can grow: E1 and E2 (identical mathematics, different code paths) ended ~25% apart on one seed. This is why every claim uses 5–15 paired seeds.',
  `**Notebook 16 (Section 3.19):** ${H16.n_ident}/${H16.n} reruns of C1q/C3q on another Kaggle T4, 18 days later with code ${H16.rows.C1q[0].code_h} instead of ${H16.rows.C1q[0].code_o}, are bit-identical to the originals in every logged evaluation; the rescue reproduces (${rw(H16.hw3)}). `,
  `**Different hardware (notebook 16, laptop CPU, seeds 2000–2002):** ${HC.n_ident}/${HC.n} runs identical to their T4 originals; the per-run difference is median ${pcd(HC.med)}, max ${pcd(HC.max)}, the size of a seed change. The coarse-start rescue holds (${rw(HC.hw3)} on CPU vs ${rw(HC.t4)} on T4). **Answer:** exactly reproducible on the same hardware type; on other hardware single runs move like seeds, but the paired multi-seed conclusions do not change.`,
  '**Wall-clock times depend on hardware** (a laptop CPU is 7–10× slower than a T4); we compare accuracy at a fixed number of iterations, which does not.']);
H2('Q4. Does the same method work for inverse problems?');
P('**Yes; tested in notebook 14 (Section 3.15).** DREIS and DG-DREIS only choose where the PDE residual is evaluated, and that term remains when a parameter such as ν is learned. On inverse Burgers (ν unknown, 2,000 noisy observations, 5 seeds) all three pre-registered rules held:');
B([`DREIS beats uniform sampling: ${ruv('I1_I0')} on u, ${rnu('I1_I0')} on ν.`,
  `Ours rescues a too-coarse 6×6 grid: ${ruv('I3q_I1q')} on u, ${rnu('I3q_I1q')} on ν.`,
  `Ours from 6×6 matches the paper grid (${ruv('I3q_I1')} on u) with ${Math.round(I14.I3q.cells)} instead of 625 cells.`,
  'The feared failure, a wrong early ν misleading the sampler, did not happen.',
  `**Identification (notebook 14b, Section 3.16):** after 40,000 Adam steps no method had identified ν (learned ν about 1.3–1.8× the true value, still decreasing). Finishing each run with L-BFGS identified ν to ${pc2(L14.ID3qL.gm_nu_err)}–${pc2(L14.I1qL.gm_nu_err)} with every sampler, with u error about ${e2(L14.I3qL.gm_u)}.`,
  `**But after L-BFGS the samplers no longer differ:** DREIS vs uniform ${ruvL('I1L_I0L')} on u (uniform slightly better), ours vs paper grid ${ruvL('I3qL_I1L')}. So for inverse problems the sampler speeds up the stochastic (Adam) phase but does not improve the final answer when the run is finished with L-BFGS. Residual-driven sampling has been used for inverse problems before (Mao & Meng 2023 on inverse Burgers; FI-PINNs; VW-PINNs).`]);
H2('Q5. Other PDEs');
const q5 = (s, k) => Q5[s][k] && Q5[s][k].ratio !== undefined ? rw(Q5[s][k]) : 'not run';
TBL(['PDE', 'DREIS vs uniform', 'Ours vs fixed, 2× coarser start', 'Ours vs fixed, 4× coarser start', 'Does resolution matter?'],
  S6.map(s => [NAME[s], q5(s, 'E1_E0'), q5(s, 'C3_C1'), q5(s, 'C3q_C1q'),
    { burgers: 'yes (fixed 6×6 1.71× worse)', schrodinger: 'mildly (1.14×)', kdv: `no (fixed 9×7 only ${Math.round(100 * (KP.E1_C1q.ratio - 1))}% behind the paper grid)`, allen_cahn: 'no', vcms_fl: 'no', vcms_sd: 'no' }[s]]),
  [1, 1, 1.2, 1.2, 1.4], { size: 16 });
P(`All six paper settings were tested, KdV now also from a 4× coarser grid (notebook 13b, Section 3.17). **Our method helps exactly where grid resolution matters for fixed DREIS** (Burgers 1.63×, Schrödinger 1.16×) **and is neutral elsewhere** (KdV ${f2(KP.C3q_C1q.ratio)}, Allen–Cahn, VCMS); it never clearly hurt. On KdV even the fixed 63-cell grid is within ${Math.round(100 * (KP.E1_C1q.ratio - 1))}% of the 1,080-cell paper grid, so there was nothing to rescue; the earlier hint of grid sensitivity (3 seeds) was seed noise. New PDEs with sharp local features remain an optional follow-up (Section 7.4).`);
H2('Q6. Merging of cells');
B([`**Tried and working mechanically.** From a 2× finer start, merging gives equal accuracy with 42% fewer cells on Burgers (${rw(M.nb10_F3m_vs_F3)}) and ${Math.round(100 * (1 - NB.F3m.leaves / NB.F3.leaves))}% fewer on Schrödinger (${rw(NBP.F3m_F3)}).`,
  '**It is a one-off coarsening:** 83–90% (Burgers) and 95–96% (Schrödinger) of merges happen by step 8,000, right after warm-up.',
  '**From a coarse start it can never fire:** in every saved grid of every C3q run, no complete group of sibling cells was ever all easy; the hottest sibling was typically 5–15× the average difficulty.',
  '**So merging saves cells, not error.**',
  `**Merging + direction-adaptive splitting (notebook 13):** ${rw(N13.merge.D3m)} vs merging alone with ${f2(N13.merge.D3m.cells / N13.merge.F3m.cells)}× the cells (${Math.round(N13.merge.D3m.cells)} vs ${Math.round(N13.merge.F3m.cells)}). The accuracy gain comes from the direction rule; the predicted extra cell saving (≤ 0.85×) did not happen because the run made twice as many splits.`]);

// ================================================================ APPENDIX
H1('Appendix');
H2('A. Experiment IDs');
TBL(['ID', 'Meaning'], [['E0', 'Uniform sampling'], ['E1', 'Fixed DREIS (paper method), paper grid'], ['E12a', 'E1 with sparse refresh K = 20'],
  ['E2', 'Our code with splitting off (must equal E1)'], ['E3', 'Ours (DG-DREIS) from the paper grid'], ['E4', 'Fixed DREIS, 2× finer grid'],
  ['E5', 'Naive dynamic grid (literal per-region rules)'], ['E6', 'Fixed DREIS with α matched to E5’s concentration'],
  ['C1 / C3', 'Fixed / ours from a 2× coarser grid'], ['C1q / C3q', 'Fixed / ours from a 4× coarser grid (Burgers 6×6, Schrödinger 6×5)'],
  ['M1', 'Fixed DREIS probing all regions each refresh'], ['C3c', 'C3q with full probe coverage'], ['E1R / M1R / C3cR', 'Probe reuse on E1 / M1 / C3c'],
  ['F1', 'Fixed DREIS, 4× finer grid (Burgers 100×100)'], ['F3 / F3m', 'Ours from the paper grid pre-split once (= 50×50 cells), without / with merging'],
  ['A_lit, A_cnt, A_adj, A_P1, A_warm0, A_D2, A_Lfree', 'Ablation (a): one component of our method changed (Section 3.12)'],
  ['A_th1.5, A_th3, A_KG100, A_KG2000, A_skm', 'Ablation (b): one split-rule setting changed'], ['A_b2x, A_b2t, A_b9', 'Ablation (c): 2 children along x, 2 along t, 9 children'],
  ['D3q / D3', 'C3q / E3 with direction-adaptive splitting (x, t or both per cell; notebook 12)'], ['D3m', 'F3m with direction-adaptive splitting (notebook 13)'],
  ['I0 / I1 / I1q / I3q / ID3q', 'Inverse Burgers versions of E0 / E1 / C1q / C3q / D3q (notebook 14)'], ['I0L / I1L / I1qL / I3qL / ID3qL', 'The same runs finished with L-BFGS polishing (notebook 14b)'],
  ['H_kap0.5 … H_w3', 'C3q with one untuned setting changed (notebook 15): κ, β_E, β_p, η, batch size, IC/BC weights'], ['HWT4_C1q / HWT4_C3q', 'C1q / C3q rerun on another GPU session, tagged by GPU type (notebook 16)'], ['HWCPU_C1q / HWCPU_C3q', 'C1q / C3q rerun on the laptop CPU, seeds 2000–2002 (notebook 16, HW2)'], ['T_a·_t·', 'P3b tuning grid (α, τ)']], [1.6, 4]);
H2('B. Frozen settings');
TBL(['Setting', 'Grid (paper)', 'Iterations', 'γ', 'λ_c'], [['Allen–Cahn', '40×40', '60k', '0.10', '0.23'], ['Burgers', '25×25', '40k', '0.30', '0'],
  ['KdV', '36×30', '100k', '0.15', '0.025'], ['Schrödinger', '25×20', '60k', '0.40', '0.025'], ['VCMS-FL', '26×24', '60k', '0.05', '0'], ['VCMS-SD', '36×28', '60k', '0.12', '0']],
  [1.2, 1, 1, 0.7, 0.7]);
P('Shared: B_R 200, B_P 1,500, ξ 0.3, K 1, α 1, τ 1, β_E 0.9, β_p 0.9, η 0.05, κ 1; ours: θ_split 2, persistence 2, K_G 500, warm-up 5,000, depth ≤ 2 (3 for 4×-coarse starts), ≥ 8 points per child, cell cap ≤ paper grid, 2×2 children per split (direction-adaptive variant: 4 strips per direction, 25% variance threshold, ≥ 64 probe points). Inverse problem: initial ν 0.05, learned as log ν with the network’s learning rate, 2,000 observations, noise 1% of std(u), data weight 1. L-BFGS polishing (notebook 14b): up to 5,000 iterations in chunks of 250, strong-Wolfe line search, history 50, 10,000 fixed residual points drawn from the source run’s final sampling distribution with its importance weights, stops when a chunk no longer lowers the loss.');
H2('C. Compute');
P(`${M.n_runs} runs, ${Math.round(M.run_hours)} GPU run-hours in total (each run timed individually), about ${Math.round(M.run_hours / 4)} Kaggle session-hours since four runs shared the two GPUs. Kaggle allows about 30 GPU-hours per week.`);
H2('D. Where everything is');
TBL(['Item', 'Location (in ~/Desktop/ML_Project)'], [['Method specification', 'complete_solution.docx'], ['Architecture', 'docs/ARCHITECTURE.md'],
  ['Code and tests', 'dreis_lab/, tests/'], ['Kaggle notebooks', 'notebooks/00–16, 10b, 13b, 14b'], ['Kaggle uploads', 'kaggle/dreis-lab-code.zip, kaggle/dreis-lab-data.zip, kaggle/results_prior_nb10.zip, kaggle/results_prior_nb12.zip, kaggle/results_prior_nb13.zip, kaggle/results_prior_nb14b.zip (contains the nb13 prior runs and the trained notebook-14 runs)'],
  ['Related work; review answers', 'docs/RELATED_WORK.md; docs/PROFESSOR_QA_OCT14.md'],
  ['All results', `results/v2_all (${M.n_v2} runs: ${M.n_v2 - M.n_cpu} on T4, ${M.n_cpu} on CPU), results/P3, results/P3b`], ['This report’s data and figures', 'report_build/']], [1.5, 3]);

// ================================================================ BUILD
const numbering = { config: [{ reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
  ...numRefs.map(r => ({ reference: r, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 320 } } } }] }))] };
const doc = new Document({
  creator: 'DREIS project', title: 'DREIS-PINN and Dynamic Grids: Project Report',
  styles: { default: { document: { run: { font: FONT, size: 20 } } },
    paragraphStyles: [
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { size: 30, bold: true, color: C.accent, font: FONT }, paragraph: { spacing: { before: 240, after: 140 }, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { size: 24, bold: true, color: C.accent, font: FONT }, paragraph: { spacing: { before: 200, after: 90 }, outlineLevel: 1, keepNext: true } },
      { id: 'Heading3', name: 'Heading 3', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { size: 21, bold: true, color: '333333', font: FONT }, paragraph: { spacing: { before: 140, after: 70 }, outlineLevel: 2, keepNext: true } }] },
  numbering,
  sections: [{ properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, bottom: 1200, left: 1440, right: 1440 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: 'DREIS-PINN and Dynamic Grids — Project Report', size: 16, color: '808080' })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: ['Page ', PageNumber.CURRENT], size: 16, color: '808080' })] })] }) },
    children: body }]
});
Packer.toBuffer(doc).then(b => { const out = path.join(HERE, '..', 'DREIS_Project_Report.docx'); fs.writeFileSync(out, b); console.log('wrote', out, b.length); });
