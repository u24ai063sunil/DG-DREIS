# Response strategy to the six critiques (18 Nov 2026)

Single place for the team: what we **reframe in writing** vs what we **answer with experiments**.
Process hygiene: [`RULE_REGISTRY.md`](RULE_REGISTRY.md).
Experiment stubs: [`NEXT_STEPS_PLAN.md`](NEXT_STEPS_PLAN.md) (notebooks 18–19).

## Default story

Strengthen the **robustness / measure-consistency** paper. Do **not** chase beating hand-tuned DREIS or matching Yu’s absolute errors / Schrödinger 4.23×.

## Critique map

| # | Critique | Strategy | Phase |
|---|----------|----------|-------|
| 1 | Doesn’t beat tuned DREIS (~0.97); benefit is less tuning | **Reframe.** Primary claim = measure consistency + coarse-start rescue. Front-load: no free lunch on the tuned grid; fixed DREIS is grid-sensitive (e.g. Burgers 6×6 is 1.68× worse). | A (writing) |
| 2 | Gains mostly Burgers + small Schrödinger; others neutral | **Reframe + experiment.** Treat KdV / Allen–Cahn / VCMS as **negative controls** (harmless when resolution does not matter). Add sharp Burgers + 2D Poisson peak (nb 19). | A + B |
| 3 | Many 5-seed results; failed/narrow rules; no public registration | **Process + selective seeds.** Use “rules fixed in notebook REPORT before run”; archive future rules in `RULE_REGISTRY.md` / Zenodo. Do not convert 1.045 vs 1.05 into wins. Extend load-bearing CIs (e.g. Schrödinger rescue) in Phase C. | A + C |
| 4 | All 1-D in space; 2^d cost untested | **Experiment (light).** One spatial-2D case in nb 19; prefer direction-adaptive / binary splits in the narrative; report cells + wall time; no general d-dim claim. | B |
| 5 | Inverse: no benefit after L-BFGS | **Reframe.** Claim **Adam-phase** sampler benefit only (1.37–1.44× on coarse). L-BFGS washes out sampler → Limitations. Harder inverse optional, not required. | A (+ optional later) |
| 6 | Repro ≠ Yu (e.g. Schrödinger 1.63× vs 4.23×); DREIS pub status | **Citation / repro hygiene.** Shared-protocol relative comparisons only; absolute errors / Yu ratios unmatched because training details unreported. Cite DREIS as preprint / as reported (SSRN). | A |

## What we will not promise

- Beating DREIS on the hand-tuned grid.
- Matching Yu’s absolute errors or published gain ratios under a different protocol.
- A full higher-d scaling study.
- Turning failed thresholds into wins after seeing results.

## Success criteria (end-to-end “fixed enough”)

- Primary claim matches evidence and answers #1 head-on (“Scope of claims” in the draft).
- ≥1 additional sharp/localised success beyond Burgers/Schrödinger (#2) — **needs nb 19**.
- ≥1 spatial-2D result with cost notes (#4) — **needs nb 19**.
- Key bold claims on ≥10 seeds where feasible (#3) — **Phase C**.
- Inverse section claims only Adam (#5) — **writing done in Phase A**.
- DREIS cite + repro gap explicit (#6) — **writing done in Phase A**.

## Phase D status (paper sync)

Writing claim stack is synced in `first_draft/main.tex` and `paper_final/main.tex` (robustness / negative controls / Adam-only inverse / REPORT-before-run / Yu repro gap). Tables still reflect completed runs only.

**Notebooks 18–20** (better settings; sharp Burgers + 2D Poisson; Schrödinger seed hygiene + archived direction-adaptive rules) are scaffolded in `dreis_lab` / notebooks and registered in [`RULE_REGISTRY.md`](RULE_REGISTRY.md), but **full Kaggle GPU runs are not finished**. Do **not** update result tables or invent numbers until those runs land; then refresh abstract/run counts and any new result paragraphs.
