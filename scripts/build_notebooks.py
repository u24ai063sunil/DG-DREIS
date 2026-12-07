"""Generates the Kaggle driver notebooks in notebooks/."""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "..", "notebooks")

SETUP = r'''# --- locate code + data (Kaggle datasets, or the local project when run on the laptop)
import glob, json, os, shutil, subprocess, sys, time
hits = glob.glob('/kaggle/input/**/dreis_lab/__init__.py', recursive=True)
if hits:
    CODE_SRC = os.path.dirname(os.path.dirname(hits[0]))
    DATA = os.path.dirname(glob.glob('/kaggle/input/**/burgers_shock.mat', recursive=True)[0])
    WORK = '/kaggle/working'
    CODE = os.path.join(WORK, 'code')
    shutil.copytree(CODE_SRC, CODE, dirs_exist_ok=True)
else:                                   # local run from notebooks/
    CODE = os.path.abspath('..'); DATA = os.path.join(CODE, 'data'); WORK = os.path.join(CODE, 'results')
sys.path.insert(0, CODE)
os.environ['PYTHONPATH'] = CODE + os.pathsep + os.environ.get('PYTHONPATH', '')
os.environ['DREIS_DATA'] = DATA
os.makedirs(WORK, exist_ok=True); os.chdir(WORK)
QUICK = os.environ.get('DREIS_QUICK') == '1'      # tiny sizes for local notebook testing
import dreis_lab, torch
print('dreis_lab', dreis_lab.__version__, '| code', CODE, '| data', DATA, '| work', WORK)
REQUIRED = '__REQ__'
assert tuple(map(int, dreis_lab.__version__.split('.'))) >= tuple(map(int, REQUIRED.split('.'))), (
    f'dreis-lab-code is version {dreis_lab.__version__}, this notebook needs >= {REQUIRED}: '
    'upload the latest kaggle/dreis-lab-code.zip as a New Version and select it in the Input panel')'''
SETUP_TEMPLATE = SETUP
SETUP = SETUP.replace('__REQ__', open(os.path.join(HERE, '..', 'dreis_lab', '__init__.py')).read().split('"')[1])


def setup_requiring(version):
    """SETUP cell with a fixed minimum code version (a notebook whose runs do not need later code changes)."""
    return SETUP_TEMPLATE.replace('__REQ__', version)


def md(s):
    return nbf.v4.new_markdown_cell(s)


def code(s):
    return nbf.v4.new_code_cell(s)


def write(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}}
    os.makedirs(NB, exist_ok=True)
    nbf.write(nb, os.path.join(NB, name))
    print("wrote", name)


QUICK_OVR = "dict(iterations=60, eval_every=30, ckpt_every=30, snapshot_every=30, batch_size=128, n_ic=32, n_bc=32, depth=2, width=16, n_pool=40_000, B_R=50, B_P=200)"

RESTORE = r'''# --- resume support: copy runs from previous versions of this notebook attached as inputs
from dreis_lab.runner import restore_from_inputs
if WORK.startswith('/kaggle'):
    restore_from_inputs(os.path.join(WORK, 'results', 'v2'))   # all protocol-v2 notebooks read from results/v2'''

write("00_setup.ipynb", [
    md("""# 00 — Setup, tests and GPU benchmark (Phase P1)

**Before running:** *Add Input* → attach the datasets **dreis-lab-code** and **dreis-lab-data**.
*Settings* → **Accelerator: GPU T4 ×2**. Internet is not needed.

Run with **Save Version → Save & Run All (Commit)** (about 15–25 min). When it finishes, open the
version's log and paste everything between `=== REPORT START ===` and `=== REPORT END ===` into the chat."""),
    code(SETUP),
    md("## 1. Environment"),
    code(r'''env = dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
           gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
           cpu_count=os.cpu_count())
print(json.dumps(env, indent=1))
if torch.cuda.is_available():
    print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv'],
                         capture_output=True, text=True).stdout)'''),
    md("## 2. Unit tests (CPU, ~30 s)"),
    code(r'''r = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-m', 'not slow', '--color=no', '-p', 'no:cacheprovider', os.path.join(CODE, 'tests')],
                   capture_output=True, text=True, cwd=CODE)
tests_summary = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-2000:]
print(r.stdout[-3000:] if r.returncode else tests_summary)'''),
    md("## 3. Seconds per step, one process per GPU (all settings × E0/E1/E3)"),
    code(r'''from dreis_lab.bench import MAIN_SETTINGS, bench, bench_concurrency, estimate_budget
dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
steps = 20 if QUICK else 300
bench(['burgers'], exps=('E1',), steps=20, data_dir=DATA, device=dev)          # warm-up (CUDA init)
t0 = time.time()
sps = bench(MAIN_SETTINGS if not QUICK else ['burgers'], steps=steps, data_dir=DATA, device=dev)
print(json.dumps(sps, indent=1), f'\n{time.time() - t0:.0f}s')'''),
    md("## 4. Concurrency: throughput with n runs sharing one GPU"),
    code(r'''conc = bench_concurrency((1, 2) if QUICK else (1, 2, 3, 4), steps=20 if QUICK else 400, data_dir=DATA, device=dev)
print(json.dumps(conc, indent=1))
best_n = max(conc, key=lambda n: conc[n]['throughput_steps_per_s'])
speedup = conc[best_n]['throughput_steps_per_s'] / conc[1]['throughput_steps_per_s']
print('best workers per GPU:', best_n, ' speedup:', round(speedup, 2))'''),
    md("## 5. Compute budget for the whole plan"),
    code(r'''n_dev = max(1, torch.cuda.device_count())
budget = estimate_budget(sps, speedup=speedup, n_devices=n_dev)
print(json.dumps(budget, indent=1))'''),
    md("## 6. REPORT (paste this block into the chat)"),
    code(r'''rep = dict(env=env, tests=tests_summary, s_per_step=sps, concurrency=conc, best_workers_per_gpu=best_n,
           speedup=round(speedup, 2), budget=budget)
json.dump(rep, open(os.path.join(WORK, 'p1_report.json'), 'w'), indent=1)
print('=== REPORT START ===')
print(json.dumps(rep, indent=1))
print('=== REPORT END ===')'''),
])


write("02_baseline.ipynb", [
    md("""# 02 — Reproduce the DREIS paper (Phase P3)

Runs **E0 Uniform**, **E1 DREIS (K=1)** and **E12a DREIS (K=20)** on all six settings, seed 2000, with the
default values (18 runs, about 2 h on GPU T4 ×2). Then compares against the paper's Tables 2–5.

**Inputs:** dreis-lab-code (latest version), dreis-lab-data. **Accelerator:** GPU T4 ×2.
Run with **Save Version → Save & Run All (Commit)**.

**If the session stops early:** open this notebook again → *Add Input* → *Your Work / Notebook Output* →
attach the previous version of this notebook → Save & Run All again. Finished runs are skipped and
unfinished ones resume from their last checkpoint.

**When it finishes:** paste the REPORT block into the chat, and download `results_P3.zip` from the
Output tab into `~/Desktop/ML_Project/results/`."""),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.bench import MAIN_SETTINGS
from dreis_lab.runner import run_batch, report, export_results
EXPS = ['E0', 'E1', 'E12a']
SETTINGS = ['burgers'] if QUICK else MAIN_SETTINGS
SEEDS = [2000]
OVR = dict(data_dir=DATA, out_dir=os.path.join(WORK, 'results'))
if QUICK:
    OVR.update(''' + QUICK_OVR + r''')
t0 = time.time()
cfgs = run_batch(EXPS, SETTINGS, SEEDS, workers_per_device=1 if QUICK else 2, **OVR)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, p3_tables
tables = p3_tables(load_runs(os.path.join(WORK, 'results')), settings=SETTINGS)
report(cfgs, title='P3 baseline reproduction', end=False)
print(tables)
print('=== REPORT END ===')
open(os.path.join(WORK, 'p3_report.txt'), 'w').write(tables)
export_results(os.path.join(WORK, 'results'), os.path.join(WORK, 'results_P3.zip'))'''),
])


write("03_tune.ipynb", [
    md("""# 03 — P3b: training-protocol fix and DREIS tuning (seed 1999)

Protocol v2: learning rate decays smoothly to 1% by the end of training (fixes the late-training
oscillation seen in P3). Tunes the paper's unreported DREIS values **alpha ∈ {1,2,3} × tau_max ∈ {0.5,1.0}**
on Burgers and VCMS-SD, plus Uniform with the new schedule: 14 runs, about 1.2 h on GPU T4 ×2.
Selection uses the **held-out PDE residual only** (never the reference solution); L2RE is shown for information.

**Inputs:** dreis-lab-code (latest version), dreis-lab-data. **Accelerator:** GPU T4 ×2.
Run with **Save Version → Save & Run All (Commit)**. To resume an interrupted run, attach the previous
version's output as an input and run again.

**When it finishes:** paste the REPORT block, and download `results_P3b.zip` from the version's Output."""),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.experiments import TUNE_IDS
from dreis_lab.runner import run_batch, report, export_results
EXPS = ['T_uniform'] + TUNE_IDS
SETTINGS = ['burgers'] if QUICK else ['burgers', 'vcms_sd']
SEEDS = [1999]
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
if QUICK:
    OVR.update(''' + QUICK_OVR + r''')
    EXPS = EXPS[:3]
t0 = time.time()
cfgs = run_batch(EXPS, SETTINGS, SEEDS, workers_per_device=1 if QUICK else 2, **OVR)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, tune_table
table = tune_table(load_runs(RES), settings=SETTINGS)
report(cfgs, title='P3b tuning', end=False)
print(table)
print('=== REPORT END ===')
open(os.path.join(WORK, 'p3b_report.txt'), 'w').write(table)
export_results(RES, os.path.join(WORK, 'results_P3b.zip'))'''),
])


write("04_main.ipynb", [
    md("""# 04 — Baseline rerun (protocol v2, tuned) + first test of our method

Frozen values from P3b: **alpha = 1, tau_max = 1.0**, learning rate decaying to 1%.

* **Part A (P3 rerun):** E0 Uniform, E1 DREIS K=1, E12a DREIS K=20 on all six settings, seed 2000 (18 runs).
* **Part B (P4):** E2 no-split regression, **E3 DG-DREIS (ours)**, E4 fixed 2x-finer grid, E5 literal V1 rules
  on VCMS-SD and Burgers, seed 2000 (8 runs).

26 runs, about 4 h on GPU T4 ×2. **Inputs:** dreis-lab-code (latest version), dreis-lab-data.
Run with **Save Version → Save & Run All (Commit)**. To resume, attach the previous version's output as an input.

**When it finishes:** paste the REPORT block and download `results_v2_main.zip` from the version's Output."""),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.bench import MAIN_SETTINGS
from dreis_lab.runner import run_batch, plan, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
A = (['E0', 'E1', 'E12a'], ['burgers'] if QUICK else MAIN_SETTINGS)
B = (['E2', 'E3', 'E4', 'E5'], ['burgers'] if QUICK else ['vcms_sd', 'burgers'])
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1)
t0 = time.time()
cfgs = plan(*A, [2000], **OVR) + plan(*B, [2000], **OVR)
run_batch(A[0] + B[0], sorted(set(A[1]) | set(B[1])), [2000], workers_per_device=1 if QUICK else 2,
          only=[(c.exp_id, c.setting) for c in cfgs], **OVR)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, p3_tables, p4_table
runs = load_runs(RES)
report(cfgs, title='v2 baseline + P4 main', end=False)
t3 = p3_tables(runs, settings=A[1]); t4 = p4_table(runs, settings=B[1])
print(t3); print(); print(t4)
print('=== REPORT END ===')
open(os.path.join(WORK, 'v2_main_report.txt'), 'w').write(t3 + '\\n\\n' + t4)
export_results(RES, os.path.join(WORK, 'results_v2_main.zip'))'''),
])


write("05_multiseed.ipynb", [
    md("""# 05 — Multi-seed test of the core comparison (seeds 2001–2004)

E0 Uniform, E1 DREIS, **E3 DG-DREIS (ours)**, E4 fixed 2x grid, E5 literal V1 on VCMS-SD and Burgers:
40 runs, about 4 h on GPU T4 ×2. Protocol v2, frozen values (alpha=1, tau=1).

**Inputs:** dreis-lab-code (latest version), dreis-lab-data, **and the output of your finished 04_main
notebook** (*Add Input → Your Work / Notebook Output → 04_main*). Its seed-2000 runs are copied in, so the
report covers 5 seeds. Run with **Save Version → Save & Run All (Commit)**.

**When it finishes:** paste the REPORT block and download `results_v2_multiseed.zip` from the version's Output."""),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.runner import run_batch, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
EXPS = ['E0', 'E1', 'E3', 'E4', 'E5']
SETTINGS = ['burgers'] if QUICK else ['vcms_sd', 'burgers']
SEEDS = [2001] if QUICK else [2001, 2002, 2003, 2004]
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1)
t0 = time.time()
cfgs = run_batch(EXPS, SETTINGS, SEEDS, workers_per_device=1 if QUICK else 2, **OVR)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, multiseed_table
runs = [r for r in load_runs(RES) if r['exp_id'] in EXPS and r['setting'] in SETTINGS]
report(cfgs, title='v2 multi-seed (new seeds)', end=False)
t = multiseed_table(runs, settings=SETTINGS, exps=EXPS)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'v2_multiseed_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_v2_multiseed.zip'))'''),
])


write("06_option1.ipynb", [
    md("""# 06 — Option 1: coarse-start test + concentration control (E6)

* **C1** fixed DREIS on a 2x coarser grid, **C3** our method from the same coarse start (cell budget capped at
  the paper grid's size), **E6** fixed DREIS with alpha matched to E5's concentration (Burgers 3.9, VCMS-SD 1.3).
* VCMS-SD and Burgers, seeds 2000–2004: 30 runs, about 3.5 h on GPU T4 ×2.
* Decision rules were fixed before running (printed in the report).

**Inputs:** dreis-lab-code (**version 0.2.0 or newer**; the first cell checks), dreis-lab-data,
and the outputs of **04_main** and **05_multiseed** (for E1/E3/E4/E5 comparisons).
Run with **Save Version → Save & Run All (Commit)**.

**When it finishes:** paste the REPORT block and download `results_option1.zip` from the version's Output."""),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.runner import run_batch, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
EXPS = ['C1', 'C3', 'E6']
SETTINGS = ['burgers'] if QUICK else ['vcms_sd', 'burgers']
SEEDS = [2000] if QUICK else [2000, 2001, 2002, 2003, 2004]
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1)
t0 = time.time()
cfgs = run_batch(EXPS, SETTINGS, SEEDS, workers_per_device=1 if QUICK else 2, **OVR)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, option1_report
runs = [r for r in load_runs(RES) if r['setting'] in SETTINGS]
report(cfgs, title='option 1 (new runs)', end=False)
t = option1_report(runs, settings=SETTINGS)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'option1_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_option1.zip'))'''),
])


write("07_coarse_all.ipynb", [
    md("""# 07 — Coarse-start test on the remaining settings + 4x-coarser Burgers

* **(a)** Allen–Cahn, Schrödinger, VCMS-FL, KdV: C1 (fixed, 2x coarser), C3 (ours from the coarse start) and
  E1 (paper grid), seeds 2000–2002. E1 seed 2000 is taken from the 04_main output.
* **(b)** Burgers from a **4x coarser** 6×6 grid: C1q (fixed) vs C3q (ours, depth 3, < 625 cells), seeds 2000–2004.
* 46 runs, about 5.5 h on GPU T4 ×2. Verdicts are computed automatically from rules fixed before the run.

**Inputs:** dreis-lab-code (**version 0.4.0+**; the first cell checks), dreis-lab-data, and the outputs of
**04_main**, **05_multiseed** and **06_option1**. Run with **Save Version → Save & Run All (Commit)**.

**When it finishes:** paste the REPORT block and download the Output (Download All) into `results/`."""),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
FOUR = ['allen_cahn', 'schrodinger', 'vcms_fl', 'kdv']
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1)
    cfgs = plan(['C1', 'C3', 'E1'], ['kdv'], [2000], **OVR) + plan(['C1q', 'C3q', 'E1'], ['burgers'], [2000], **OVR)
else:
    cfgs = (plan(['C1', 'C3'], FOUR, [2000, 2001, 2002], **OVR) + plan(['E1'], FOUR, [2001, 2002], **OVR)
            + plan(['C1q', 'C3q'], ['burgers'], [2000, 2001, 2002, 2003, 2004], **OVR))
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, option2_report
runs = load_runs(RES)
report(cfgs, title='notebook 07 (new runs)', end=False)
t = option2_report(runs)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb07_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb07.zip'))'''),
])


write("08_confirm.ipynb", [
    md("""# 08 — Confirmation, mechanism and generality

* **(a) Confirmation** on fresh seeds 2005–2009 (Burgers): C3q (ours from 6×6), E1 (paper grid), E4 (2x finer), C1q.
* **(b) Mechanism** (Burgers, seeds 2000–2004): M1 = fixed DREIS probing *every* region each refresh, same
  probe points. Does full probe coverage reproduce C3q's gain?
* **(c) Generality**: Schrödinger from a 4x coarser 6×5 grid, seeds 2000–2002.
* 31 runs, about 3 h on GPU T4 ×2. Verdicts are computed from rules fixed before the run.

**Inputs:** dreis-lab-code (**version 0.5.0+**), dreis-lab-data, and the outputs of **04_main**, **05_multiseed**
and **07_coarse_all**. Run with **Save Version → Save & Run All (Commit)**.

**When it finishes:** paste the REPORT block and download the Output (Download All) into `results/`."""),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1)
    cfgs = plan(['C3q', 'E1', 'M1'], ['burgers'], [2005], **OVR) + plan(['C3q'], ['schrodinger'], [2000], **OVR)
else:
    cfgs = (plan(['C1q', 'C3q', 'E4', 'E1'], ['burgers'], [2005, 2006, 2007, 2008, 2009], **OVR)
            + plan(['M1'], ['burgers'], [2000, 2001, 2002, 2003, 2004], **OVR)
            + plan(['C1q', 'C3q'], ['schrodinger'], [2000, 2001, 2002], **OVR))
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, option3_report
runs = load_runs(RES)
report(cfgs, title='notebook 08 (new runs)', end=False)
t = option3_report(runs)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb08_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb08.zip'))'''),
])


write("09_improve.ipynb", [
    md("""# 09 — Improvement candidates: probe coverage and probe reuse (Burgers, 10 seeds)

* **M1** (fixed DREIS, all regions probed): fresh seeds 2005–2009, to confirm last run's +26%.
* **C3c** ours from 6×6 + full coverage; **E1R / M1R / C3cR** = probe reuse (25% of each batch = the
  highest-residual probe points) on fixed, full-coverage fixed, and ours. Seeds 2000–2009.
* 45 runs, about 3.5–4 h on GPU T4 ×2. Verdicts are computed from rules fixed before the run
  (> 10% better than the paper's E1 AND better on at least 8 of 10 seeds).

**Inputs:** dreis-lab-code (**version 0.6.0+**), dreis-lab-data, and the outputs of **04_main**,
**05_multiseed**, **07_coarse_all** and **08_confirm** (for E1, C3q and M1 on the other seeds).
Run with **Save Version → Save & Run All (Commit)**.

**When it finishes:** paste the REPORT block and download the Output (Download All) into `results/`."""),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
ALL = list(range(2000, 2010))
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1)
    cfgs = plan(['M1', 'C3c', 'E1R', 'C3cR', 'M1R', 'E1'], ['burgers'], [2005], **OVR)
else:
    cfgs = plan(['M1'], ['burgers'], [2005, 2006, 2007, 2008, 2009], **OVR) + plan(['C3c', 'E1R', 'C3cR', 'M1R'], ['burgers'], ALL, **OVR)
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, option4_report
runs = load_runs(RES)
report(cfgs, title='notebook 09 (new runs)', end=False)
t = option4_report(runs)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb09_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb09.zip'))'''),
])


GRID_INPUTS = """**Inputs:** dreis-lab-code (**version 0.7.0+**; the first cell checks), dreis-lab-data, and **dreis-prior-results**
(upload `kaggle/results_prior_nb10.zip` once as a new Dataset with that name; it holds the earlier runs this study
reuses). Attaching the outputs of notebooks 04–08 instead works too. **Accelerator:** GPU T4 ×2.
Run with **Save Version → Save & Run All (Commit)**. To resume an interrupted session, also attach the previous
version's output and run again: finished runs are skipped, unfinished ones resume from their checkpoint."""

write("10_grid_sensitivity.ipynb", [
    md("""# 10 — Grid-sensitivity study, Burgers (coarse to too-fine, 10 seeds)

Does our method remove the need to hand-tune the grid, in **both** directions? Fixed DREIS and ours on Burgers,
seeds 2000–2009, from 6×6 up to 100×100:

| | 6×6 | 12×12 | 25×25 (paper) | 50×50 | 100×100 |
|---|---|---|---|---|---|
| fixed DREIS | C1q (have 10) | C1 (+5 new) | E1 (have 10) | E4 (have 10) | **F1 (10 new)** |
| ours, split only | C3q (have 10) | C3 (+5 new) | E3 (+5 new) | **F3 (10 new)** | — |
| ours + merging | | | | **F3m (10 new)** | |

F3/F3m start from the paper grid pre-split once (= 50×50 cells), so merging can coarsen easy regions back to the paper grid.
45 new runs, about 4 h on GPU T4 ×2. Verdicts S1–S4 are computed from rules fixed before the run (printed in the report).

""" + GRID_INPUTS + """

**When it finishes:** paste the REPORT block and download the Output (Download All) into `results/`."""),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
ALL, FRESH = list(range(2000, 2010)), list(range(2005, 2010))
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1)
    cfgs = plan(['F3', 'F3m', 'E1'], ['burgers'], [2005], **OVR)
else:
    cfgs = plan(['F3', 'F3m', 'F1'], ['burgers'], ALL, **OVR) + plan(['C1', 'C3', 'E3'], ['burgers'], FRESH, **OVR)
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, grid_sensitivity_report
runs = load_runs(RES)
report(cfgs, title='notebook 10 (new runs)', end=False)
t = grid_sensitivity_report(runs, settings=('burgers',))
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb10_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb10.zip'))'''),
])


write("10b_grid_schrodinger.ipynb", [
    md("""# 10b — Grid-sensitivity study, Schrödinger (5 seeds)

Same study as notebook 10 on a second PDE, seeds 2000–2004, grids 6×5 / 12×10 / 25×20 (paper) / 50×40:

* fill to 5 seeds: C1q, C1, E1, C3q, C3 (seeds 2003–2004; 2000–2002 come from dreis-prior-results)
* new: **E4** fixed 50×40, **E3** ours from the paper grid, **F3** ours from 50×40, **F3m** F3 + merging

30 new runs, about 7–7.5 h on GPU T4 ×2 (Schrödinger runs are ~4× longer than Burgers).

""" + GRID_INPUTS + """

**When it finishes:** paste the REPORT block and download the Output (Download All) into `results/`."""),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1)
    cfgs = plan(['F3m', 'E4'], ['schrodinger'], [2003], **OVR)
else:
    cfgs = (plan(['F3', 'F3m', 'E4', 'E3'], ['schrodinger'], [2000, 2001, 2002, 2003, 2004], **OVR)
            + plan(['C1q', 'C1', 'E1', 'C3q', 'C3'], ['schrodinger'], [2003, 2004], **OVR))
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, grid_sensitivity_report
runs = load_runs(RES)
report(cfgs, title='notebook 10b (new runs)', end=False)
t = grid_sensitivity_report(runs, settings=('schrodinger',))
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb10b_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb10b.zip'))'''),
])


write("11_ablation.ipynb", [
    md("""# 11 — Ablation study of our method (Burgers from the 6×6 start, seeds 2010–2014)

Which parts of DG-DREIS produce its rescue of a coarse grid (1.69× better than fixed 6×6, 10/10 seeds)?
Each variant changes **one** thing in C3q (ours from 6×6):

* **(a) components:** paper formulas instead of area weighting (A_lit), child mass by count (A_cnt), plain neighbour
  mean (A_adj), no persistence (A_P1), no warm-up (A_warm0), one level less depth (A_D2), no cell cap (A_Lfree)
* **(b) settings:** split threshold 1.5 / 3, grid-decision interval 100 / 2000, neighbour-softmax sign
* **(c) children per split ("why 4?"):** 2 along x (A_b2x), 2 along t (A_b2t), 3×3 = 9 (A_b9)

Plus C3q and fixed 6×6 (C1q) as references. All 17 configs on **new seeds 2010–2014** (C3q was lucky on 2000–2004
and unlucky on 2005–2009, so reusing either would bias the comparison). 85 runs, about 5–6 h on GPU T4 ×2.
Verdicts (MATTERS / BETTER / no effect) are computed from rules fixed before the run.

**Inputs:** dreis-lab-code (**version 0.8.0+**; the first cell checks) and dreis-lab-data. No earlier results needed.
**Accelerator:** GPU T4 ×2. Run with **Save Version → Save & Run All (Commit)**. To resume an interrupted session,
attach the previous version's output and run again.

**When it finishes:** paste the REPORT block and download the Output (Download All) into `results/`."""),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.experiments import ABLATIONS
from dreis_lab.runner import run_cfgs, plan, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
SEEDS = [2010, 2011, 2012, 2013, 2014]
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1)
    cfgs = plan(['C3q', 'A_b2x', 'A_b9'], ['burgers'], [2010], **OVR)
else:
    cfgs = plan(['C3q', 'C1q'] + list(ABLATIONS), ['burgers'], SEEDS, **OVR)
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, ablation_report
runs = load_runs(RES)
report(cfgs, title='notebook 11 (new runs)', end=False)
t = ablation_report(runs)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb11_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb11.zip'))'''),
])


write("12_direction_adaptive.ipynb", [
    md("""# 12 — Direction-adaptive splitting (Burgers 10 seeds, Schrödinger 5 seeds)

The ablation (notebook 11) showed that the split **direction** matters, not the number of children: halving only
along x matched the 2×2 quadtree on Burgers with 5× fewer cells, halving only along t was 1.5× worse. Here each hot
cell chooses for itself: its probe residuals are binned into 4 strips along x and 4 along t, and the cell is halved
along every axis whose between-strip variance is at least 1/4 of the stronger axis (both axes when similar; 2×2 when
there is no evidence). Depth is capped per axis, so the finest possible cell is the same as the quadtree's.

| PDE | from 4× coarser start | from the paper grid |
|---|---|---|
| Burgers (seeds 2000–2009) | **D3q** vs C3q (quadtree), C1q (fixed) | **D3** vs E3 (quadtree), E1 (fixed) |
| Schrödinger (seeds 2000–2004) | **D3q** vs C3q, C1q | **D3** vs E3, E1 |

30 new runs, about 4–4.5 h on GPU T4 ×2. The comparison runs come from **dreis-prior-results** (version with
`results_prior_nb12.zip`). Rules R1–R3 are fixed before the run and printed in the report.

**Inputs:** dreis-lab-code (**version 0.9.0+**; the first cell checks), dreis-lab-data, dreis-prior-results.
**Accelerator:** GPU T4 ×2. Run with **Save Version → Save & Run All (Commit)**. To resume an interrupted session,
attach the previous version's output and run again.

**When it finishes:** paste the REPORT block and download the Output (Download All) into `results/`."""),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1)
    cfgs = plan(['D3q', 'D3'], ['burgers'], [2000], **OVR)
else:
    # longest runs first so the two GPUs finish together
    cfgs = (plan(['D3q', 'D3'], ['schrodinger'], [2000, 2001, 2002, 2003, 2004], **OVR)
            + plan(['D3q', 'D3'], ['burgers'], list(range(2000, 2010)), **OVR))
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, direction_report
runs = load_runs(RES)
report(cfgs, title='notebook 12 (new runs)', end=False)
t = direction_report(runs)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb12_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb12.zip'))'''),
])


NB13_COMMON = """**Accelerator:** GPU T4 ×2. Run with **Save Version → Save & Run All (Commit)**. To resume an interrupted session,
attach the previous version's output and run again.

**When it finishes:** paste the REPORT block and download the Output (Download All) into `results/`."""

write("13_confirm_merge.ipynb", [
    md("""# 13 — Direction-adaptive splitting on fresh Burgers seeds, and merging + direction-adaptive splitting

Notebook 12 found direction-adaptive splitting ~10% more accurate than the quadtree on Burgers on all 20 paired runs
(D3q vs C3q 1.096, D3 vs E3 1.094), which was not predicted. Here this is checked on **fresh seeds 2010–2014**, never
used for direction-adaptive runs (C3q/C1q on these seeds exist from notebook 11). From the paper grid both D3 and E3
fill the same cell cap, so D3 vs E3 is an **equal-budget** comparison.

| part | runs | seeds |
|---|---|---|
| confirmation | **D3q, D3, E3, E1** (C3q, C1q reused) | 2010–2014 |
| merging + direction-adaptive | **D3m** = F3m (2× finer pre-split start, merging) with direction-adaptive splitting (F3, F3m reused) | 2000–2004 |

25 new runs, about 2–2.5 h on GPU T4 ×2. Rules C1–C3, M1–M2 are fixed before the run and printed in the report.

**Inputs:** dreis-lab-code (**version 0.10.0+**; the first cell checks), dreis-lab-data, dreis-prior-results (version
with `results_prior_nb13.zip`).
""" + NB13_COMMON),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1, merge=True, theta_merge=1.0, P_merge=1)
    cfgs = plan(['D3m'], ['burgers'], [2000], **OVR)
else:
    cfgs = (plan(['D3m'], ['burgers'], [2000, 2001, 2002, 2003, 2004], **OVR)
            + plan(['D3q', 'D3', 'E3', 'E1'], ['burgers'], [2010, 2011, 2012, 2013, 2014], **OVR))
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, confirm_report
runs = load_runs(RES)
report(cfgs, title='notebook 13 (new runs)', end=False)
t = confirm_report(runs)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb13_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb13.zip'))'''),
])


write("13b_kdv_coarse.ipynb", [
    md("""# 13b — KdV from the 4× coarser start (9×7 = 63 cells instead of the paper's 36×30 = 1,080)

On KdV the 2× coarser fixed grid was 1.25× worse than the paper grid (seeds 2000–2002), and ours from that start was
only slightly better (1.09, 2/3). Here the start is 4× coarser, where a fixed grid should clearly suffer:

| method | runs | seeds |
|---|---|---|
| **C1q** fixed DREIS on 9×7 | new | 2000–2004 |
| **C3q** ours (quadtree, depth 3, ≤ 1,077 cells) | new | 2000–2004 |
| **D3q** ours, direction-adaptive | new | 2000–2004 |
| E1 paper grid, C1, C3 (2× coarser) | reused | 2000–2002 |

15 new runs of 100k iterations, about 5–5.5 h on GPU T4 ×2. Rules K1–K3 are fixed before the run.

**Inputs:** dreis-lab-code (**version 0.10.0+**), dreis-lab-data, dreis-prior-results (version with
`results_prior_nb13.zip` or `results_prior_nb14b.zip`, which contains the same runs).
""" + NB13_COMMON),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1)
    cfgs = plan(['C1q', 'D3q'], ['kdv'], [2000], **OVR)
else:
    cfgs = plan(['C1q', 'C3q', 'D3q'], ['kdv'], [2000, 2001, 2002, 2003, 2004], **OVR)
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, kdv_report
runs = load_runs(RES)
report(cfgs, title='notebook 13b (new runs)', end=False)
t = kdv_report(runs)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb13b_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb13b.zip'))'''),
])


write("14_inverse_burgers.ipynb", [
    md("""# 14 — Inverse Burgers: learn the viscosity ν from noisy data

The viscosity is unknown: it is learned as log ν together with the network (initial guess 0.05, true 0.01/π ≈ 0.00318)
from **2,000 observations** of u at random points of the reference solution, with Gaussian noise of 1% of std(u).
Initial and boundary conditions are known. The samplers choose only where the PDE residual is evaluated, exactly as in
the forward problem; the observations are used in full at every step.

| method | sampler | start |
|---|---|---|
| **I0** | uniform | – |
| **I1** | fixed DREIS (paper) | 25×25 |
| **I1q** | fixed DREIS | 6×6 |
| **I3q** | ours (quadtree) | 6×6 |
| **ID3q** | ours, direction-adaptive | 6×6 |

Seeds 2000–2004, 25 runs, about 2–2.5 h on GPU T4 ×2. Metrics: u L2RE and relative error of ν (median of the last
20% of evaluations). Rules J1–J3 are fixed before the run.

**Inputs:** dreis-lab-code (**version 0.10.0+**; the first cell checks) and dreis-lab-data. No earlier results needed.
""" + NB13_COMMON),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.analysis import INVERSE_IDS
from dreis_lab.runner import run_cfgs, plan, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1, n_obs=200)
    cfgs = plan(['I0', 'I3q'], ['burgers'], [2000], **OVR)
else:
    cfgs = plan(list(INVERSE_IDS), ['burgers'], [2000, 2001, 2002, 2003, 2004], **OVR)
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, inverse_report
runs = load_runs(RES)
report(cfgs, title='notebook 14 (new runs)', end=False)
t = inverse_report(runs)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb14_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb14.zip'))'''),
])


write("14b_inverse_lbfgs.ipynb", [
    md("""# 14b — Inverse Burgers: L-BFGS polishing of the notebook-14 runs

In notebook 14 every method was still improving at step 40,000 and none identified ν (errors 42–79%). Here each of
the 25 trained runs is **continued with L-BFGS** (up to 5,000 iterations), as is standard for inverse PINNs (Raissi et
al.). The residual points are a fixed set of 10,000 drawn once from that run's **final sampling distribution**
(importance-weighted as in training), so the sampler acts through where the points lie. Observations, IC/BC and seeds
are unchanged.

| polished run | from notebook-14 run |
|---|---|
| I0L, I1L, I1qL, I3qL, ID3qL | I0, I1, I1q, I3q, ID3q (seeds 2000–2004) |

25 runs, roughly 1.5–3 h on GPU T4 ×2 (the L-BFGS stops early when the loss stops decreasing). Rules P1–P2 and
J1L–J3L are fixed before the run and printed in the report.

**Inputs:** dreis-lab-code (**version 0.11.0+**; the first cell checks), dreis-lab-data, dreis-prior-results (version
with `results_prior_nb14b.zip`, which contains the trained notebook-14 runs).
""" + NB13_COMMON),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.analysis import INVERSE_IDS
from dreis_lab.runner import run_cfgs, plan, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1, n_obs=200, lbfgs_iters=20, lbfgs_chunk=10, n_colloc=500)
    run_cfgs(plan(['I1'], ['burgers'], [2000], **OVR), workers_per_device=1)      # local stand-in for the source runs
    cfgs = plan(['I1L'], ['burgers'], [2000], **OVR)
else:
    missing = [e for e in INVERSE_IDS for sd in range(2000, 2005)
               if not os.path.exists(os.path.join(RES, e, 'burgers', f'seed{sd}', 'model_final.pth'))]
    assert not missing, f'{len(missing)} notebook-14 source runs missing: attach dreis-prior-results with results_prior_nb14b.zip'
    cfgs = plan([e + 'L' for e in INVERSE_IDS], ['burgers'], [2000, 2001, 2002, 2003, 2004], **OVR)
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, polish_report
runs = load_runs(RES)
report(cfgs, title='notebook 14b (new runs)', end=False)
t = polish_report(runs)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb14b_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb14b.zip'))'''),
])


write("15_sensitivity.ipynb", [
    md("""# 15 — Sensitivity of the untuned settings (answer to "how were the hyperparameters chosen")

Five settings were never tuned: κ (neighbour weighting), β_E and β_p (memory of energies and probabilities),
η (uniform floor), the batch size, and the IC/BC loss weights. Each is changed **one at a time** (halved/doubled or a
nearby value) on our main configuration C3q (Burgers from 6×6), seeds 2010–2014; the default C3q runs on these seeds
come from notebook 11 if `dreis-prior-results` is attached; otherwise this notebook also runs C3q.

| setting | default | variants |
|---|---|---|
| κ | 1 | 0.5, 2 |
| β_E | 0.9 | 0.8, 0.95 |
| β_p | 0.9 | 0.8, 0.95 |
| η | 0.05 | 0.02, 0.10 |
| batch size | 2048 | 1024, 4096 |
| IC/BC weights | 1 | 0.3, 3 |

60 runs, about 5 h on GPU T4 ×2. Verdicts (insensitive / MATTERS / BETTER) follow rules fixed before the run.

**Inputs:** dreis-lab-code (**version 0.12.0+**; the first cell checks), dreis-lab-data. Optional: dreis-prior-results
(version with `results_prior_nb14b.zip`) to reuse the notebook-11 C3q runs; if it is missing, C3q is run here.
""" + NB13_COMMON),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.experiments import SENSITIVITY
from dreis_lab.runner import run_cfgs, plan, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1)
    cfgs = plan(['H_kap2', 'H_B4096'], ['burgers'], [2010], **OVR)
else:
    cfgs = plan(['C3q'] + list(SENSITIVITY), ['burgers'], [2010, 2011, 2012, 2013, 2014], **OVR)
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, sensitivity_report
runs = load_runs(RES)
report(cfgs, title='notebook 15 (new runs)', end=False)
t = sensitivity_report(runs)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb15_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb15.zip'))'''),
])


write("16_hardware_check.ipynb", [
    md("""# 16 — Hardware check (answer to "does the implementation depend on the machine")

All earlier runs used Tesla T4 GPUs. This notebook reruns the main robust result, **C1q** (fixed 6×6) and **C3q**
(ours from 6×6) on Burgers seeds 2000–2004, on **whatever GPU the session has**, with configurations identical to the
originals. The runs are tagged by GPU (`HWP100_C3q`, `HWT4_C3q`, …), so several sessions never overwrite each other.

* **Run it with Accelerator = GPU P100** (the main check: different hardware). 10 runs, about 1.5–2 h on one P100.
* Optional: run it once more with GPU T4 ×2 (about 1 h) to test exact reproducibility on the same GPU type.

The report compares each run with its T4 original (bit-identical or not, size of the difference) and checks whether
the conclusion (ours beats the fixed 6×6 grid) holds on the new GPU. Rules are fixed before the run.

**Inputs:** dreis-lab-code (**version 0.12.0+**; the first cell checks), dreis-lab-data, dreis-prior-results (version
with `results_prior_nb14b.zip`, which contains the T4 originals).
""" + NB13_COMMON),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.experiments import gpu_tag, hardware_ids
from dreis_lab.runner import run_cfgs, plan, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
TAG = gpu_tag(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else 'CPU'
IDS = hardware_ids(TAG)
print('hardware tag:', TAG, '| run IDs:', IDS)
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1)
    cfgs = plan(IDS, ['burgers'], [2000], **OVR)
else:
    cfgs = plan(IDS, ['burgers'], [2000, 2001, 2002, 2003, 2004], **OVR)
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, hardware_report
runs = load_runs(RES)
report(cfgs, title=f'notebook 16 on {TAG} (new runs)', end=False)
t = hardware_report(runs)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, f'nb16_{TAG}_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, f'results_nb16_{TAG}.zip'))'''),
])


write("17_refinement_rules.ipynb", [
    md("""# 17 — Refinement rules from the professor's questions (2 Nov 2026)

**Q2 (useless splits where difficulty is uniform).** On KdV, 99% of the sibling families our method created had equal
energies, so those splits changed nothing. **G3q** = C3q plus two rules:
* split a hot cell only if its probes vary inside it (strip test);
* merge sibling families whose energies stay within 10% of each other.

**Q4 (a high residual is not always a useful update).** **L3q** = C3q with a sampling energy that mixes the energy level
with its recent decrease, so cells that stay hard without improving lose weight.

| runs | PDEs | seeds |
|---|---|---|
| **G3q** | KdV, Burgers, Schrödinger | 2000–2004 |
| **L3q** | Burgers, Schrödinger | 2000–2004 |
| C3q, C1q (reused) | KdV, Burgers, Schrödinger | 2000–2004 |

25 new runs, about 4.5–5 h on GPU T4 ×2. Rules H1, H2 and P1 are fixed before the run.

**Inputs:** dreis-lab-code (**version 0.13.0+**; the first cell checks), dreis-lab-data, dreis-prior-results (version
with `results_prior_nb17.zip`).
""" + NB13_COMMON),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1, gate_min=8, P_merge=1)
    cfgs = plan(['G3q', 'L3q'], ['burgers'], [2000], **OVR)
else:
    S5 = [2000, 2001, 2002, 2003, 2004]
    cfgs = plan(['G3q'], ['kdv', 'schrodinger', 'burgers'], S5, **OVR) + plan(['L3q'], ['schrodinger', 'burgers'], S5, **OVR)
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, refine_rules_report
runs = load_runs(RES)
report(cfgs, title='notebook 17 (new runs)', end=False)
t = refine_rules_report(runs)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb17_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb17.zip'))'''),
])


write("17b_churn_fix.ipynb", [
    md("""# 17b — Churn fix for the Q2 rule, confirmed on fresh seeds

In notebook 17 the Q2 rule (G3q: split only cells that vary inside, merge similar siblings) cut KdV cells to 0.44× at
equal accuracy, but it kept splitting and merging the same families back and forth (about 98 similarity merges per run).
**G4q** = G3q plus a cooldown: a family merged for similarity may not split again for 20 grid events (10,000 steps).

Confirmation uses **fresh seeds 2005–2009**, never used for these rules:

| runs | PDE | seeds |
|---|---|---|
| **G4q**, **C3q** | KdV | 2005–2009 |
| **G4q** (C3q, C1q reused) | Burgers | 2005–2009 |
| G3q (reused, for the churn baseline) | KdV | 2000–2004 |

15 new runs, about 3.5–4 h on GPU T4 ×2. Rules C1–C3 are fixed before the run.

**Inputs:** dreis-lab-code (**version 0.14.0+**; the first cell checks), dreis-lab-data, dreis-prior-results (version
with `results_prior_nb17bc.zip`).
""" + NB13_COMMON),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1, gate_min=8, P_merge=1)
    cfgs = plan(['G4q'], ['burgers'], [2005], **OVR)
else:
    F5 = [2005, 2006, 2007, 2008, 2009]
    cfgs = plan(['G4q', 'C3q'], ['kdv'], F5, **OVR) + plan(['G4q'], ['burgers'], F5, **OVR)
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, churn_report
runs = load_runs(RES)
report(cfgs, title='notebook 17b (new runs)', end=False)
t = churn_report(runs)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb17b_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb17b.zip'))'''),
])


write("17c_gradnorm.ipynb", [
    md("""# 17c — Sampling by the loss-gradient norm (Q4)

Notebook 17 showed that sampling by learning progress hurts (Burgers 0.79×, Schrödinger 0.88×). Here each cell is
sampled by the **size of the loss gradient** at its probe points, the variance-optimal choice for SGD (Katharopoulos &
Fleuret, ICML 2018).
* Every 5th energy refresh, the gradient norm at the probes is estimated by central differences along 2 random weight
  directions.
* Weights are restored exactly afterwards; the extra cost is about 4 residual evaluations of the probes every 5 steps.
* Split decisions still use the residual energy.

| runs | PDEs | seeds |
|---|---|---|
| **N3q** (C3q, C1q, L3q reused) | Burgers, Schrödinger | 2000–2004 |

10 new runs, about 2 h on GPU T4 ×2. Rule P2 is fixed before the run.

**Inputs:** dreis-lab-code (**version 0.14.0+**; the first cell checks), dreis-lab-data, dreis-prior-results (version
with `results_prior_nb17bc.zip`).
""" + NB13_COMMON),
    code(SETUP),
    code(RESTORE),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1, gn_every=2)
    cfgs = plan(['N3q'], ['burgers'], [2000], **OVR)
else:
    cfgs = plan(['N3q'], ['schrodinger', 'burgers'], [2000, 2001, 2002, 2003, 2004], **OVR)
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, gradnorm_report
runs = load_runs(RES)
report(cfgs, title='notebook 17c (new runs)', end=False)
t = gradnorm_report(runs)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb17c_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb17c.zip'))'''),
])


write("18_better_settings.ipynb", [
    md("""# 18 — Confirm better training settings on fresh seeds (2015–2019)

Notebook 15 found batch 4096, β_E 0.95 and β_p 0.8 each >10% better on 4/5 of seeds **2010–2014**, where the
default C3q had two bad seeds. This notebook re-checks those three variants on **never-used seeds 2015–2019**, then
builds C1q+/C3q+/D3q+ from **only** the settings that pass rule A1, and checks whether the coarse-start rescue and
direction-adaptive non-inferiority still hold.

| part | runs | meaning |
|---|---|---|
| 1 | C3q, H_B4096, H_bE0.95, H_bp0.8 × 5 seeds | is each setting really better? (20 runs) |
| 2 | C1q+, C3q+, D3q+ × 5 seeds | rescue / direction under confirmed settings only (15 runs) |

κ=2 is **not** re-tested (treated as noise). 35 runs, ~3 h on GPU T4 ×2. Rules A1–A4 are printed **before** any run.

**Inputs:** dreis-lab-code (**version 0.15.1+**), dreis-lab-data. Optional: dreis-prior-results (not required).
""" + NB13_COMMON),
    code(SETUP),
    code(RESTORE),
    md("## Rules (fixed before any run)"),
    code(r'''from dreis_lab.analysis import better_settings_rules
print('=== REPORT START ===')
print(better_settings_rules())
print('--- end of frozen rules; training starts next ---')'''),
    md("## Part 1 — setting confirmation"),
    code(r'''from dreis_lab.experiments import NB18_CANDIDATES
from dreis_lab.runner import run_cfgs, plan, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
S5 = [2015, 2016, 2017, 2018, 2019]
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1)
    part1 = plan(['C3q', 'H_B4096'], ['burgers'], [2015], **OVR)
else:
    part1 = plan(['C3q'] + list(NB18_CANDIDATES), ['burgers'], S5, **OVR)
t0 = time.time()
run_cfgs(part1, workers_per_device=1 if QUICK else 2)
print(f'part 1 finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Decide confirmed settings (A1) and register C1q+/C3q+/D3q+"),
    code(r'''from dreis_lab.analysis import load_runs, decide_confirmed
from dreis_lab.experiments import register_improved
runs = load_runs(RES)
confirmed = decide_confirmed(runs, seeds=S5 if not QUICK else [2015])
print('A1 confirmed:', confirmed or '(none)')
plus_ids = register_improved(confirmed)
print('registered', plus_ids, 'with overrides from', confirmed)'''),
    md("## Part 2 — rescue check under improved settings"),
    code(r'''if QUICK:
    part2 = plan(['C1q+', 'C3q+'], ['burgers'], [2015], **OVR)
else:
    part2 = plan(['C1q+', 'C3q+', 'D3q+'], ['burgers'], S5, **OVR)
t0 = time.time()
run_cfgs(part2, workers_per_device=1 if QUICK else 2)
print(f'part 2 finished in {(time.time() - t0) / 60:.1f} min')
cfgs = part1 + part2'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import better_settings_report
runs = load_runs(RES)
report(cfgs, title='notebook 18 (new runs)', end=False)
t = better_settings_report(runs, seeds=S5 if not QUICK else [2015], confirmed=confirmed)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb18_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb18.zip'))'''),
])


write("19_sharp_localised.ipynb", [
    md("""# 19 — Sharp / localised PDEs (sharper Burgers + 2D Poisson peak)

Tests whether the method helps **more** where difficulty is sharper or more concentrated.

| PDE | why | reference |
|---|---|---|
| **burgers_sharp** (ν/2 = 0.005/π) | same shock, 2× thinner; favours x-only / direction-adaptive | exact Cole–Hopf (log-space quadrature; matches the public Burgers data to 4e-11) |
| **poisson_peak** (−Δu = f, u=exp(−r²/ε), ε=0.005) on [−1,1]² | localised in *both* spatial axes; prefer direction-adaptive so children stay binary when one axis dominates | exact by construction |

| run | per PDE × 5 seeds (2000–2004) |
|---|---|
| E0 uniform | 5 |
| E1 fixed 25×25 | 5 |
| C1q fixed 6×6 | 5 |
| C3q ours from 6×6 | 5 |
| D3q direction-adaptive | 5 |

50 runs (~4 h on T4 ×2). Burgers 40k steps; Poisson 20k.

**Change made before any run (19 Nov):** the viscosity is ν/2, not ν/4. A CPU pilot (seed 2000, 10k steps) showed the
PINN does not train at ν/4 with either fixed DREIS (L2RE 0.41) or ours (0.40); at ν/2 fixed DREIS reached 0.061 and was
still falling. The 2-D Poisson pilot trained normally (0.057 at 10k). The rules B1–B5 are unchanged.
Rules B1–B5 are printed before any GPU run. Poisson 25×25 is our choice (paper has no grid).

**Inputs:** dreis-lab-code (**version 0.15.1+**), dreis-lab-data.
""" + NB13_COMMON),
    code(SETUP),
    code(RESTORE),
    md("## Rules (fixed before any run)"),
    code(r'''from dreis_lab.analysis import sharp_pde_rules
print('=== REPORT START ===')
print(sharp_pde_rules())
print('--- end of frozen rules ---')'''),
    md("## CPU check — Sharp Burgers E1 for 5k steps (PINN must train)"),
    code(r'''from dreis_lab.experiments import get_config
from dreis_lab.trainer import train
os.environ.setdefault('DREIS_REF_CACHE', os.path.join(WORK, 'ref_cache'))
chk = get_config('E1', 'burgers_sharp', 2000, data_dir=DATA,
                 out_dir=os.path.join(WORK, 'results', 'cpu_check'),
                 iterations=5000 if not QUICK else 60, device='cpu',
                 eval_every=1000 if not QUICK else 30, ckpt_every=5000, snapshot_every=5000,
                 batch_size=512 if not QUICK else 128, n_pool=40_000 if QUICK else 131_072)
res = train(chk)
print('CPU check L2RE', res['final']['l2re'], 'finite?', __import__('math').isfinite(res['final']['l2re']))
assert __import__('math').isfinite(res['final']['l2re']), 'Sharp Burgers E1 failed to produce a finite L2RE' '''),
    md("## GPU runs"),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
S5 = [2000, 2001, 2002, 2003, 2004]
IDS = ['E0', 'E1', 'C1q', 'C3q', 'D3q']
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1)
    cfgs = plan(['E1', 'C3q'], ['burgers_sharp', 'poisson_peak'], [2000], **OVR)
else:
    cfgs = plan(IDS, ['burgers_sharp', 'poisson_peak'], S5, **OVR)
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, sharp_pde_report
runs = load_runs(RES)
report(cfgs, title='notebook 19 (new runs)', end=False)
t = sharp_pde_report(runs, seeds=S5 if not QUICK else [2000])
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb19_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb19.zip'))'''),
])


write("20_seed_hygiene.ipynb", [
    md("""# 20 — Seed hygiene (Schrödinger rescue → 10 seeds; archived direction-adaptive rules)

**Phase C.** Extends the load-bearing Schrödinger coarse-start comparison (C3q vs C1q) from 5 seeds to **10**, and
archives the direction-adaptive confirmation thresholds so they cannot be silently moved.

| runs | PDE | seeds | notes |
|---|---|---|---|
| C1q, C3q | Schrödinger | **2005–2009** (new) | pooled with existing 2000–2004 → 10 seeds |
| (reused) | Schrödinger | 2000–2004 | attach dreis-prior-results if available |

Rules S1–S2 and the archived direction-adaptive C1–C3 text are printed **before** any run. The historical
direction-adaptive confirmation miss (~1.045 vs 1.05) stays a miss; any new primary metric must be registered
separately (see `docs/RULE_REGISTRY.md`).

~10 new runs, ~2–2.5 h on GPU T4 ×2 (60k steps each).

**Inputs:** dreis-lab-code (**version 0.15.1+**), dreis-lab-data, optional dreis-prior-results with prior Schrödinger
C1q/C3q seeds 2000–2004.
""" + NB13_COMMON),
    code(SETUP),
    code(RESTORE),
    md("## Rules (fixed / archived before any run)"),
    code(r'''from dreis_lab.analysis import seed_hygiene_rules
print('=== REPORT START ===')
print(seed_hygiene_rules())
print('--- end of frozen / archived rules; training starts next ---')'''),
    md("## Runs — Schrödinger C1q/C3q on fresh seeds 2005–2009"),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
F5 = [2005, 2006, 2007, 2008, 2009]
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1)
    cfgs = plan(['C1q', 'C3q'], ['schrodinger'], [2005], **OVR)
else:
    cfgs = plan(['C1q', 'C3q'], ['schrodinger'], F5, **OVR)
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, seed_hygiene_report
runs = load_runs(RES)
report(cfgs, title='notebook 20 (new runs)', end=False)
t = seed_hygiene_report(runs)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb20_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb20.zip'))'''),
])


write("21_grid_family.ipynb", [
    md("""# 21 — Many starting grids on Burgers (professor's suggestion 3)

Our claim is that DG-DREIS removes the grid search. Here fixed DREIS and ours run on **eight** starting grids with
the same seeds (2000–2004), and we report the average, the worst grid and the spread between best and worst.

| grid | cells | why | runs |
|---|---|---|---|
| 6×6, 12×12, 25×25 | 36 / 144 / 625 | standard grids (existing runs; attach the prior zip, else they are re-run) | C1q/C3q, C1/C3, E1/E3 |
| 6×6, 12×12, 25×25 **shifted** by half a cell in x and t | 49 / 169 / 676 | the shock (x = 0) falls inside a cell on 6×6 and 12×12, onto an edge on 25×25 | G6s, G12s, G25s |
| **16×8**, **8×16** | 128 | stretched: fine across the shock, or fine in time | G16x8, G8x16 |

Suffix `_1` = fixed DREIS, `_3` = ours. Shifted grids have half-width cells at the domain edges, so fixed DREIS uses
area weights there (identical to DREIS on equal cells). Our cell caps and depths follow the nearest existing start.

**Runs:** 50 new (~4–4.5 h on T4 ×2). Without the prior zip: 80 (~6.5–7 h).

**Inputs:** dreis-lab-code (**version 0.16.0+**), dreis-lab-data, and optionally **dreis-nb21-prior**
(`kaggle/results_prior_nb21.zip`: the 30 standard-grid runs).
""" + NB13_COMMON),
    code(setup_requiring("0.16.0")),   # nb 21 needs only the grid shift (0.16.0); later code does not change its runs
    code(RESTORE),
    md("## Rules (fixed before any run)"),
    code(r'''from dreis_lab.analysis import grid_family_rules
print('=== REPORT START ===')
print(grid_family_rules())
print('--- end of frozen rules; training starts next ---')'''),
    md("## Runs"),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
from dreis_lab.experiments import NB21_IDS, NB21_FAMILY
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
S5 = [2000, 2001, 2002, 2003, 2004]
BASE = [x for g in ('6x6', '12x12', '25x25') for x in NB21_FAMILY[g]]
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', k_warm=0, K_G=20, theta_split=1.0, P_split=1)
    cfgs = plan(['G6s_1', 'G6s_3', 'G16x8_3'], ['burgers'], [2000], **OVR)
else:
    cfgs = plan(NB21_IDS, ['burgers'], S5, **OVR) + plan(BASE, ['burgers'], S5, **OVR)
done = sum(os.path.exists(os.path.join(RES, c.exp_id, c.setting, f'seed{c.seed}', 'final.json')) for c in cfgs)
print(f'{done} of {len(cfgs)} runs already present (prior zip / earlier versions)')
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, grid_family_report
runs = load_runs(RES)
report(cfgs, title='notebook 21', end=False)
t = grid_family_report(runs, seeds=S5 if not QUICK else [2000])
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb21_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb21.zip'))'''),
])


write("22_baselines.ipynb", [
    md("""# 22 — Baselines beyond DREIS (professor's suggestion 4)

| run | what | settings |
|---|---|---|
| **BQ** | quasi-random Hammersley points, fixed for the whole run | 2,048 points (= batch), plain mean (Wu et al. 2023, Sec. 2.2.1) |
| **BR** | RAD, residual-based adaptive distribution | p ∝ \\|r\\|/mean\\|r\\| + 1, 2,048 points redrawn every 2,000 steps from the 131k pool (Wu et al. 2023, Eq. 2; their Burgers setting) |
| E0, E1, C1q, C3q | uniform, fixed DREIS (paper grid / 6×6), ours from 6×6 | existing runs (attach the prior zip, else re-run) |

PDEs: Burgers, Sharp Burgers (ν/2), Schrödinger; seeds 2000–2004. **New runs:** 30 + 4 (uniform on Schrödinger),
~4 h on T4 ×2. Without the prior zip: +55 runs.

**Inputs:** dreis-lab-code (**version 0.16.1+**), dreis-lab-data, optionally **dreis-nb22-prior**
(`kaggle/results_prior_nb22.zip`).
""" + NB13_COMMON),
    code(SETUP),
    code(RESTORE),
    md("## Rules (fixed before any run)"),
    code(r'''from dreis_lab.analysis import baseline_rules
print('=== REPORT START ===')
print(baseline_rules())
print('--- end of frozen rules; training starts next ---')'''),
    md("## Runs"),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
from dreis_lab.experiments import NB22_IDS
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
S5 = [2000, 2001, 2002, 2003, 2004]
PDES = ['burgers', 'burgers_sharp', 'schrodinger']
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', rad_every=20)
    cfgs = plan(NB22_IDS, ['burgers'], [2000], **OVR)
else:
    cfgs = plan(NB22_IDS + ['E0', 'E1', 'C1q', 'C3q'], PDES, S5, **OVR)
done = sum(os.path.exists(os.path.join(RES, c.exp_id, c.setting, f'seed{c.seed}', 'final.json')) for c in cfgs)
print(f'{done} of {len(cfgs)} runs already present (prior zip / earlier versions)')
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, baseline_report
runs = load_runs(RES)
report(cfgs, title='notebook 22', end=False)
t = baseline_report(runs, seeds=S5 if not QUICK else [2000], settings=PDES if not QUICK else ['burgers'])
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb22_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb22.zip'))'''),
])


write("22b_rad_matched.ipynb", [
    md("""# 22b — RAD matched to our training protocol (follow-up to notebook 22)

Notebook 22's RAD (BR) held a set of 2,048 points for 2,000 Adam steps. Wu et al. train each set with L-BFGS and
exact initial/boundary conditions; in our Adam-only protocol BR was 6× worse than uniform sampling on Burgers.

| run | what | settings |
|---|---|---|
| **BRs** | RAD density (Wu et al. 2023, Eq. 2, k = c = 1), fresh batch every step | density recomputed on the 131k pool every 100 steps (~1,300 residual evaluations per step; DREIS probes 1,500); 2,048 points drawn from it each step, plain mean |
| E0, E1, C1q, C3q, BR | uniform, fixed DREIS (paper grid / 6×6), ours from 6×6, notebook-22 RAD | existing runs (attach the prior zip, else re-run) |

PDEs: Burgers, Sharp Burgers (ν/2), Schrödinger; seeds 2000–2004. **New runs:** 15, ~2.5 h on T4 ×2.
Without the prior zip: +75 runs.

**Inputs:** dreis-lab-code (**version 0.16.2+**), dreis-lab-data, optionally **dreis-nb22b-prior**
(`kaggle/results_prior_nb22b.zip`).
""" + NB13_COMMON),
    code(SETUP),
    code(RESTORE),
    md("## Rules (fixed before any run)"),
    code(r'''from dreis_lab.analysis import rad_stream_rules
print('=== REPORT START ===')
print(rad_stream_rules())
print('--- end of frozen rules; training starts next ---')'''),
    md("## Runs"),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
from dreis_lab.experiments import NB22B_IDS
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
S5 = [2000, 2001, 2002, 2003, 2004]
PDES = ['burgers', 'burgers_sharp', 'schrodinger']
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', rad_every=20)
    cfgs = plan(NB22B_IDS, ['burgers'], [2000], **OVR)
else:
    cfgs = plan(NB22B_IDS + ['E0', 'E1', 'C1q', 'C3q', 'BR'], PDES, S5, **OVR)
done = sum(os.path.exists(os.path.join(RES, c.exp_id, c.setting, f'seed{c.seed}', 'final.json')) for c in cfgs)
print(f'{done} of {len(cfgs)} runs already present (prior zip / earlier versions)')
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, rad_stream_report
runs = load_runs(RES)
report(cfgs, title='notebook 22b', end=False)
t = rad_stream_report(runs, seeds=S5 if not QUICK else [2000], settings=PDES if not QUICK else ['burgers'])
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb22b_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb22b.zip'))'''),
])


write("23_benefit_staleness.ipynb", [
    md("""# 23 — Benefit-ranked splitting and the probe-staleness bonus (professor's suggestions 1–2)

| run | what | where |
|---|---|---|
| **C3b** | ours from 6×6; each grid event adds as many cells as the hot rule would, but picks leaves and split shape (x half, t half, 2×2) by estimated benefit per added cell | Burgers, Sharp Burgers, Schrödinger |
| **E4s, F1s, F3s** | fixed 50×50, fixed 100×100, ours from 50×50, each + staleness bonus (leaves unprobed ≥ 10 steps probed first, ≤ 25% of the 200 probed leaves) | E4s/F3s on Burgers and Schrödinger, F1s on Burgers |
| C3q, D3q, E1, E4, F1, F3 | existing runs (attach the prior zip, else re-run) | |

Seeds 2000–2004. **New runs:** 40 (15 + 25), ~5.5 h on T4 ×2. Without the prior zip: +70 runs.

**Inputs:** dreis-lab-code (**version 0.17.0+**), dreis-lab-data, optionally **dreis-nb23-prior**
(`kaggle/results_prior_nb23.zip`).
""" + NB13_COMMON),
    code(SETUP),
    code(RESTORE),
    md("## Rules (fixed before any run)"),
    code(r'''from dreis_lab.analysis import nb23_rules
print('=== REPORT START ===')
print(nb23_rules())
print('--- end of frozen rules; training starts next ---')'''),
    md("## Runs"),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
from dreis_lab.analysis import NB23_BEN_PDES, NB23_STALE_PAIRS
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
S5 = [2000, 2001, 2002, 2003, 2004]
if QUICK:
    OVR.update(''' + QUICK_OVR + r''')
    cfgs = plan(['C3b', 'E4s'], ['burgers'], [2000], **OVR)
else:
    cfgs = plan(['C3b'], list(NB23_BEN_PDES), S5, **OVR)                       # new: benefit-ranked splits
    for e, s in NB23_STALE_PAIRS:
        cfgs += plan([e + 's'], [s], S5, **OVR)                                 # new: staleness bonus
    cfgs += plan(['C3q', 'D3q', 'E1'], list(NB23_BEN_PDES), S5, **OVR)         # existing (prior zip)
    for e, s in NB23_STALE_PAIRS:
        cfgs += plan([e], [s], S5, **OVR)
    cfgs += plan(['E1'], ['schrodinger'], S5, **OVR)
    seen = set(); cfgs = [c for c in cfgs if (c.exp_id, c.setting, c.seed) not in seen and not seen.add((c.exp_id, c.setting, c.seed))]
done = sum(os.path.exists(os.path.join(RES, c.exp_id, c.setting, f'seed{c.seed}', 'final.json')) for c in cfgs)
print(f'{done} of {len(cfgs)} runs already present (prior zip / earlier versions)')
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, nb23_report
runs = load_runs(RES)
report(cfgs, title='notebook 23', end=False)
if QUICK:
    t = nb23_report(runs, seeds=[2000], ben_pdes=['burgers'], stale_pairs=[('E4', 'burgers')])
else:
    t = nb23_report(runs, seeds=S5)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb23_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb23.zip'))'''),
])


write("24_hadaptive.ipynb", [
    md("""# 24 — h-adaptive collocation baseline (Trynda et al. 2025; professor's suggestion 4)

Transcribed from the paper (J. Comput. Sci. 91, 102684): every 1,000 steps the guiding mesh restarts from the coarse
mesh and breaks (2×2 at the midpoint) every element whose mean squared residual exceeds 10⁻³, until none does or
depth 3 is reached; elements are drawn with probability ∝ their residual L2 norm, points uniformly inside.

| run | what | settings |
|---|---|---|
| **BH** | h-adaptive as published | population of 2,048 points held between adaptations, adapted every 1,000 steps, plain mean |
| **BHs** | same density, our protocol | fresh batch of 2,048 every step, adapted every 100 steps (~1,300 residual evaluations per step) |
| E0, E1, C1q, C3q, BR, BRs | uniform, fixed DREIS (paper grid / 6×6), ours from 6×6, RAD (nb 22/22b) | existing runs (attach the prior zip, else re-run) |

Both start from the same coarse grid as ours (6×6 Burgers, 6×5 Schrödinger). PDEs: Burgers, Sharp Burgers (ν/2),
Schrödinger; seeds 2000–2004. **New runs:** 30, ~5 h on T4 ×2. Without the prior zip: +90 runs.

**Inputs:** dreis-lab-code (**version 0.18.0+**), dreis-lab-data, optionally **dreis-nb24-prior**
(`kaggle/results_prior_nb24.zip`).
""" + NB13_COMMON),
    code(SETUP),
    code(RESTORE),
    md("## Rules (fixed before any run)"),
    code(r'''from dreis_lab.analysis import nb24_rules
print('=== REPORT START ===')
print(nb24_rules())
print('--- end of frozen rules; training starts next ---')'''),
    md("## Runs"),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
from dreis_lab.experiments import NB24_IDS
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
S5 = [2000, 2001, 2002, 2003, 2004]
PDES = ['burgers', 'burgers_sharp', 'schrodinger']
if QUICK:
    OVR.update(''' + QUICK_OVR + r''', bh_every=10)
    cfgs = plan(NB24_IDS, ['burgers'], [2000], **OVR)
else:
    cfgs = plan(NB24_IDS + ['E0', 'E1', 'C1q', 'C3q', 'BR', 'BRs'], PDES, S5, **OVR)
done = sum(os.path.exists(os.path.join(RES, c.exp_id, c.setting, f'seed{c.seed}', 'final.json')) for c in cfgs)
print(f'{done} of {len(cfgs)} runs already present (prior zip / earlier versions)')
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, nb24_report
runs = load_runs(RES)
report(cfgs, title='notebook 24', end=False)
t = nb24_report(runs, seeds=S5 if not QUICK else [2000], settings=PDES if not QUICK else ['burgers'])
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb24_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb24.zip'))'''),
])


write("25_repro_seeds.ipynb", [
    md("""# 25 — Reproduction on 5 seeds (professor's critique 6 of 18 Nov)

Uniform sampling (E0) and fixed DREIS on the paper grid (E1) on KdV, Allen–Cahn and VCMS-FL, seeds 2000–2004. These
rows of Table `tab:repro` were one seed. A 2-D ring-front rescue test was piloted and dropped before the rules (see the
rules printout).

**New runs:** 18, ~4–5 h on T4 ×2 (the KdV runs are the longest). Without the prior zip: +12.

**Inputs:** dreis-lab-code (**version 0.19.0+**), dreis-lab-data, optionally **dreis-nb25-prior**
(`kaggle/results_prior_nb25.zip`).
""" + NB13_COMMON),
    code(SETUP),
    code(RESTORE),
    md("## Rules (fixed before any run)"),
    code(r'''from dreis_lab.analysis import nb25_rules
print('=== REPORT START ===')
print(nb25_rules())
print('--- end of frozen rules; training starts next ---')'''),
    md("## Runs"),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
from dreis_lab.experiments import NB25_REPRO_PDES, NB25_REPRO_IDS
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
S5 = [2000, 2001, 2002, 2003, 2004]
if QUICK:
    OVR.update(''' + QUICK_OVR + r''')
    cfgs = plan(['E0', 'E1'], ['allen_cahn'], [2000], **OVR)
else:
    cfgs = plan(NB25_REPRO_IDS, NB25_REPRO_PDES, S5, **OVR)
done = sum(os.path.exists(os.path.join(RES, c.exp_id, c.setting, f'seed{c.seed}', 'final.json')) for c in cfgs)
print(f'{done} of {len(cfgs)} runs already present (prior zip / earlier versions)')
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, nb25_report
runs = load_runs(RES)
report(cfgs, title='notebook 25', end=False)
t = nb25_report(runs, seeds=S5 if not QUICK else [2000], repro=NB25_REPRO_PDES if not QUICK else ['allen_cahn'])
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb25_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb25.zip'))'''),
])


write("26_sharp_fresh_seeds.ipynb", [
    md("""# 26 — Sharp Burgers rescue on 10 fresh seeds (professor's review of 6 Dec)

Fixed DREIS on the paper grid (E1), fixed DREIS on 6×6 (C1q) and ours from 6×6 (C3q) on Sharp Burgers, seeds
2015–2024 (never used before). Rules RC1–RC3 were committed to git before this run.

**New runs:** 30, ~2–2.5 h on T4 ×2. No prior zip needed.

**Inputs:** dreis-lab-code (**version 0.20.0+**), dreis-lab-data.
""" + NB13_COMMON),
    code(setup_requiring('0.20.0')),
    code(RESTORE),
    md("## Rules (fixed before any run)"),
    code(r'''from dreis_lab.analysis import nb26_rules
print('=== REPORT START ===')
print(nb26_rules())
print('--- end of frozen rules; training starts next ---')'''),
    md("## Runs"),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
from dreis_lab.experiments import NB26_IDS, NB26_SETTING, NB26_SEEDS
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
if QUICK:
    OVR.update(''' + QUICK_OVR + r''')
    SEEDS = [2015, 2016]
else:
    SEEDS = NB26_SEEDS
cfgs = plan(NB26_IDS, [NB26_SETTING], SEEDS, **OVR)
done = sum(os.path.exists(os.path.join(RES, c.exp_id, c.setting, f'seed{c.seed}', 'final.json')) for c in cfgs)
print(f'{done} of {len(cfgs)} runs already present (earlier versions)')
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, nb26_report
runs = load_runs(RES)
report(cfgs, title='notebook 26', end=False)
t = nb26_report(runs, fresh=SEEDS)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb26_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb26.zip'))'''),
])


write("27_xyt_scalability.ipynb", [
    md("""# 27 — Higher dimension: (x, y, t) problems (professor's review of 6 Dec)

Step 1 (selection pilot, seed 1999): fixed DREIS on a fine 12³ and a coarse 3³ grid on three (x, y, t) candidates;
the rule committed before the run picks the problem automatically. Step 2 (seeds 2000–2004): uniform, fixed fine, fixed coarse,
ours with octree splits and ours with direction-adaptive splits on the selected problem.

**New runs:** 6 + 25 = 31, about 4–5 h on T4 ×2 (estimate; 3-D residuals are the most expensive so far).

**Inputs:** dreis-lab-code (**version 0.21.0+**), dreis-lab-data. If the session stops, attach this notebook's previous
output and run again: finished runs are skipped.
""" + NB13_COMMON),
    code(SETUP),
    code(RESTORE),
    md("## Rules (fixed before any run)"),
    code(r'''from dreis_lab.analysis import nb27_rules
print('=== REPORT START ===')
print(nb27_rules())
print('--- end of frozen rules; training starts next ---')'''),
    md("## Step 1: selection pilot"),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
from dreis_lab.experiments import NB27_IDS, NB27_SEEDS, NB27_PILOT_SEED, NB27_CANDIDATES
from dreis_lab.analysis import load_runs, nb27_select, nb27_report
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
if QUICK:
    OVR.update(iterations=60, eval_every=30, batch_size=128, n_ic=32, n_bc=32, depth=2, width=16, n_pool=40_000,
               K_G=20, k_warm=20, theta_split=1.0, P_split=1, dir_min=8)
pilot = plan(['T1', 'T1c'], NB27_CANDIDATES, [NB27_PILOT_SEED], **OVR)
t0 = time.time()
run_cfgs(pilot, workers_per_device=1 if QUICK else 2)
print(f'pilot finished in {(time.time() - t0) / 60:.1f} min')
SEL, MODE, PILOT = nb27_select(load_runs(RES), NB27_CANDIDATES, NB27_PILOT_SEED)
print('\n'.join(PILOT))'''),
    md("## Step 2: comparison on the selected problem"),
    code(r'''cfgs = plan(NB27_IDS, [SEL], NB27_SEEDS if not QUICK else [2000, 2001], **OVR) if SEL else []
t0 = time.time()
if cfgs:
    run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'step 2 finished in {(time.time() - t0) / 60:.1f} min ({len(cfgs)} runs)')'''),
    md("## Report"),
    code(r'''runs = load_runs(RES)
report(pilot + cfgs, title='notebook 27', end=False)
t = nb27_report(runs, SEL, MODE, PILOT, seeds=NB27_SEEDS if not QUICK else [2000, 2001])
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb27_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb27.zip'))'''),
])

write("28_shock3d.ipynb", [
    md("""# 28 — A 3-D problem where the grid limits accuracy (professor's review of 7 Dec)

Step 1 (selection pilot, seeds 1998–1999): fixed DREIS on a fine 16³ and a coarse 4³ grid on three (x, y, t) Burgers
shocks that form inside the domain; a candidate passes only if the fine grid wins by ≥ 1.3× on both seeds (rule
committed before the run; if none passes, step 2 is skipped). Step 2 (seeds 2000–2009): uniform, fixed fine, fixed
coarse, ours with octree splits and ours with direction-adaptive splits on the selected problem.

**New runs:** 12 + 50 = 62, about 9 h on T4 ×2 (estimate: 40k steps of a 3-D residual). If the session ends early,
attach this notebook's previous output and run again: finished runs are skipped.

**Inputs:** dreis-lab-code (**version 0.22.0+**), dreis-lab-data.
""" + NB13_COMMON),
    code(setup_requiring('0.22.0')),
    code(RESTORE),
    md("## Rules (fixed before any run)"),
    code(r'''from dreis_lab.analysis import nb28_rules
print('=== REPORT START ===')
print(nb28_rules())
print('--- end of frozen rules; training starts next ---')'''),
    md("## Step 1: selection pilot"),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
from dreis_lab.experiments import NB28_IDS, NB28_SEEDS, NB28_PILOT_SEEDS, NB28_CANDIDATES
from dreis_lab.analysis import load_runs, nb28_select, nb28_report
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
if QUICK:
    OVR.update(iterations=60, eval_every=30, batch_size=128, n_ic=32, n_bc=32, depth=2, width=16, n_pool=300_000,
               K_G=20, k_warm=20, theta_split=1.0, P_split=1, dir_min=8)
pilot = plan(['V1', 'V1c'], NB28_CANDIDATES, NB28_PILOT_SEEDS, **OVR)
t0 = time.time()
run_cfgs(pilot, workers_per_device=1 if QUICK else 2)
print(f'pilot finished in {(time.time() - t0) / 60:.1f} min')
SEL, PILOT = nb28_select(load_runs(RES), NB28_CANDIDATES, NB28_PILOT_SEEDS)
if QUICK and SEL is None:
    SEL = NB28_CANDIDATES[0]                     # smoke test only: exercise step 2 even though nothing passes
print('\n'.join(PILOT))'''),
    md("## Step 2: comparison on the selected problem"),
    code(r'''SEEDS = NB28_SEEDS if not QUICK else [2000, 2001]
cfgs = plan(NB28_IDS, [SEL], SEEDS, **OVR) if SEL else []
t0 = time.time()
if cfgs:
    run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'step 2 finished in {(time.time() - t0) / 60:.1f} min ({len(cfgs)} runs)')'''),
    md("## Report"),
    code(r'''runs = load_runs(RES)
report(pilot + cfgs, title='notebook 28', end=False)
t = nb28_report(runs, SEL, PILOT, seeds=SEEDS)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb28_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb28.zip'))'''),
])

write("29_seed_extensions.ipynb", [
    md("""# 29 — Abstract claims to 10–15 seeds (professor's review of 7 Dec)

Existing configurations on new seeds: area weighting (A_lit, Burgers, seeds 2000–2009), the tuned grid on Schrödinger
(E1, seeds 2005–2009), and the five shifted/stretched starting grids (both methods, Burgers, seeds 2005–2009). Rules
Q1–Q3 were committed to git before this run.

**New runs:** 65, about 6 h on T4 ×2.

**Inputs:** dreis-lab-code (**version 0.22.0+**), dreis-lab-data, and **dreis-nb29-prior** (upload
`kaggle/results_prior_nb29.zip` as a new dataset): the 140 earlier runs the report pairs with. Without it the new runs
still complete, but the report says "incomplete data".
""" + NB13_COMMON),
    code(setup_requiring('0.22.0')),
    code(RESTORE),
    md("## Rules (fixed before any run)"),
    code(r'''from dreis_lab.analysis import nb29_rules
print('=== REPORT START ===')
print(nb29_rules())
print('--- end of frozen rules; training starts next ---')'''),
    md("## Runs"),
    code(r'''from dreis_lab.runner import run_cfgs, plan, report, export_results
from dreis_lab.experiments import NB29_PLAN
RES = os.path.join(WORK, 'results', 'v2')
OVR = dict(data_dir=DATA, out_dir=RES)
if QUICK:
    OVR.update(''' + QUICK_OVR + r''')
cfgs = []
for ids, s, seeds in NB29_PLAN:
    cfgs += plan(ids, [s], seeds[:1] if QUICK else seeds, **OVR)
done = sum(os.path.exists(os.path.join(RES, c.exp_id, c.setting, f'seed{c.seed}', 'final.json')) for c in cfgs)
print(f'{done} of {len(cfgs)} runs already present (earlier versions)')
t0 = time.time()
run_cfgs(cfgs, workers_per_device=1 if QUICK else 2)
print(f'batch finished in {(time.time() - t0) / 60:.1f} min')'''),
    md("## Report"),
    code(r'''from dreis_lab.analysis import load_runs, nb29_report
runs = load_runs(RES)
report(cfgs, title='notebook 29', end=False)
t = nb29_report(runs)
print(t)
print('=== REPORT END ===')
open(os.path.join(WORK, 'nb29_report.txt'), 'w').write(t)
export_results(RES, os.path.join(WORK, 'results_nb29.zip'))'''),
])


