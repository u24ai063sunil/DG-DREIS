"""Build paper_jsc/main.tex (Springer svjour3, smallextended) from paper_final/main.tex.

The body text is copied verbatim; only the front matter, proof environments, references to the
supplement (now "Online Resource 1"), the closing statements and the bibliography style change.
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read()

start = text.index(r"\section{Introduction}")
end = text.index(r"\section*{Reproducibility}")
body = text[start:end]

FRONT = r"""% Journal of Scientific Computing (Springer): Springer LaTeX macro package svjour3,
% formatting option "smallextended", as required by the journal's submission guidelines.
\RequirePackage{fix-cm}
\documentclass[smallextended]{svjour3}
\smartqed
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{adjustbox}
\usepackage{algorithm}
\usepackage{algpseudocode}
\usepackage{url}
\usepackage{xcolor}
\usepackage{microtype}
\setlength{\emergencystretch}{1.5em}

\newcommand{\ours}{DG-DREIS}
\newcommand{\Ltwo}{L2RE}
\renewcommand{\algorithmicrequire}{\textbf{Input:}}

\journalname{Journal of Scientific Computing}

% Reference list: DOIs as full links (JSC guidelines).
\newcommand{\doi}[1]{\url{https://doi.org/#1}}

\begin{document}

\title{DG-DREIS: Measure-Consistent Dynamic Grids for Regional Importance Sampling in Physics-Informed Neural Networks}
\titlerunning{Measure-Consistent Dynamic Grids for Regional Importance Sampling}

\author{Abhinav Joshi \and Sunil Jaat \and Kavya Bhatiya \and Ojas Srivastava \and Tanmoy Hazra \and Anupam Shukla}
\authorrunning{A. Joshi et al.}

\institute{% JSC requires a clearly indicated corresponding author with an active e-mail address.
  A. Joshi (corresponding author) \at
  Department of Artificial Intelligence, Sardar Vallabhbhai National Institute of Technology, Surat, Gujarat, India\\
  \email{\textcolor{red}{[e-mail to be added]}}\\
  ORCID: \textcolor{red}{[to be added]}
  \and
  S. Jaat \at
  Department of Artificial Intelligence, Sardar Vallabhbhai National Institute of Technology, Surat, Gujarat, India\\
  \email{u24ai063@aid.svnit.ac.in}\\
  ORCID: 0009-0000-5854-9774
  \and
  K. Bhatiya \at
  Department of Artificial Intelligence, Sardar Vallabhbhai National Institute of Technology, Surat, Gujarat, India\\
  \email{u24ai038@aid.svnit.ac.in}\\
  ORCID: 0009-0005-6152-5374
  \and
  O. Srivastava \at
  Department of Artificial Intelligence, Sardar Vallabhbhai National Institute of Technology, Surat, Gujarat, India\\
  \email{u24ai028@aid.svnit.ac.in}\\
  ORCID: 0009-0000-0349-4390
  \and
  T. Hazra \at
  Department of Artificial Intelligence, Sardar Vallabhbhai National Institute of Technology, Surat, Gujarat, India\\
  \email{tanmoyhazra@aid.svnit.ac.in}\\
  ORCID: 0000-0001-5706-1822
  \and
  A. Shukla \at
  Sardar Vallabhbhai National Institute of Technology, Surat, Gujarat, India\\
  \email{dranupamshukla@gmail.com}\\
  ORCID: 0000-0003-2559-2068
}



\date{Received: date / Accepted: date}

\maketitle

\begin{abstract}
Physics-informed neural networks are trained on a residual loss at collocation points, whose placement affects accuracy. Dynamic regional energy-based importance sampling (DREIS) concentrates points using an energy field over a fixed grid that must be tuned for each equation. We show that applying its per-region formulas to a refined grid, as its authors propose, multiplies the sampling mass of refined areas by up to four per level. We introduce \ours{}, which weights regions by area, propagates energy with contact-weighted adjacency on a non-conforming quadtree, splits and merges cells from the probed energy, and reduces exactly to DREIS on a uniform grid. In 1,005 paired runs with decision rules committed before each experiment, \ours{} started from a $4\times$ coarser grid reduces the error of fixed DREIS on that grid by $1.63\times$ on Burgers (95\% confidence interval 1.53--1.73, 15 seeds) and $1.17\times$ on Schr\"odinger (1.15--1.19, 10 seeds), matching the hand-tuned grid with 55--70\% of its cells; without area weighting it is $1.56\times$ worse than no refinement. On a sharper shock the gain is smaller and uncertain ($1.18\times$, interval 0.80--1.75, ten fresh seeds). Over eight starting grids it is $1.17\times$ more accurate than DREIS but not clearly less sensitive to the grid, so one run replaces a search over about three grids. All rescues are on two-dimensional $(x,t)$ problems: two pre-specified searches found no three-dimensional $(x,y,t)$ problem where a coarse grid clearly limits accuracy. Where resolution does not limit accuracy \ours{} is neutral, and it does not outperform DREIS on its tuned grid.
\keywords{Physics-informed neural networks \and Adaptive sampling \and Importance sampling \and Quadtree \and Collocation points}
\subclass{65M50 \and 65C05 \and 68T07 \and 65M99}
\end{abstract}

"""

BACK = r"""\begin{acknowledgements}
The authors thank Sardar Vallabhbhai National Institute of Technology, Surat, for its support, the Head of the Department of Artificial Intelligence and the Director of the Institute for their guidance and encouragement, and the faculty of the Department of Artificial Intelligence for their helpful discussions and support.
\end{acknowledgements}

\section*{Declarations}

\textbf{Funding.} No funding was received for conducting this study.

\textbf{Competing interests.} The authors have no competing interests to declare that are relevant to the content of this article.

\textbf{Ethics approval and consent.} Not applicable: the study involves no human participants, animals or personal data.

\textbf{Data availability.} Reference solutions are taken from the standard datasets~\cite{raissi2019pinn} or computed by our own solvers, as described in Sect.~\ref{sec:protocol}. Per-run logs and results are available from the corresponding author on reasonable request.

\textbf{Code availability.} Code (155 automated tests), notebooks, per-run logs, the decision rules with their commit history, the rule ledger (Online Resource 1), and scripts that regenerate every figure and table are available at \url{https://github.com/u24ai063sunil/DG-DREIS}.

\textbf{Author contributions.} Abhinav Joshi, Sunil Jaat, Kavya Bhatiya and Ojas Srivastava contributed equally to this work, including conceptualization, methodology, software, investigation, formal analysis and writing of the original draft. Tanmoy Hazra and Anupam Shukla supervised the work and reviewed and edited the manuscript. All authors read and approved the final manuscript.

\textbf{Supplementary information.} Online Resource 1 (ESM\_1.pdf) gives the decision rules and their labels, the full rule ledger, the scaling with dimension, the cost of each component and the two publicly registered experiments.

\bibliographystyle{spmpsci}
\bibliography{references}

\end{document}
"""

# Tables: in one column, scale only down (never up) and use one font size.
assert body.count(r"\resizebox{\columnwidth}{!}{%") == 5
body = body.replace(r"\resizebox{\columnwidth}{!}{%", r"\adjustbox{max width=\textwidth}{%")
body = body.replace("\\footnotesize\n\\setlength{\\tabcolsep}", "\\small\n\\setlength{\\tabcolsep}")

# Proofs: IEEEproof -> svjour3 proof with a flush-right qed mark.
body = body.replace(r"\begin{IEEEproof}", r"\begin{proof}\sloppy")
body = body.replace("\n\\end{IEEEproof}", " \\qed\n\\end{proof}")

# The supplement is submitted as Online Resource 1 (journal guideline for supplementary files).
repl = [
    ("Timed on one CPU (supplement),", "Timed on one CPU (Online Resource 1),"),
    ("The supplement lists every rule", "Online Resource 1 lists every rule"),
    ("are listed in the supplement.", "are listed in Online Resource 1."),
]
for a, b in repl:
    assert body.count(a) == 1, a
    body = body.replace(a, b)

# ---- JSC style requirements (audit of 22 Dec 2026) ----
import re

# Abbreviations defined at first mention in the text.
jsc_text = [
    ("DREIS~\\cite{yu_dreis} is a recent regional importance sampler",
     "Dynamic regional energy-based importance sampling (DREIS)~\\cite{yu_dreis} is a recent regional importance sampler"),
    ("the winning seeds, and a 95\\% $t$-interval on log-ratios.",
     "the winning seeds, and a 95\\% confidence interval (CI), a $t$-interval on log-ratios."),
    ("the variance-optimal signal for SGD~\\cite{katharopoulos2018}",
     "the variance-optimal signal for stochastic gradient descent (SGD)~\\cite{katharopoulos2018}"),
    ("Allen--Cahn, Burgers ($\\nu=0.01/\\pi$), KdV, nonlinear",
     "Allen--Cahn, Burgers ($\\nu=0.01/\\pi$), Korteweg--de Vries (KdV), nonlinear"),
    # The repository is public: the rules' history is timestamped but not a registry.
    ("(a timestamped but private history, not a public registry)",
     "(a timestamped git history, not a public registry)"),
]
for a, b in jsc_text:
    assert body.count(a) == 1, a
    body = body.replace(a, b)

# Roman (upright) e for the exponential.
assert body.count("e^{") == 3
body = body.replace("e^{", "\\mathrm{e}^{")

# Figures numbered in the order they are first cited: move fig:budget before fig:measure,
# and fig:grids before fig:rescue.
def take_float(label):
    global body
    m = re.search(r"\\begin\{figure\}\[t\]((?:(?!\\begin\{figure\}).)*?)\\label\{%s\}\s*\\end\{figure\}\n" % label, body, re.S)
    assert m, label
    block = m.group(0)
    body = body.replace(block, "", 1)
    return block
budget = take_float("fig:budget")
i = body.index("\\begin{figure}[t]\n\\centering\n\\includegraphics[width=\\columnwidth]{figures/fig_measure.pdf}")
body = body[:i] + budget + "\n" + body[i:]
grids = take_float("fig:grids")
i = body.index("\\begin{figure}[t]\n\\centering\n\\includegraphics[width=\\columnwidth]{figures/fig_rescue.pdf}")
body = body[:i] + grids + "\n" + body[i:]

# Figure files named Fig<number>, in final numbering.
for n, name in enumerate(["budget", "measure", "gridsens", "grids", "rescue", "ablation"], 1):
    a = "figures/fig_%s.pdf" % name
    assert body.count(a) == 1, a
    body = body.replace(a, "figures/Fig%d.pdf" % n)

# No punctuation at the end of figure captions.
def strip_caption_period(m):
    cap = m.group(1)
    if cap.endswith("."):
        cap = cap[:-1]
    return "\\caption{" + cap + "}\n\\label{fig:"
body = re.sub(r"\\caption\{((?:[^{}]|\{[^{}]*\}|\{(?:[^{}]|\{[^{}]*\})*\})*)\}\n\\label\{fig:", strip_caption_period, body)

assert "IEEE" not in body, [l for l in body.splitlines() if "IEEE" in l]
open(dst, "w", encoding="utf-8").write(FRONT + body + BACK)
print("written", dst)
