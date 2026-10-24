# Open Issues, Evidence Gaps, and Verification Boundaries

**Document Version:** 2.0.0 (Audited)  
**Target Submission:** IEEE Transactions on Neural Networks and Learning Systems (TNNLS)  
**Date:** October 2026  

---

## 1. Bibliographic and Literature Verification Boundaries

### 1.1 Base DREIS Manuscript Publication Status
- **Citation:** J. Yu, M. Z. Hou, Z. He, J. Zhou, W. Feng, and J. Lv, "DREIS-PINN: Dynamic Regional Energy-Based Importance Sampling for Physics-Informed Neural Networks," preprint submitted to Elsevier.
- **Verification Status:** Unverified public publication record. As of October 2026, searches across Crossref, arXiv, and publisher databases yielded no public DOI or official publication venue.
- **Handling in Manuscript:** The work is explicitly cited as an unpublished preprint submitted to Elsevier. All algorithmic equations, baseline configurations, and comparison tables are directly attributed to the local preprint manuscript `latest-rp-2.pdf`.

### 1.2 Undocumented Baseline Hyperparameters in Original DREIS
- **Issue:** The original DREIS paper omits critical training hyperparameters: batch size $B$, optimizer decay schedule, learning rate warmup, and weighting coefficients for initial and boundary condition losses ($\lambda_0, \lambda_b$).
- **Handling in Manuscript:** A standardized, pre-registered protocol (Protocol v2) was established:
  - Architecture: $4 \times 128$ MLP with Tanh activation.
  - Optimizer: Adam with smooth cosine learning rate decay ($10^{-3} \to 10^{-5}$) to eliminate catastrophic step-decay swings (which produced up to $13\times$ swings in early exploratory phases).
  - Collocation budget: $B = 2048$, with $N_{\text{ic}} = 512$ initial and $N_{\text{bc}} = 512$ boundary points.
  - Evaluation metric: Median relative $L_2$ error over the final $20\%$ of training steps (`l2re_med`) to filter out transient optimizer noise.
- **Scientific Impact:** Absolute errors are $1.8\times - 12\times$ higher than the original paper's published tables. However, all relative comparisons between Uniform, Fixed DREIS, and DG-DREIS variants are executed under strictly identical training budgets, architectures, and paired random seeds.

---

## 2. Experimental Boundaries and Negative Findings

### 2.1 The 12×12 Burgers Grid Boundary
- **Issue:** The pre-registered hypothesis stated: "DG-DREIS maintains error within $10\%$ of the tuned grid ($25\times 25$) from every starting resolution."
- **Observation:** On the $12\times 12$ start on Burgers (`C3`), the ratio vs tuned grid (`E1`) was $0.90538$, narrowly missing the $10\%$ threshold ($1/1.10 = 0.90909$).
- **Handling in Manuscript:** The paper explicitly documents this narrow miss and does not claim universal grid independence. DG-DREIS is characterized as providing **robust protection against under-resolved starting partitions**, rather than complete grid invariance.

### 2.2 Lack of Peak Accuracy Advantage on Hand-Tuned Meshes
- **Observation:** On the paper's hand-tuned $25\times 25$ grid for Burgers' equation, standard $2\times 2$ DG-DREIS achieves an error ratio of $0.94\times$ ($4/10$ wins, $95\%$ CI $[0.86, 1.03]$) relative to fixed DREIS.
- **Handling in Manuscript:** The paper explicitly preserves this negative finding. When an initial partition is already optimally resolved, dynamic quadtree refinement adds no value and slightly increases variance.

### 2.3 Cross-PDE Efficacy Boundaries
- **Observation:** On PDEs without localized sharp features (KdV, Allen-Cahn, VCMS), grid resolution does not govern PINN error, and DG-DREIS exhibits neutral performance (e.g., KdV ratio $0.996$, $2/5$ wins).
- **Handling in Manuscript:** The contribution is narrowly framed: dynamic refinement rescues under-resolved grids where error dynamics are spatially localized.

---

## 3. Algorithmic and Scaling Boundaries

### 3.1 Asymptotic Scaling of Global CSR Rebuild and Sparse Storage
- **Issue:** The current implementation executes a global sort of candidate points ($\Theta(N_{\text{pool}} \log N_{\text{pool}})$) and all-pairs geometric contact evaluation ($\Theta(L^2)$) upon grid split and merge events.
- **Complexity and Memory Bounds:** While all-pairs evaluation time is $\Theta(L^2)$ (evaluated in chunks of $C=512$ with peak transient memory $\Theta(N_{\text{pool}} + C \cdot L)$), the contact graph is stored as a `scipy.sparse.csr_matrix` with bounded degree ($\|A\|_0 = \mathcal{O}(L)$ non-zero edges). Persistent host RAM is strictly $\Theta(N_{\text{pool}} + L)$, not $\Theta(N_{\text{pool}} + L^2)$.
- **Current Impact:** At $N_{\text{pool}} = 131{,}072$ and $L \le 3400$, rebuilds take $\approx 7.5 - 15\text{ ms}$ on CPU and occur every $K_G = 500$ steps, accounting for $<0.02\%$ of cumulative training time.
- **Future Scaling Limitation:** For extreme candidate pools ($N_{\text{pool}} \ge 10^7$) or 3D/4D domains, global re-sorting will become a bottleneck, necessitating localized quadtree node binning and spatial-hash adjacency.

### 3.2 Importance-Weighted Loss Normalization Audit
- **Issue:** Reviewers may scrutinize whether normalizing weights by their mean in the sampler and subsequently taking `.mean()` over the batch in the trainer introduces duplicate division by batch size $B$.
- **Verification Status:** Reconciled and audited. In `samplers.py:258`, `w = w / w.mean()` ensures $\frac{1}{B} \sum_{j=1}^B w_j = 1$. In `trainer.py:162`, `(torch.tensor(w) * r2).mean()` computes $\frac{1}{B} \sum_{j=1}^B w_j r_j^2 = \frac{\sum_j \tilde{w}_j r_j^2}{\sum_m \tilde{w}_m}$, which is algebraically identical to the standard self-normalized importance sampling (SNIS) estimator. Zero duplicate batch normalization exists; code and manuscript are in exact harmony.
