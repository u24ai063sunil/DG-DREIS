# Related work for DREIS and DG-DREIS

*Compiled 2026-10-14; Trynda / GRAR / ASRR full texts read 2026-10-19. Each citation was checked against Crossref metadata (DOI lookup), the arXiv listing, or the publisher/proceedings page. If something could not be checked, the text says so, and §11 lists remaining gaps.*

**Notation.** DREIS = the base method (fixed regional grid, regional energy field, local probing, neighbour propagation, tempered importance weights). DG-DREIS = our extension, which uses a dynamic quadtree with split/merge, measure-consistent (area-weighted) region probabilities and contact-weighted adjacency.

**Two corrections to our own project notes, found while reading the paper.**

1. The DREIS paper's Table 1 gives the Burgers grid as **(n_x, n_t) = (25, 25)**, not 50×50. Its other grids are 40×40 for Allen–Cahn, 36×30 for KdV, 25×20 for Schrödinger, 26×24 for VCMS-FL and 36×28 for VCMS-SD. In our experiments, 50×50 is our "fixed fine" grid (E4, 2× the paper grid). It is not the paper's grid.
2. "ASM II" in the paper is a specific method: Mao & Meng (2023), *residual/gradient-based adaptive sampling*. It is not a generic family of adaptive sampling methods.

---

## 1. DREIS itself

**[DREIS]** J. Yu, M. Z. Hou, Z. He, J. Zhou, W. Feng, J. Lv. *DREIS-PINN: Dynamic Regional Energy-Based Importance Sampling for Physics-Informed Neural Networks.* Preprint submitted to Elsevier (local copy `latest-rp-2.pdf`). **Publication status unverified:** web searches on 2026-10-14 found no arXiv, DOI or journal record.

- **Where it focuses.** The space-time domain is split into a fixed grid of R axis-aligned regions. Each region has a scalar "energy" E_r, the mean of log(1+ρ²) over a few probe points, with optional curvature augmentation.
- **How it updates.** Each update probes B_R regions, chosen from a mixture of the current distribution and uniform exploration. B_P probe points are spread over those regions in proportion to p_r·√n_r. Regions that are not probed take the mean energy of their neighbours, which is how difficulty propagates. An EMA smooths across updates.
- **How it samples.** The regional distribution mixes a tempered term (E+ε)^α, a softmax smoothing over each region's neighbourhood, the previous distribution and a uniform floor. Points are drawn uniformly inside each region, so q_j = p_r/n_r.
- **Bias correction.** Tempered importance weights w_j = (N q_j + ε)^(−τ), normalised by the batch mean, following Katharopoulos & Fleuret (2018). In the paper's ablation, removing the weights hurts every PDE (1.47× to 50×).
- **Relation to us.** The paper names, as future work, "an adaptive grid that refines high-energy regions could further sharpen the difficulty representation". DG-DREIS is that direction. Note that p_r in DREIS carries **no area factor**. On a uniform grid this does not matter. On a refined grid it means every leaf counts once, which is our "A_lit" variant.

---

## 2. DREIS's baselines and the PINN sampling methods it cites

### 2.1 The five baselines in the DREIS comparison

**RAD / RAR-D.** C. Wu, M. Zhu, Q. Tan, Y. Kartha, L. Lu. *A comprehensive study of non-adaptive and residual-based adaptive sampling for physics-informed neural networks.* CMAME 403 (2023) 115671. doi:10.1016/j.cma.2022.115671. arXiv:2207.10289.
RAD resamples the whole collocation set from a dense pool, with density p(x) ∝ |ε(x)|^k / E[|ε|^k] + c. RAR-D adds new points drawn from that same density. Both work pointwise and need a full-pool residual refresh, which is the O(N) cost that DREIS avoids. The original method has no importance weights. In the DREIS paper, the tempered weights are applied to all adaptive baselines so that the comparison is fair. RAD is the "density ∝ residual" baseline. Area-weighted DG-DREIS is the cell-wise version of exactly that density.

**R3.** A. Daw, J. Bu, S. Wang, P. Perdikaris, A. Karpatne. *Mitigating Propagation Failures in Physics-informed Neural Networks using Retain-Resample-Release (R3) Sampling.* ICML 2023, PMLR 202:7264–7302. arXiv:2207.02338.
R3 keeps points whose residual is above a threshold (the mean residual) and replaces the rest with fresh uniform points. The high-residual set therefore grows gradually and the batch size stays fixed. It works on points, has no cells and no importance weights. A causal variant handles time-dependent PDEs. It is related to DG-DREIS only through the idea of "keep concentrating where the residual stays high".

**ASM II (and ASM I).** Z. Mao, X. Meng. *Physics-informed neural networks with residual/gradient-based adaptive sampling methods for solving partial differential equations with sharp solutions.* Applied Mathematics and Mechanics (English Edition) 44(7) (2023) 1069–1084. doi:10.1007/s10483-023-2994-7. arXiv:2302.08035.

- **Partition.** The domain is split into S **fixed uniform subdomains**, for example 20×10 or 40×20 in (x, t) for Burgers. Each subdomain gets a Gauss-quadrature mean of |R|; ASM II also computes the mean of |∇u|.
- **Rule.** In the subdomain with the largest mean, draw M random points and **add** the m_R points with the largest |R| (plus m_∇u points with the largest |∇u|). Repeat until the largest mean falls below a tolerance.
- **What it lacks.** No points are removed, there are no importance weights, and subdomains are updated independently. DREIS's "neighbour propagation" is defined against exactly this independence.
- **Relation to us.** This is the clearest fixed-cell precedent. The cells are only used to pick *where* to add points. They are not a sampling distribution.

**DMIS.** Z. Yang, Z. Qiu, D. Fu. *DMIS: Dynamic Mesh-Based Importance Sampling for Training Physics-Informed Neural Networks.* Proc. AAAI 37(4) (2023) 5375–5383. doi:10.1609/aaai.v37i4.25669. arXiv:2211.13944.

- **Mechanism.** Residuals are computed only on a subset S (|S| = 1000) of the pool. A Delaunay triangulation of S interpolates residual scores to every other point. Points are sampled with q_i ∝ interpolated residual and given tempered inverse-probability weights. DREIS adopted the weighting from DMIS.
- **Why "dynamic".** The mesh is rebuilt when the cosine similarity between old and new seed weights falls below a threshold. New seeds are picked where the sampling probability has changed most, so mesh vertices cluster where the loss changes sharply.
- **Relation to us.** **DMIS already has an adaptive (non-hierarchical) partition in DREIS's own baseline set.** It differs from DG-DREIS in three ways: the mesh is an interpolation device rather than a set of sampling cells, there is no split/merge rule and no tree, and the probability is pointwise, so it is measure-consistent automatically.

### 2.2 Other sampling and weighting methods cited by DREIS

**RAR.** L. Lu, X. Meng, Z. Mao, G. E. Karniadakis. *DeepXDE: A deep learning library for solving differential equations.* SIAM Review 63(1) (2021) 208–228. doi:10.1137/19M1274067. arXiv:1907.04502.
RAR is greedy: it repeatedly adds the points with the largest residual from a random candidate set, while the mean residual stays above a tolerance. The point set only grows. RAR is the PINN analogue of FEM h-refinement but works on points, not cells. (DREIS cites DeepXDE as a library. RAR is not one of its baselines.)

**Importance sampling with a piecewise-constant loss.** M. A. Nabian, R. J. Gladstone, H. Meidani. *Efficient training of physics-informed neural networks via importance sampling.* Computer-Aided Civil and Infrastructure Engineering 36(8) (2021) 962–977. doi:10.1111/mice.12685. arXiv:2104.12325.

- **Mechanism.** The loss is evaluated only at S "seeds". Every collocation point takes the loss of its nearest seed, which the paper describes as a piecewise-constant approximation on a Voronoi tessellation. Points are then sampled with q_j ∝ seed loss, and gradients use the unbiased 1/(N q_j) weight.
- **Why it matters for us.** Probability is assigned per point, so a Voronoi cell's total mass is (seed loss) × (number of pool points in the cell) ∝ loss × area. **This is the measure-consistent rule DG-DREIS restores.** In this sense Nabian et al. are a direct ancestor of the regional idea, with a fixed, random, non-hierarchical partition.

**FI-PINNs.** Z. Gao, L. Yan, T. Zhou. *Failure-Informed Adaptive Sampling for PINNs.* SIAM J. Sci. Comput. 45(4) (2023) A1971–A1994. doi:10.1137/22M1527763. arXiv:2210.00279.
The method defines a "failure probability": the probability mass of the region where the residual exceeds a tolerance. It uses this as an a posteriori error indicator, in the style of adaptive FEM. New points are added in the failure region by importance sampling from a fitted proposal (Gaussian / Gaussian mixture). This is a points-plus-indicator approach with an explicit AFEM analogy, and it has no cells.
Follow-ups:

- Part II: Z. Gao, T. Tang, L. Yan, T. Zhou, Commun. Appl. Math. Comput. 6(3) (2024) 1720–1741, doi:10.1007/s42967-023-00312-7. Adds re-sampling and subset simulation.
- Part III (inverse problems): see §6.

**DAS-PINNs.** K. Tang, X. Wan, C. Yang. *DAS-PINNs: A deep adaptive sampling method for solving high-dimensional partial differential equations.* J. Comput. Phys. 476 (2023) 111868. doi:10.1016/j.jcp.2022.111868. arXiv:2112.14038.
The squared residual is treated as an unnormalised density, a normalising flow (KRnet) is fitted to it, and new collocation points are drawn from the flow. This is a continuous, mesh-free proposal intended for high dimensions. It is the opposite end of the design space from cell-based estimates.

**Self-adaptive PINNs (weighting, not sampling).** L. D. McClenny, U. M. Braga-Neto. *Self-adaptive physics-informed neural networks.* J. Comput. Phys. 474 (2023) 111722. doi:10.1016/j.jcp.2022.111722. arXiv:2009.04544.
Each collocation point gets a trainable weight, updated by gradient *ascent* (a soft attention mask). The point set stays fixed and only the loss is re-weighted. This is complementary to DREIS. Residual-based attention (Anagnostopoulos et al., CMAME 421 (2024) 116805, doi:10.1016/j.cma.2024.116805) is a similar idea without the trainable parameters.

**Causal training (weighting in time).** S. Wang, S. Sankaran, P. Perdikaris. *Respecting causality for training physics-informed neural networks.* CMAME 421 (2024) 116813. doi:10.1016/j.cma.2024.116813. The arXiv preprint (2203.07404, 2022) is titled *"Respecting causality is all you need for training physics-informed neural networks"*.
The loss at later times is weighted by exp(−ε × cumulative earlier residual), so the network fits early times first. This is a time-only, ordered weighting and not a sampler. It is relevant to direction-adaptive splitting, because it is another reason to treat t differently from x.

**Other sampling methods DREIS cites.** All metadata below was checked on Crossref. Method details are taken from the DREIS paper or the abstracts only.

- **DSAIS-PINN.** W. Feng, M. Hu, R. Huang, C. Tang, S. Huang, J. Lv. Neurocomputing 648 (2025) 130578. doi:10.1016/j.neucom.2025.130578. A dynamic seed-allocation importance sampler from the same group as DREIS.
- **Global–local adaptive resampling.** L. Gao, D. Zhang, Y. Chen, X. Li, C. Li, Y. Peng. Eng. Appl. Artif. Intell. 158 (2025) 111283. doi:10.1016/j.engappai.2025.111283. DREIS describes it as regional aggregation combined with point-level refinement.
- **Gaussian-mixture proposals.** Y. Jiao, D. Li, X. Lu, J. Z. Yang, C. Yuan. Eng. Appl. Artif. Intell. 135 (2024) 108770. doi:10.1016/j.engappai.2024.108770.
- **Moving-mesh sampling (MMPDE).** Y. Yang, Q. Yang, Y. Deng, Q. He. Neural Networks 180 (2024) 106706. doi:10.1016/j.neunet.2024.106706. Points are moved with a moving-mesh PDE. This is the PINN analogue of *r*-refinement, as opposed to our *h*-refinement.
- **Causality-guided sampling.** S. Lin, Y. Chen. Physica D 481 (2025) 134878. doi:10.1016/j.physd.2025.134878.
- **Active-learning sampling.** W. Gao, C. Wang. J. Comput. Phys. 475 (2023) 111848. doi:10.1016/j.jcp.2022.111848.
- **RoPINN.** H. Wu, H. Luo, Y. Ma, J. Wang, M. Long. NeurIPS 37 (2024) 110494–110532. doi:10.52202/079017-3508.
- **PACMANN.** C. Visser, A. Heinlein, B. Giovanardi. CMAME 452 (2026) 118723. doi:10.1016/j.cma.2025.118723. Moves points by gradient flow of the residual.
- **Importance-weighting source.** A. Katharopoulos, F. Fleuret. *Not All Samples Are Created Equal: Deep Learning with Importance Sampling.* ICML 2018, PMLR 80:2525–2534. arXiv:1803.00942.
- **Benchmark suite.** Z. Hao et al. *PINNacle: A Comprehensive Benchmark of Physics-Informed Neural Networks for Solving PDEs.* NeurIPS 37 (2024, Datasets & Benchmarks) 76721–76774. doi:10.52202/079017-2442. DREIS cites it only as the source of standard 1-D benchmarks. It is not a sampling method.

---

## 3. Adaptive Monte Carlo integration on grids

These are the closest *conceptual* ancestors of DG-DREIS. They solve the same problem: put samples where |f| (here, the residual) is large, correct the bias, and keep the cost of the partition low.

**VEGAS.** G. P. Lepage. *A new algorithm for adaptive multidimensional integration.* J. Comput. Phys. 27(2) (1978) 192–203. doi:10.1016/0021-9991(78)90004-9.
VEGAS uses a *separable* grid: each axis has its own 1-D bins, and bin edges are moved iteratively so that every bin carries roughly equal ∫|f|. Bins are therefore narrow where |f| is large. Points are drawn uniformly over bin index, so the density in a bin is ∝ 1/width, and each sample is weighted by f/p, which makes the estimate unbiased. The bin count is fixed and edges *move*, so this is r-adaptivity of a tensor grid. It is axis-separable, and therefore anisotropic by construction. VEGAS shows that "probability = equal mass per cell, density = mass/width" is the standard, measure-consistent rule.

**VEGAS+.** G. P. Lepage. *Adaptive multidimensional integration: VEGAS enhanced.* J. Comput. Phys. 439 (2021) 110386. doi:10.1016/j.jcp.2021.110386. arXiv:2009.05112.
VEGAS+ adds *adaptive stratified sampling* to VEGAS. Samples per hypercube of a stratification grid are re-allocated according to the estimated per-cube variance. The paper also discusses hybrids with MISER. This is the closest classical counterpart to DREIS: a fixed grid of strata with an adaptive per-cell sample budget.

**MISER.** W. H. Press, G. R. Farrar. *Recursive Stratified Sampling for Multidimensional Monte Carlo Integration.* Computers in Physics 4(2) (1990) 190–195. doi:10.1063/1.4822899. (Also described in *Numerical Recipes*, §7.8 in the 2nd edition.)

- **Basis.** The variance of a stratified estimator is minimised by giving each sub-region samples in proportion to its standard deviation (Neyman allocation).
- **Algorithm.** Spend a small fraction of the budget on exploratory points. For **each of the d coordinate axes**, estimate the variance of the two halves if the region were bisected along that axis. **Bisect along the axis that minimises the combined variance**, give the remaining samples to the two halves roughly in proportion to their estimated standard deviations, and recurse down to a depth/size limit.
- **Relation to us.** MISER is the model for direction-adaptive splitting. Its splits are binary, on one axis, at the midpoint, and the axis is chosen from the *data*. Each sample's weight is the region volume divided by the region's sample count, so the measure is respected by construction. (Algorithm summary checked against the GNU Scientific Library documentation of `gsl_monte_miser`.)

**Foam.** S. Jadach. *Foam: A general-purpose cellular Monte Carlo event generator.* Comput. Phys. Commun. 152(1) (2003) 55–100. doi:10.1016/S0010-4655(02)00755-5. arXiv:physics/0203033.

- **Exploration phase.** Foam builds a "foam" of cells, which can be hyper-rectangles or simplices, by **recursive binary splitting** starting from the root cell. The cell to split is the one with the largest loss (or one drawn in proportion to its loss). The split is a hyperplane perpendicular to one edge. The edge and the cut position are chosen from histograms of exploratory samples to maximise the drop in the loss. The loss is either the maximum weight or the variance.
- **Generation phase.** Pick a **cell with probability ∝ its integral, i.e. (constant density in the cell) × (cell volume)**, draw a point uniformly inside it, and attach a weight.
- **Relation to us.** Foam is the closest MC analogue of DG-DREIS. It has an adaptive cell partition, cell mass ∝ volume × density, and importance weights. It differs from us in four ways: splits are binary, the split position is *optimised* rather than at the midpoint, the target function is static (no training dynamics, no merging), and there is no neighbour propagation.

**Practical path guiding (a graphics analogue with split *and* merge).** T. Müller, M. Gross, J. Novák. *Practical Path Guiding for Efficient Light-Transport Simulation.* Computer Graphics Forum 36(4) (2017) 91–100. doi:10.1111/cgf.13227.

- **Structure.** An "SD-tree": a spatial binary tree whose leaves hold directional **quadtrees** for importance-sampling incident light.
- **Refinement.** In the published pseudo-code, a quadtree node is subdivided into four children when its share of the total flux exceeds a threshold ρ, and each child inherits **a quarter of the parent's flux** (a mass-conserving split). Children are pruned back when the node's share falls below ρ. The spatial binary tree splits a leaf along alternating axes once its sample count exceeds c·√(2^k), where k is the iteration.
- **Sampling.** Directions are drawn by descending the quadtree in proportion to the children's energies, so the density is energy/area.
- **Relation to us.** This is a mature, non-PINN example of an iteratively re-fitted quadtree with split/merge and mass-conserving children. It is the closest structural analogue of DG-DREIS's split (p/4 per child) and merge rules. (The ρ value was not checked.)

---

## 4. Adaptive mesh refinement in numerical PDEs

This section gives just enough background to place the split/merge rule: it is h-refinement plus coarsening driven by an a posteriori indicator.

**Block-structured AMR.**

- M. J. Berger, J. Oliger. *Adaptive mesh refinement for hyperbolic partial differential equations.* J. Comput. Phys. 53(3) (1984) 484–512. doi:10.1016/0021-9991(84)90073-1.
- M. J. Berger, P. Colella. *Local adaptive mesh refinement for shock hydrodynamics.* J. Comput. Phys. 82(1) (1989) 64–84. doi:10.1016/0021-9991(89)90035-1.

Cells are flagged by a local error estimate (Richardson extrapolation in Berger–Oliger). Flagged cells are clustered into finer rectangular patches, refined in both space and time with time sub-cycling, and re-gridded periodically as features move. Berger–Colella make this conservative for shock hydrodynamics: patches are aligned with the coarse grid and fluxes are corrected at coarse/fine interfaces. For us the relevant ideas are (i) dynamic re-gridding to follow moving features such as a Burgers shock or a VCMS source, and (ii) refinement of *time* as well as space.

**Quadtree / octree meshes.**

- R. A. Finkel, J. L. Bentley. *Quad trees: a data structure for retrieval on composite keys.* Acta Informatica 4(1) (1974) 1–9. doi:10.1007/BF00288933.
- H. Samet. *The Quadtree and Related Hierarchical Data Structures.* ACM Computing Surveys 16(2) (1984) 187–260. doi:10.1145/356924.356930.
- C. Burstedde, L. C. Wilcox, O. Ghattas. *p4est: Scalable Algorithms for Parallel Adaptive Mesh Refinement on Forests of Octrees.* SIAM J. Sci. Comput. 33(3) (2011) 1103–1133. doi:10.1137/100791634.

In tree-based AMR, refinement replaces a leaf by its 2^d children (four children in 2-D), and coarsening replaces a *complete sibling family* by its parent. This is exactly DG-DREIS's merge rule. Production codes usually also enforce 2:1 balance, meaning neighbouring leaves differ by at most one level. DG-DREIS does not enforce balance. Instead it uses contact-length-weighted adjacency, which is one way to handle neighbours of unequal size.

The binary analogue is the k-d tree: J. L. Bentley. *Multidimensional binary search trees used for associative searching.* Comm. ACM 18(9) (1975) 509–517. doi:10.1145/361002.361007. It splits one axis at a time, the same geometry as MISER and Foam.

**A posteriori error estimators and marking.**

- I. Babuška, W. C. Rheinboldt. *Error estimates for adaptive finite element computations.* SIAM J. Numer. Anal. 15(4) (1978) 736–754. doi:10.1137/0715049. Local, computable error indicators. An optimal mesh roughly *equidistributes* the error across elements, and elements whose indicator is too large get refined.
- O. C. Zienkiewicz, J. Z. Zhu. *A simple error estimator and adaptive procedure for practical engineering analysis.* Int. J. Numer. Methods Eng. 24(2) (1987) 337–357. doi:10.1002/nme.1620240206. Recovery-type (gradient-smoothing) estimator. R-PINN (§5) imports this idea into PINNs.
- W. Dörfler. *A convergent adaptive algorithm for Poisson's equation.* SIAM J. Numer. Anal. 33(3) (1996) 1106–1124. doi:10.1137/0733054. "Bulk" marking: refine the smallest set of elements that carries a fixed fraction θ of the total estimated error. This is a principled alternative to the threshold-relative-to-mean rule we use now.
- L. Formaggia, S. Perotto. *New anisotropic a priori error estimates.* Numer. Math. 89(4) (2001) 641–667. doi:10.1007/s002110100273. A representative reference for *anisotropic* adaptation: elements are stretched along the direction where the solution varies slowly. It supports the idea that a cell should not always split isotropically.

**What DG-DREIS takes from AMR:**

- The ESTIMATE–MARK–REFINE/COARSEN loop.
- Splitting into complete sibling families and merging them back.
- A depth cap (D_max).
- Thresholded marking.

**What differs from AMR:**

- A FEM mesh carries the *solution space*. Our cells carry only the *sampling distribution*; the PINN is a global ansatz and refinement does not add degrees of freedom.
- The "error" is the PINN residual of a model that changes during training, so the indicator is non-stationary. This is why DREIS's EMA and probing, and our merging, matter.

---

## 5. Closest prior art: PINN sampling with mesh refinement, cells or stratification (2023–2026)

Search: about 15 targeted web and Crossref queries on 2026-10-14. Query terms included "PINN quadtree / octree / kd-tree / AMR / h-adaptive / stratified / hierarchical / grid refinement / a posteriori". **No paper was found that combines (a) a hierarchical quadtree/binary-tree partition with split *and* merge, (b) a regional importance-sampling distribution with importance weights in the PINN loss, and (c) neighbour propagation.** The nearest works, from most to least similar:

1. **h-adaptive collocation for PINNs.** J. Trynda, P. Maczuga, A. Oliver-Serra, L. E. García-Castillo, R. Schaefer, M. Woźniak. *An h-adaptive collocation method for Physics-Informed Neural Networks.* J. Comput. Sci. 91 (2025) 102684. doi:10.1016/j.jocs.2025.102684. Open access, CC BY-NC. Institutional copies: e-archivo.uc3m.es and accedacris.ulpgc.es. A preprint titled *Physics-Informed Neural Network with Adaptive Mesh Refinement* is on SSRN (doi:10.2139/ssrn.5148446). **Full text read 2026-10-19.**

   - **Mechanism (from the paper, not the abstract).** A nested *h*-FEM mesh (longest-edge and related refinements) is a *guiding mesh* for collocation, not a PDE discretisation. Elements with mean residual / element size above a tolerance are **broken** (refined). “Release” means *stop refining*, not coarsen: there is **no merge of sibling cells**. A **fixed** collocation budget *N* is then placed by roulette: pick an element with probability proportional to a piecewise-constant density ρ, then draw uniformly *inside* that element. After adaptation, ρ_i is set from the residual L2 norm on the element and renormalised. The starting density is **1 / n_elements** (equal per element, not area-weighted). There is no regional energy, no neighbour-energy fallback, and no tempered importance weights in the PINN loss.
   - **Experiments.** 1-D and 2-D elliptic / advection-dominated problems with boundary layers. The authors list a *temporal* mesh as future work; the reported tests are not DREIS-style space-time (x, t) PINN training.
   - **Closeness:** this remains the **closest prior art** for “refine cells by residual, then sample in the refined mesh”. That core idea is not new.
   - **What it is not:** DREIS-style probed energy, neighbour propagation, tempered regional IS, a quadtree with split *and* merge, or measure-consistent area weighting of region probabilities. Overlap with DG-DREIS is therefore **not large enough** to collapse claim 1 below to a footnote.
2. **R-PINN.** R. Lu, J. Jia, Y. J. Lee, Z. Lu, C.-S. Zhang. *R-PINN: Recovery-type a-posteriori estimator enhanced adaptive PINN.* J. Comput. Phys. 551 (2026) 114684. doi:10.1016/j.jcp.2026.114684. arXiv:2506.10243.

   - **Mechanism:** a *fixed* quasi-uniform triangulation (default 50×50 with diagonals) and a Zienkiewicz–Zhu-type gradient-recovery indicator η_K per element. The top ~2% of elements by η get the adaptive point budget in proportion to η, and points are drawn uniformly inside each element. Adaptive points are redrawn every round, on top of fixed Sobol background points.
   - **What it lacks:** no mesh refinement or coarsening and no importance weights. All reported experiments are forward problems.
   - **Closeness:** very close to DREIS's "cell indicator → per-cell point allocation", but with a fixed mesh, so it is not a competitor for the dynamic-grid part.
3. **ASM I/II** (Mao & Meng 2023, §2.1). Fixed uniform subdomains, the worst subdomain gets new points, and points only accumulate.
4. **GRAR-PINN.** L. Gao, D. Zhang, Y. Chen, Y. Tu, X. Zhang, X. Li. *Grid residual adaptive resampling for physics-informed neural networks to solve incompressible Navier–Stokes equations.* J. Appl. Phys. 137(15) (2025) 154702. doi:10.1063/5.0253222. **Full text read 2026-10-19 (open access).**

   - **Mechanism.** Initial collocation points come from Latin hypercube sampling. Residuals are then evaluated on a **fixed evaluation grid**. Around the grid points with the largest residuals, the method draws extra Latin-hypercube samples inside **rectangles centred on those grid points**, retrains, and keeps low-residual added points. Resampling stops when the mean grid residual falls below ε or a resample cap S is hit (reported S = 30 on the cylinder).
   - **What it lacks:** no quadtree, no split/merge of cells, no regional energy field, no neighbour propagation, no tempered IS weights. The “grid” is a residual sensor, not a dynamic partition.
   - **Experiments.** 2-D incompressible Navier–Stokes (steady Kovasznay flow; triangular-cylinder flow reconstruction). This is a **fluids application** of residual resampling, not a general adaptive-collocation method paper.
5. **DMIS** (§2.1). An adaptive Delaunay mesh over re-selected seed points, used only to interpolate scores.
6. **Nabian et al. 2021** (§2.2). A fixed random Voronoi partition with piecewise-constant loss and unbiased weights. This is measure-consistent but not adaptive.
7. **VW-PINNs.** J. Song, W. Cao, F. Liao, W. Zhang. *VW-PINNs: A volume weighting method for PDE residuals in physics-informed neural networks.* Acta Mechanica Sinica 41(3), art. 324140 (published online 2024-07-30 per Crossref). doi:10.1007/s10409-024-24140-x. arXiv:2401.06196.

   - **Mechanism:** each residual is weighted by the *volume its collocation point occupies*, estimated with kernel density estimation. This corrects the bias toward crowded regions under non-uniform sampling.
   - **Reported result:** a 3× efficiency gain when added to an existing adaptive sampler on Burgers, and more than 10× lower error on an inverse problem.
   - **Closeness:** this is the PINN paper closest to our **measure-consistency** argument. It applies the correction at the loss level for arbitrary point clouds, whereas we apply it at the cell-probability level of a hierarchical partition.

**Also checked and judged not close:**

- Direct Grid Refinement (Nilabh & Grandia, arXiv:2306.08293, 2023): adds offset points around sampled points, with no cells.
- MPU-PINNs (Choi et al., arXiv:2607.14665, 2026): a coarse-to-fine *number* of points with parameter transfer, not spatially adaptive.
- Zhu et al., J. Comput. Phys. 540 (2025) 114283 (doi:10.1016/j.jcp.2025.114283): the reverse direction; PINN residuals guide refinement of a *CFD* mesh.
- Annealed adaptive importance sampling (Zhang, Li, Liu, J. Comput. Phys. 521 (2025) 113561, doi:10.1016/j.jcp.2024.113561): mixture proposals for high dimensions.
- QR-DEIM point selection (arXiv:2501.07700).
- Hessian-based "provably accurate" sampling (Caradot et al., arXiv:2504.00910; we did not check how it partitions the domain).
- AB-PINNs (arXiv:2510.08924): residual-driven *domain decomposition* of the network, not of the sampler.
- ASRR-PINN (Zhou, Tang, Chen, DAC 2025, doi:10.1109/dac63849.2025.11133325): **method read 2026-10-19** (IEEE DAC paper + author summary). For 3D-IC *thermal analysis*: the 3-D domain is split into sub-blocks, high-gradient blocks are recursively subdivided, points are resampled, and the loss is **volume-weighted** to avoid local overfitting. Fourier-series boundary embedding removes BC terms from the loss. This is the PINN paper closest to our *volume/area weighting* besides VW-PINNs, but it is an application-specific thermal solver (no DREIS energy, no neighbour propagation, no tempered IS, no space-time PINN grid). It does **not** displace claim 1.
- Explicit *stratified-sampling* variance analyses for PINN collocation: beyond Latin hypercube as a non-adaptive baseline (studied in Wu et al. 2023), we found none.

---

## 6. Adaptive sampling in PINN inverse problems (professor's question)

**FI-PINNs, Part III: inverse problems.** W. Liu, L. Yan, T. Zhou, Y. Zhou. *Failure-Informed Adaptive Sampling for PINNs, Part III: Applications to Inverse Problems.* CSIAM Trans. Appl. Math. 5(3) (2024) 636–670. doi:10.4208/csiam-am.so-2023-0059.
A truncated Gaussian mixture estimates the failure probability, serves as the error indicator, and generates new samples. It is applied to electrical impedance tomography (inverse conductivity) and to an inverse source problem in a parabolic PDE. This shows that residual-driven adaptive sampling carries over to inverse settings when the unknown parameter or field is learned jointly with u.

**ASM I/II on inverse Burgers** (Mao & Meng 2023, §3.2). The viscosity ν is learned from data of u, on 40×20 fixed subdomains. ASM II, which adds a gradient term, is reported to beat ASM I. This is the closest precedent: a *cell-based* adaptive sampler on our exact PDE in an inverse setting.

**VW-PINNs** (§5). The volume weighting reduced the inverse-problem error by more than an order of magnitude under non-uniform sampling. This suggests the **measure-consistency correction matters at least as much in inverse problems**.

**PINNACLE.** G. K. R. Lau, A. Hemachandra, S.-K. Ng, B. K. H. Low. *PINNACLE: PINN Adaptive ColLocation and Experimental Points Selection.* ICLR 2024. arXiv:2404.07662. Collocation *and* experimental (data) points are selected jointly using NTK-based criteria, with forward, inverse and transfer settings. This is relevant if the inverse extension also needs to choose where to place data.

**Our result (notebooks 14 and 14b, inverse Burgers, ν learned from 2,000 observations with 1% noise).**

* After 40k Adam steps, DREIS beats uniform (1.65× on u, 1.80× on ν) and our grid rescues a coarse start (1.37×, 1.44×), all 5/5. But no method had identified ν yet (errors 42–79%).
* After L-BFGS polishing on 10,000 fixed points drawn from each sampler's final distribution, every method recovers ν to ~0.5%, and uniform is slightly better than DREIS.
* So in this inverse setting adaptive sampling sped up the stochastic phase but not the final answer. Ours kept parity with the paper grid using about half the cells.

**gPINN.** J. Yu, L. Lu, X. Meng, G. E. Karniadakis. *Gradient-enhanced physics-informed neural networks for forward and inverse PDE problems.* CMAME 393 (2022) 114823. doi:10.1016/j.cma.2022.114823. Cited by DREIS. It combines gPINN with RAR and covers inverse problems. (We did not check which of its inverse experiments use RAR.)

**Takeaway for us.**

- Nothing in DREIS or DG-DREIS depends on the parameters being known. The PDE residual is still defined, and the sampler only acts on the residual term, not the data term.
- What changes is that the residual mixes "network error" with "parameter error". Early in training a wrong ν gives a large residual *everywhere*, which may flatten the energy field.
- The DREIS authors themselves list inverse problems as future work. A minimal test is inverse Burgers (learn ν), which is directly comparable to Mao & Meng.

---

## 7. Comparison table

| Method                               | Unit of adaptation                           | Refinement rule                                                                           | Bias correction                                                                                        | Split geometry                                                                                                                                                                                                     |
| ------------------------------------ | -------------------------------------------- | ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| RAR (Lu et al. 2021)                 | points (growing set)                         | add top-residual candidates while mean residual > tol                                     | none                                                                                                   | –                                                                                                                                                                                                                 |
| RAD / RAR-D (Wu et al. 2023)         | points (resample / add)                      | density ∝ \|ε\|^k/E[\|ε\|^k] + c over full pool                                        | none in original; tempered IS in DREIS benchmark                                                       | –                                                                                                                                                                                                                 |
| R3 (Daw et al. 2023)                 | points (fixed size)                          | retain residual > threshold, resample rest uniformly                                      | none                                                                                                   | –                                                                                                                                                                                                                 |
| Nabian et al. 2021                   | points via fixed Voronoi seeds               | q ∝ seed loss (piecewise constant)                                                       | unbiased 1/(Nq)                                                                                        | – (fixed random cells)                                                                                                                                                                                            |
| DMIS (Yang et al. 2023)              | points; Delaunay mesh over re-selected seeds | q ∝ interpolated residual; re-mesh on similarity drop                                    | tempered 1/(Nq)                                                                                        | adaptive unstructured triangles (interpolation only)                                                                                                                                                               |
| ASM I/II (Mao & Meng 2023)           | fixed uniform subdomains                     | worst-mean subdomain gets top-residual (/gradient) points                                 | none                                                                                                   | – (fixed)                                                                                                                                                                                                         |
| FI-PINNs (Gao et al. 2023)           | points                                       | sample failure region (residual > tol) via fitted proposal                                | none in loss                                                                                           | –                                                                                                                                                                                                                 |
| DAS-PINNs (Tang et al. 2023)         | points                                       | sample from flow fitted to residual²                                                     | none in loss                                                                                           | –                                                                                                                                                                                                                 |
| SA-PINN / causal                     | loss weights                                 | trainable ascent / exp(−cumulative residual in t)                                        | n/a (weighting is the mechanism)                                                                       | –                                                                                                                                                                                                                 |
| R-PINN (Lu et al. 2026)              | fixed triangle mesh                          | top ~2% elements get points ∝ recovery indicator                                         | none                                                                                                   | – (fixed)                                                                                                                                                                                                         |
| h-adaptive PINN (Trynda et al. 2025) | nested *h*-FEM guiding mesh                | break element if mean residual / size > tol; no merge                                     | residual-L2 density on elements; roulette then uniform-in-element; **not** area-weighted *p_r* | FEM longest-edge (etc.); 1-D/2-D, temporal mesh listed as future work                                                                                                                                              |
| GRAR-PINN (Gao et al. 2025)          | **fixed** residual grid                | add LHS points in rectangles around top-residual grid nodes                               | none                                                                                                   | – (fixed sensor grid; NS application)                                                                                                                                                                             |
| VW-PINNs (Song et al. 2024)          | loss weights                                 | weight ∝ KDE volume per point                                                            | volume weighting                                                                                       | –                                                                                                                                                                                                                 |
| ASRR-PINN (Zhou et al. 2025)         | recursive 3-D subregions                     | split high-gradient blocks; resample                                                      | volume-weighted residual loss                                                                          | 3-D-IC thermal application                                                                                                                                                                                         |
| **DREIS**                      | fixed cells                                  | probed energy + neighbour fallback + softmax smoothing; p ∝ (E+ε)^α mix                | tempered (Nq+ε)^(−τ)                                                                                | – (fixed grid)                                                                                                                                                                                                    |
| **DG-DREIS (ours)**            | **adaptive cells (quadtree leaves)**   | split hot leaves (relative threshold, depth ≤ D_max); merge cold complete sibling groups | tempered weights **+ area-weighted region mass** (p ∝ area × energy; child gets p/4)           | 2×2 default; direction-adaptive (x / t / both per cell, MISER-like; notebooks 12–13): ~10% more accurate than the quadtree at the same cell count on Burgers (confirmed on fresh seeds), neutral on Schrödinger |
| VEGAS (1978)                         | per-axis 1-D bins (separable)                | move bin edges to equalise ∫\|f\| per bin                                                | f/p weights (unbiased)                                                                                 | axis-separable, r-adaptive                                                                                                                                                                                         |
| VEGAS+ (2021)                        | VEGAS bins + strata                          | re-allocate samples per hypercube ∝ variance                                             | f/p                                                                                                    | as VEGAS                                                                                                                                                                                                           |
| MISER (1990)                         | recursive regions                            | bisect the axis minimising summed variance; Neyman-type allocation                        | volume/n weights (stratified)                                                                          | **binary, one data-chosen axis, midpoint**                                                                                                                                                                   |
| Foam (2003)                          | adaptive cells (rect./simplex)               | split cell with largest loss at optimised plane                                           | cell prob ∝ volume × density; weights                                                                | binary, chosen edge, optimised position                                                                                                                                                                            |
| Path guiding (2017)                  | quadtree + binary tree                       | split if flux share > ρ; prune if ≤ ρ                                                  | pdf = energy/area (children get ¼ flux)                                                               | 2×2 (directional), binary (spatial)                                                                                                                                                                               |
| Berger–Oliger / Berger–Colella AMR | refined patches                              | flag by error estimate, cluster, regrid                                                   | conservative coarse/fine fix-up                                                                        | rectangular patches, space + time                                                                                                                                                                                  |
| Quadtree AMR (p4est etc.)            | tree leaves                                  | refine/coarsen by indicator (e.g. Dörfler)                                               | n/a                                                                                                    | 2^d children, complete-family coarsening, 2:1 balance                                                                                                                                                              |

---

## 8. Novelty position (honest)

**Not new:**

- Refining a grid where the residual is high so that more collocation points go there is the explicit premise of h-adaptive PINN collocation (Trynda et al. 2025). It is also implicit in ASM, R-PINN and GRAR-PINN, all of which use fixed cells.
- Adaptive cell partitions with binary/quadtree splits, cell mass ∝ volume × density, and importance weights are textbook adaptive Monte Carlo (Foam, MISER, VEGAS) and standard in rendering (path guiding, including split/prune with mass-conserving children).
- Volume weighting of residuals in PINNs exists (VW-PINNs).
- An adaptive grid for DREIS is listed as future work in the DREIS paper itself.

**What DG-DREIS adds, as far as our search found:**

1. **A hierarchical, dynamic partition inside a regional importance sampler for PINNs.** It makes split and merge decisions from a cheap probed and propagated energy field, not from full-pool residuals or FEM-style quadrature. The neighbour propagation is carried onto a non-conforming quadtree through contact-weighted adjacency.
2. **An identified correctness condition, with experiments.** When a per-region sampler like DREIS is put on a refined grid, region probabilities must be area-weighted (measure-consistent). Otherwise each split multiplies the local sampling mass by 4. Our ablation shows the literal variant is catastrophic: 0.47×, worse than a fixed coarse grid. In MC this is a known principle. Our contribution is to show that it is *necessary* in the PINN/DREIS setting and to quantify what happens without it.
3. **Results framed as robustness, not peak accuracy.**
   - Protects against too-coarse starting grids: from 6×6, 1.69× better than fixed DREIS on 6×6.
   - Merging gives 29–42% fewer cells at equal error.
   - No accuracy gain at the paper's tuned grid with the quadtree; the one confirmed accuracy gain is from direction-adaptive splitting (point 4).
   - Inverse Burgers (notebooks 14/14b): faster convergence in the Adam phase, but no final advantage after L-BFGS polishing (§6).
4. **Direction-adaptive splitting (code 0.9.0; notebooks 12–13: ~10% more accurate than the quadtree at the same cell count on Burgers, 15/15 seeds and confirmed on fresh seeds; about half the added cells from a coarse start; neutral on Schrödinger; not made the default under the registered rule, see PROFESSOR_QA_OCT14.md)**, choosing x, t or both per cell as in MISER. This would be a new *combination* for PINN sampling. MISER, Foam and anisotropic AMR all precede it as ideas.

**Locked after reading Trynda, GRAR and ASRR (2026-10-19).** Trynda is FEM-style *h*-AMR **without** DREIS-style probed energy, neighbour propagation, tempered regional IS, or sibling merge. GRAR is a fixed residual-sensor grid that dumps extra LHS points into rectangles. ASRR recursively splits 3-D thermal subregions and volume-weights the loss, but is an IC-thermal application. **Keep the three-point contribution above.** Do not make direction-adaptive the default (registered rule). Word remaining uniqueness as "to our knowledge". The optional extra PDEs in `summary.md` §8 are **not** required by this overlap.

## 9. Why 2×2, and why binary splits

The 4-way split came from the **quadtree convention of 2-D AMR**: refine a leaf into its 2^d children and coarsen a complete family back (Finkel & Bentley 1974; Samet 1984; p4est). That convention exists for *mesh* reasons: conformity, 2:1 balance and simple data structures. Our cells carry only a sampling distribution, so those reasons do not apply.

Adaptive MC integrators, which face *our* problem, mostly use **binary splits along one data-chosen axis**:

- **MISER** bisects each region along the coordinate that minimises the combined variance of the two halves.
- **Foam** splits cells in two, perpendicular to an edge chosen by the drop in its loss.
- **k-d trees** split one axis at a time.
- **VEGAS** adapts each axis separately.
- In FEM, anisotropic adaptation (e.g. Formaggia & Perotto 2001) stretches elements along directions where the solution varies slowly.

**Our ablation agrees with this view:**

- **x-only splits** match 2×2 accuracy with about **5× fewer cells**. The Burgers shock is a thin band in x that lasts over a long time interval, so resolution is needed across x and not along t.
- **t-only splits** lose (0.65×).
- **3×3 splits** give no gain.
- Merging aside, the value is in *where* and *along which axis* resolution is added, not in the branching factor.

The proposed direction-adaptive rule follows MISER: for each hot cell, compare the residual imbalance between the two x-halves and the two t-halves, then split along the axis with the larger imbalance (or both if both are large). On Burgers it should rediscover the x-only behaviour automatically. On VCMS, with its diagonal moving source, it should choose both. Binary splits also make the "why not 5?" question moot: any branching factor is a sequence of binary splits, and the data decides which ones are made.

---

## 10. Reference list (checked)

| #  | Citation                                                                                              | DOI / id                                             |
| -- | ----------------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| 1  | Yu, Hou, He, Zhou, Feng, Lv. DREIS-PINN (preprint)                                                    | **none found**                                 |
| 2  | Wu, Zhu, Tan, Kartha, Lu. CMAME 403 (2023) 115671                                                     | 10.1016/j.cma.2022.115671; arXiv:2207.10289          |
| 3  | Daw, Bu, Wang, Perdikaris, Karpatne. ICML 2023, PMLR 202:7264–7302                                   | arXiv:2207.02338                                     |
| 4  | Mao, Meng. Appl. Math. Mech. (Engl. Ed.) 44(7) (2023) 1069–1084                                      | 10.1007/s10483-023-2994-7; arXiv:2302.08035          |
| 5  | Yang, Qiu, Fu. AAAI 37(4) (2023) 5375–5383                                                           | 10.1609/aaai.v37i4.25669; arXiv:2211.13944           |
| 6  | Lu, Meng, Mao, Karniadakis. SIAM Rev. 63(1) (2021) 208–228                                           | 10.1137/19M1274067; arXiv:1907.04502                 |
| 7  | Nabian, Gladstone, Meidani. Comput.-Aided Civ. Infrastruct. Eng. 36(8) (2021) 962–977                | 10.1111/mice.12685; arXiv:2104.12325                 |
| 8  | Gao, Yan, Zhou. SIAM J. Sci. Comput. 45(4) (2023) A1971–A1994                                        | 10.1137/22M1527763; arXiv:2210.00279                 |
| 9  | Gao, Tang, Yan, Zhou. Commun. Appl. Math. Comput. 6(3) (2024) 1720–1741                              | 10.1007/s42967-023-00312-7                           |
| 10 | Liu, Yan, Zhou, Zhou. CSIAM Trans. Appl. Math. 5(3) (2024) 636–670                                   | 10.4208/csiam-am.so-2023-0059                        |
| 11 | Tang, Wan, Yang. J. Comput. Phys. 476 (2023) 111868                                                   | 10.1016/j.jcp.2022.111868; arXiv:2112.14038          |
| 12 | McClenny, Braga-Neto. J. Comput. Phys. 474 (2023) 111722                                              | 10.1016/j.jcp.2022.111722; arXiv:2009.04544          |
| 13 | Wang, Sankaran, Perdikaris. CMAME 421 (2024) 116813                                                   | 10.1016/j.cma.2024.116813; arXiv:2203.07404          |
| 14 | Anagnostopoulos, Toscano, Stergiopulos, Karniadakis. CMAME 421 (2024) 116805                          | 10.1016/j.cma.2024.116805                            |
| 15 | Hao et al. PINNacle. NeurIPS 37 (2024) 76721–76774                                                   | 10.52202/079017-2442                                 |
| 16 | Katharopoulos, Fleuret. ICML 2018, PMLR 80:2525–2534                                                 | arXiv:1803.00942                                     |
| 17 | Feng, Hu, Huang, Tang, Huang, Lv. DSAIS-PINN. Neurocomputing 648 (2025) 130578                        | 10.1016/j.neucom.2025.130578                         |
| 18 | Gao, Zhang, Chen, Li, Li, Peng. Eng. Appl. Artif. Intell. 158 (2025) 111283                           | 10.1016/j.engappai.2025.111283                       |
| 19 | Jiao, Li, Lu, Yang, Yuan. Eng. Appl. Artif. Intell. 135 (2024) 108770                                 | 10.1016/j.engappai.2024.108770                       |
| 20 | Yang, Yang, Deng, He. Neural Netw. 180 (2024) 106706                                                  | 10.1016/j.neunet.2024.106706                         |
| 21 | Lin, Chen. Physica D 481 (2025) 134878                                                                | 10.1016/j.physd.2025.134878                          |
| 22 | Gao, Wang. J. Comput. Phys. 475 (2023) 111848                                                         | 10.1016/j.jcp.2022.111848                            |
| 23 | Wu, Luo, Ma, Wang, Long. RoPINN. NeurIPS 37 (2024) 110494–110532                                     | 10.52202/079017-3508                                 |
| 24 | Visser, Heinlein, Giovanardi. PACMANN. CMAME 452 (2026) 118723                                        | 10.1016/j.cma.2025.118723                            |
| 25 | Yu, Lu, Meng, Karniadakis. gPINN. CMAME 393 (2022) 114823                                             | 10.1016/j.cma.2022.114823                            |
| 26 | Lepage. J. Comput. Phys. 27(2) (1978) 192–203                                                        | 10.1016/0021-9991(78)90004-9                         |
| 27 | Lepage. J. Comput. Phys. 439 (2021) 110386                                                            | 10.1016/j.jcp.2021.110386; arXiv:2009.05112          |
| 28 | Press, Farrar. Computers in Physics 4(2) (1990) 190–195                                              | 10.1063/1.4822899                                    |
| 29 | Jadach. Comput. Phys. Commun. 152(1) (2003) 55–100                                                   | 10.1016/S0010-4655(02)00755-5; arXiv:physics/0203033 |
| 30 | Müller, Gross, Novák. Comput. Graph. Forum 36(4) (2017) 91–100                                     | 10.1111/cgf.13227                                    |
| 31 | Berger, Oliger. J. Comput. Phys. 53(3) (1984) 484–512                                                | 10.1016/0021-9991(84)90073-1                         |
| 32 | Berger, Colella. J. Comput. Phys. 82(1) (1989) 64–84                                                 | 10.1016/0021-9991(89)90035-1                         |
| 33 | Finkel, Bentley. Acta Inform. 4(1) (1974) 1–9                                                        | 10.1007/BF00288933                                   |
| 34 | Samet. ACM Comput. Surv. 16(2) (1984) 187–260                                                        | 10.1145/356924.356930                                |
| 35 | Bentley. Commun. ACM 18(9) (1975) 509–517                                                            | 10.1145/361002.361007                                |
| 36 | Burstedde, Wilcox, Ghattas. SIAM J. Sci. Comput. 33(3) (2011) 1103–1133                              | 10.1137/100791634                                    |
| 37 | Babuška, Rheinboldt. SIAM J. Numer. Anal. 15(4) (1978) 736–754                                      | 10.1137/0715049                                      |
| 38 | Zienkiewicz, Zhu. Int. J. Numer. Methods Eng. 24(2) (1987) 337–357                                   | 10.1002/nme.1620240206                               |
| 39 | Dörfler. SIAM J. Numer. Anal. 33(3) (1996) 1106–1124                                                | 10.1137/0733054                                      |
| 40 | Formaggia, Perotto. Numer. Math. 89(4) (2001) 641–667                                                | 10.1007/s002110100273                                |
| 41 | Trynda, Maczuga, Oliver-Serra, García-Castillo, Schaefer, Woźniak. J. Comput. Sci. 91 (2025) 102684 | 10.1016/j.jocs.2025.102684                           |
| 42 | Lu, Jia, Lee, Lu, Zhang. R-PINN. J. Comput. Phys. 551 (2026) 114684                                   | 10.1016/j.jcp.2026.114684; arXiv:2506.10243          |
| 43 | Gao, Zhang, Chen, Tu, Zhang, Li. GRAR-PINN. J. Appl. Phys. 137(15) (2025) 154702                      | 10.1063/5.0253222                                    |
| 44 | Song, Cao, Liao, Zhang. VW-PINNs. Acta Mech. Sin. 41(3) 324140 (online 2024)                          | 10.1007/s10409-024-24140-x; arXiv:2401.06196         |
| 45 | Lau, Hemachandra, Ng, Low. PINNACLE. ICLR 2024                                                        | arXiv:2404.07662                                     |
| 46 | Zhang, Li, Liu. J. Comput. Phys. 521 (2025) 113561                                                    | 10.1016/j.jcp.2024.113561                            |
| 47 | Zhu, Zhao, Zhou, Liang, Bian. J. Comput. Phys. 540 (2025) 114283                                      | 10.1016/j.jcp.2025.114283                            |
| 48 | Zhou, Tang, Chen. ASRR-PINN. DAC 2025, pp. 1–7                                                       | 10.1109/dac63849.2025.11133325                       |

## 11. What could not be verified

- **DREIS itself:** no public arXiv, DOI or journal record found. Cite it as an unpublished preprint.
- **Trynda et al. 2025, GRAR-PINN, ASRR-PINN:** full texts now read (2026-10-19). See §5 and §8. ScienceDirect still 403's automated downloads; institutional OA copies were used for Trynda.
- **DSAIS-PINN, Global–local resampling:** metadata verified on Crossref. Method descriptions come only from titles or from the DREIS paper.
- **R3's retain threshold being exactly the mean residual:** this is from our reading of the paper, not re-checked in this pass.
- **Path guiding:** the threshold value ρ and the details of the merge rule beyond "prune children" were not checked.
- **MISER allocation:** the exact exponent used in Press & Farrar's allocation heuristic was not checked. The text says "roughly ∝ σ".
- **gPINN:** which of its inverse experiments use RAR was not checked.
- **Hessian-based sampling (arXiv:2504.00910):** how it partitions the domain was not checked.
