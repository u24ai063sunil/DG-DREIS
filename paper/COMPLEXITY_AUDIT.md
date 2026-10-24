# Complexity audit linked to the implementation

| Operation | Implementation | Bound |
|---|---|---|
| Leaf assignment and CSR rebuild | `Grid._rebuild`: `np.argsort(self.leaf_of)` | `Theta(N_pool log N_pool)` time; `Theta(N_pool + L)` persistent storage |
| Contact adjacency | `Grid._adjacency`: dense chunked comparisons for every leaf pair | `Theta(L^2)` time; `Theta(C L)` transient chunk storage for chunk size `C`; CSR storage `Theta(nnz)` |
| Gumbel-top-k region selection | `RegionalSampler.select_regions`: generate `L` keys and `np.argpartition` | `Theta(L)` expected time for fixed `k`; `Theta(L)` temporary storage |
| Probe allocation | `RegionalSampler.allocate` | `Theta(B_R)` time and storage |
| Point sampling within leaves | `Grid.sample_in` | `Theta(B_P)` time after CSR rebuild |
| Collocation draw | `RegionalSampler.sample`: categorical draw over `L` probabilities plus CSR lookup | `Theta(L + B)` at the stated NumPy implementation level |
| Split eligibility | `RegionalSampler.grid_event` | `Theta(L + M_elig log M_elig)` due to sorting eligible leaves |
| Merge eligibility and rebuild | `RegionalSampler._merge_phase` plus `Grid.merge` | `Theta(L)` eligibility work plus rebuild costs above |

The sparse output of `_adjacency` does not make construction linear: the
implementation tests all leaf pairs. Typical `nnz` can be linear while the
construction remains quadratic. Timing claims require the missing benchmark
logs and environment metadata.
