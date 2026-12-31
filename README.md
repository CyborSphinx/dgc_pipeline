# dgc_pipeline

Code accompanying the PNAS Brief Report:

> **Geometric Synthesis Method for Identifying Linearity in High-Rank Trajectory Data**  
> Yifan Li

## Repository Structure

```text
dgc_pipeline/
├── __init__.py                    # Public package exports
├── fusion.py                      # Core geometric synthesis operator (FusedOperatorBuilder)
└── trajectory.py                  # Waddington-OT data I/O & expected-path trajectory builder
synthetic_validation.ipynb         # Reproduces Fig. 1 and SI Appendix Section S1 (synthetic benchmarks)
concentration_of_measure.ipynb     # Reproduces SI Appendix Section S3 (Diaconis-Freedman / Hall-Li checks)
plot_wot_combined.py               # Reproduces Fig. 2 (WOT whitened diagnostics, rollouts, Myc/Sox2 loadings)
requirements.txt                   # Python dependencies
```

## Installation

```bash
pip install -r requirements.txt
```

## Reproducing the Results

1. **Synthetic Validation (Fig. 1, SI Section S1):**  
   Run `synthetic_validation.ipynb` directly (self-contained; requires no external dataset).

2. **Waddington-OT Analysis (Fig. 2, SI Sections S2–S6):**  
   Download the Waddington-OT serum reprogramming dataset from <https://broadinstitute.github.io/wot/tutorial/> and build the cached expected-path trajectory array `traj_cache.npz` via `TrajectoryBuilder` (`dgc_pipeline/trajectory.py`). Then run:
   - `python plot_wot_combined.py` to generate Fig. 2 (`fig_wot_combined.pdf`).
   - `concentration_of_measure.ipynb` to reproduce the full standardized and active-subspace whitened diagnostics.

## Minimal Usage Example

```python
import numpy as np
from dgc_pipeline import FusedOperatorBuilder

# traj: array of shape (L, K, G) -> L trajectories, K time points, G features
D_fused = FusedOperatorBuilder().build(
    traj,
    explained_variance_threshold=0.95,
    eps_fuse=0.05,
    pair_lineages=True,
    pair_seed=0,
)
A_synth = np.eye(traj.shape[2]) + D_fused
```
