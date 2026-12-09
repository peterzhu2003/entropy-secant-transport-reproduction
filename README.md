# Entropy-secant finite-volume transport

Reproduction code and numerical results for *An entropy-secant finite volume scheme for full-tensor transport with heterogeneous Freundlich sorption and reaction*.

## Setup and checks

Use Python 3.12. Run these commands from the repository root:

```sh
python -m pip install -r code/requirements.txt
python code/verify.py
python code/verify_extensions.py
python code/verify_revision.py
python code/verify_strengthening.py
```

## Paper experiments

| Case | Reproduce | Archived results under `code/results/` |
| --- | --- | --- |
| 1. Full-tensor spatial refinement | `python code/run_extensions.py G G2` | `G_full_tensor.csv`, `G2_dirichlet.csv` |
| 2. Dry injection with heterogeneous storage and reaction | `python code/run_extensions.py H` | `H_heterogeneous.csv`, `H_heterogeneous.npz`, `H_sorbed_snapshots.npz` |
| 3. Temporal accuracy and work–precision | `python code/run_revision.py K` | `K_work_precision.csv`, `K_work_precision_raw.csv`, `K_targets.csv` |
| 4. Solver timings and storage | `python code/run_revision.py L` | `L_efficiency.csv`, `L_efficiency_raw.csv` |
| 5. Vacuum robustness | `python code/run_all.py E` | `E_vacuum.csv`, `failures.json` |
| 6. Mapped advection and diffusion | `python code/run_strengthening.py O` | `O_mapped_refinement.csv` |

Run timed experiments one at a time. Wall-clock results depend on hardware, software and competing processes. Runs write under `code/results/` and may replace the archived output for that case. The archived tables, data arrays, figures and Origin projects are provided for direct inspection.

Use `python code/publication_figures.py` to redraw the spatial-refinement, concentration, and mass-budget figures. The two `origin_*.py` scripts require Origin and `originpro`. The conceptual groundwater schematic uses TeX Live and PyMuPDF to regenerate its vector artwork. Generated manuscript-side copies go to `manuscript/`.
