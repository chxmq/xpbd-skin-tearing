# Fiber-resolved crack-band damage for position-based skin tearing

Simulation of skin tearing with damage that follows the collagen fibers. Skin is modeled as a thin anisotropic
membrane (Gasser–Ogden–Holzapfel, two fiber families, human back-skin parameters of Ní Annaidh et al. 2012).
Each fiber family softens from its own damage onset, and the softening is regularized with the crack band model,
so the energy dissipated per unit crack area does not depend on the element size. The same discrete model runs in
a quasi-static Newton solver and in extended position-based dynamics (XPBD), and Rivara bisection refines elements
before damage starts, down to the size bound of the crack band.

## Layout

| Path | Contents |
|---|---|
| `sim/` | Model and solvers: `material.py` (GOH membrane), `mesh.py` (specimens), `damage.py` and `damage_nb.py` (crack-band fiber damage, NumPy and Numba), `qs.py` (quasi-static Newton), `xpbd.py` (XPBD energy constraints), `rivara.py` (longest-edge bisection), `tensile.py` (tensile-test driver) |
| `experiments/` | One driver per experiment (E1–E5), analysis scripts, figures, demo video |
| `tests/` | Gradient checks, closed-form uniaxial response, Rivara conformity, NumPy/Numba agreement |
| `data/` | Summary statistics of Ní Annaidh et al. (2012), Table 3; the E2 test protocol |
| `results/` | Run outputs (JSON, CSV) and summaries; `results/no_hold/` holds the convergence comparison |
| `figs/` | Figures drawn by the experiment scripts |

## Setup

Python 3.12. The demo video needs `ffmpeg`.

```sh
pip install -r requirements.txt
python -m pytest tests
```

## Experiments

Every script documents its stages and options in its docstring. The stored results were produced with:

| | Experiment | Command |
|---|---|---|
| E1 | XPBD against the closed-form uniaxial response | `python experiments/e1_verification.py` |
| E2 | Calibration on 0° and 90°, held-out 45° prediction | `python experiments/e2_calibration.py elastic calibrate full report` |
| | Sensitivity analyses listed in the protocol | `python experiments/e2_sensitivity.py` |
| E3 | Pure-shear tear, quasi-static | `python experiments/e3_pureshear.py run` |
| | Fracture-energy sweep | `E3_G=<G> python experiments/e3_pureshear.py run cb 0.4` |
| | Energy balance of the tear | `python experiments/e3_mechanism.py` |
| | Pure-shear tear, XPBD | `python experiments/e3_xpbd.py run` |
| | Crack-band remedies in XPBD (budget erosion, bounded damage rate; off by default) | `python experiments/e3_remedies.py jobs full`, each line with `one`, then `report full` |
| | Coupled per-element XPBD solve against the scalar solver, E1 and E3x (`coupled=True`; off by default) | `python experiments/coupled_xpbd.py jobs full`, each line with `one`, then `report full` |
| E4 | Fiber-guided crack deflection | `E4_SEEDS=all python experiments/e4_deflection.py run` |
| E5 | Refinement ahead of damage, quasi-static | `E5_SEEDS=all python experiments/e5_adaptive.py run` |
| | Refinement in XPBD | `python experiments/e5_xpbd.py run` |

The quasi-static drivers hold the clamps while the staggered damage loop has not converged. With `E3_HOLD=0`,
`E4_HOLD=0` or `E5_HOLD=0` they advance the clamps regardless and write to `results/no_hold/`, the comparison that
shows the held runs are converged. `report` instead of `run` prints each experiment's summary. The full set takes
several hours on a laptop.

`python experiments/demo.py` pulls three notched sheets to failure (fibers along the pull, across it, and an
isotropic control) and writes a video to `results/demo/`.

## Data

`data/annaidh2012_table3.csv` holds the group means and standard deviations of Ní Annaidh et al., "Characterization
of the anisotropic mechanical properties of excised human skin," *J. Mech. Behav. Biomed. Mater.*, vol. 5, no. 1,
pp. 139–148, 2012. `data/preregistration.md` fixes the E2 calibration and the held-out 45° test; it was committed
before any damage simulation, and later changes are logged at its end.
