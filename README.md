# Skin tearing with position-based dynamics

Simulator for the tearing of thin anisotropic membranes such as skin, written in Python with Numba.

- Gasser–Ogden–Holzapfel membrane with two collagen fiber families, damaged separately
- crack band softening: the softening is scaled with the element size
- solvers: extended position-based dynamics (XPBD), quasi-static Newton, explicit and implicit finite elements
- mesh refinement ahead of the damage (Rivara bisection), optional crack tracking
- optional CUDA versions of the XPBD and explicit finite element steps (need CuPy; the XPBD one also Linux with a C compiler)

## Setup

Python 3.12. The videos need `ffmpeg`.

```sh
pip install -r requirements.txt
python -m pytest tests
```

Three notched sheets pulled to failure, written as a video to `results/demo/`:

```sh
python experiments/demo.py
```

## Layout

| Path | Contents |
|---|---|
| `sim/material.py`, `sim/mesh.py` | material law, specimen meshes |
| `sim/damage.py`, `sim/damage_nb.py`, `sim/damage_scalar.py` | crack band with one damage variable per fiber family (NumPy, Numba) and with a single one |
| `sim/xpbd.py`, `sim/xpbd_gpu.py` | XPBD |
| `sim/qs.py`, `sim/tensile.py` | quasi-static Newton solver, tensile test |
| `sim/fem_explicit.py`, `sim/fem_gpu.py`, `sim/fem_implicit.py`, `sim/fem_fast.py` | dynamic finite elements: central differences, backward Euler and trapezoidal rule, compiled backward Euler for few steps per frame |
| `sim/rivara.py`, `sim/crack_tracking.py`, `sim/path_band.py` | refinement, crack tracking, cracks grown on their energy release rate |
| `experiments/` | one or more scripts per test, and the demo |
| `tests/` | unit and regression tests |
| `data/` | measured strength, stretch and stiffness of human skin |
| `results/` | output of the runs (JSON, CSV, NPZ; about 860 MB) |

## Experiments

The docstring of each script lists its commands and options. `report`, where a script has it, prints the tables of the stored runs
(`e3_tracking.py report --ring`, `coupled_xpbd.py report screen`, `e3_rivlin_thomas.py report <files>`).

| | Test | Script |
|---|---|---|
| E1 | undamaged strips against closed-form solutions | `e1_verification.py`, `e1_extra.py run`, `e1_wave_sources.py run` |
| E2 | onset of damage fitted to tensile tests at 0° and 90° | `e2_calibration.py elastic calibrate full report`, `e2_sensitivity.py`, `e2_identifiability.py`, `e2_onset_location.py` |
| E3 | tear of a clamped strip, quasi-static | `e3_pureshear.py run`, `e3_tracking.py run --ring`, `e3_pathband.py run`, `e3_scalar.py` |
| | the same in XPBD | `e3_xpbd.py run`, `e3_remedies.py`, `coupled_xpbd.py`, `e3x_pathband.py` |
| | the same with finite elements | `e3_fem.py`, `e3_implicit.py` |
| | the same with other damage models and meshes, XPBD and finite elements | `e3_scalar_dyn.py`, `e3_ablation.py`, `e3_rows.py` |
| | energies of the stored tears | `e3_mechanism.py`, `e3_eta_map.py`, `e3_rivlin_thomas.py` |
| E4 | direction of a free crack against the fiber direction | `e4_deflection.py run`, `e4_tracking.py run`, `e4_pathband.py` |
| E5 | refinement ahead of the damage | `e5_adaptive.py run`, `e5_xpbd.py run`, `e5_xpbd.py interactive` |
| E6 | the strip of E3 at fracture energies of 2, 10 and 20 N/mm | `E3_G=<G> python experiments/e3_pureshear.py run cb 0.4` |
| E7 | tearing forces of rubber strips | `e7_rubber.py` |
| E8 | tears at a few steps per 60 Hz frame | `e8_interactive.py run` |

`coupled_xpbd.py`, `e3_implicit.py` and `e3_remedies.py` print the runs of a set with `jobs <set>`; `e3_fem.py jobs` prints its runs and
`e3_scalar_dyn.py jobs` those without a stored file. Each line is run with `one`. `e3_ablation.py`, `e3_scalar.py` and `e7_rubber.py`
have only `one`, `e3_rows.py` has `pool`. The stored runs took more than 900 CPU hours in all, the finest finite element runs up to 13
hours each.

The stored results are part of the repository. Some commands skip runs whose file exists, others compute them again and overwrite
the file; `e8_interactive.py` and `e7_rubber.py snap` stop, and the E1 jobs of `coupled_xpbd.py` add lines to the stored tables. To
repeat a run, delete its file first; `git checkout -- results` brings the stored files back.

Options set through the environment:

| Variable | Effect |
|---|---|
| `E3_MESH`, `E4_MESH`, `E5_MESH` = `lattice` | regular grids at 0°, 30° and 60° instead of irregular meshes; `E3_LAT_OFFSETS=1,2,3` also shifts them |
| `E3_SEEDS=3,4,...`, `E4_SEEDS=all`, `E5_SEEDS=all` | more irregular meshes |
| `E3_G=<G>` | fracture energy (N/mm) in `e3_pureshear.py`, `e3_tracking.py` and `e3_pathband.py` |
| `E3_ONSET`, `E4_ONSET` = `e2` | onset values of `results/e2_calibration.json`; without it E3 to E6 use those in `sim/damage.py` (fit with 85 mm free length instead of 68 mm) |
| `E3_HOLD`, `E4_HOLD`, `E5_HOLD` = `0` | move the clamps although a load step has not converged (E5 also with larger load steps near the largest force); output in `no_hold/` |
| `QS_STRICT=1` | stricter convergence of a load step; output in `strict/` subfolders |
| `ABL_GPU=1` | `e3_ablation.py` and `e7_rubber.py` on the GPU |
| `E3_PROCS=<n>`, also with `E1X`, `E3X`, `E4`, `E4T`, `E5`, `E5X` | number of worker processes |

The mesh and seed variables act only in `e3_pureshear.py`, `e4_deflection.py` and `e5_adaptive.py`. The tracking
scripts, `e3_pathband.py` and `e4_pathband.py` always hold the clamps.

## Results

The main runs of E1 to E6 are directly in `results/`, those of the other scripts in the folder of the same name. The rest:

| Folder in `results/` | Runs |
|---|---|
| `e1x/`, `wave_sources/`, `rivlin_thomas/`, `coupled/` | `e1_extra.py`, `e1_wave_sources.py`, `e3_rivlin_thomas.py`, `coupled_xpbd.py` |
| `e2_bc_check/` | `e2_calibration.py full_bc` |
| `e3_mesh_rotation/`, `e4_mesh_rotation/`, `e5_mesh_rotation/` | regular grids |
| `e3_extra_seeds/`, `e3x_extra/`, `e3_fem/extra/`, `e3_onset_fm/sizes8/`, `e3x_iters/` | more meshes and sizes; several XPBD sweeps per substep |
| `e3_onset_fm/`, `e4_onset_check/` | onset values of the fit to the Middle specimens (G = 18.3175 N/mm, in `g5/` and `e4_onset_check/` 5 N/mm) |
| `e3_onset_bottom/` | onset values of the fit to the Bottom specimens, G = 9.1786 N/mm |
| `cap_study/`, `no_hold/`, `e3_robust_checks/` | convergence of the quasi-static load steps, repeated runs |
| `e3_implicit/matched/`, `e3_onset_fm/implicit/matched/` | backward Euler at the substep of XPBD |
| `e3_implicit/refine3/` | backward Euler (one run trapezoidal), steps whose Newton solve fails halved up to three times |
| `e3_eta_map_pz/` | `e3_eta_map.py pz` |
| `pathband/`, `pathband_v2/` | `*_pathband.py`, stresses averaged over three element sizes and over a fixed radius |
| `e8_interactive/v1/` | one damage update per step and a Newton tolerance of 1e-5, instead of up to 30 updates and 1e-7 |
| subfolders `rerun/`, `repeat/`, `recheck/`, `platform/`, `x86_64/` | runs repeated as a check, some on another type of processor |
| subfolders `screen/`, `screening/`, `explore/` | trial runs on a few meshes |
| subfolders `local/` | runs of the same set made on another machine |

Some sets were started from Python. The XPBD and explicit finite element runs in `e3_onset_fm/` (with `E3_ONSET=e2`) and
`e3_onset_bottom/` call `run()` of `e3_xpbd.py` and `e3_fem.py` with the G of the table, `T_load=0.02 * 0.5 / 0.35` and `lam_end=1.5`
(`g5/`: the defaults); for `e3_onset_bottom/`, `E0` and `C0` of `e3_pureshear.py` are set to the fit `goh_Bottom`, FM, of
`results/e2_calibration.json`. `pathband_v2/` calls `run()` with `radius` in mm. The key `runner`, where a file has it,
holds the arguments of its run; the kinds `e3r` and `e4r` are `e3_tracking.py` and `e4_tracking.py` with `ring=True`.

Running cracks react to rounding, so single runs can differ between machines; compare means over the meshes.

## Data

`data/annaidh2012_table3.csv`: group means and standard deviations from A. Ní Annaidh et al., "Characterization of the anisotropic
mechanical properties of excised human skin," *J. Mech. Behav. Biomed. Mater.* 5(1), 139–148, 2012. The rubber strips in
`e7_rubber.py` are those of R. S. Rivlin and A. G. Thomas, *J. Polym. Sci.* 10, 291–318, 1953.

## License

MIT
