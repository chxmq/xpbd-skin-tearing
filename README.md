# Fiber-resolved crack-band damage for position-based skin tearing

Simulation of skin tearing with damage that follows the collagen fibers. Skin is modeled as a thin anisotropic
membrane (Gasser–Ogden–Holzapfel, two fiber families, human back-skin parameters of Ní Annaidh et al. 2012).
Each fiber family softens from its own damage onset, and the softening is regularized with the crack band model:
its length scales with the element width, so that a crack one element wide dissipates the prescribed fracture
energy at any element size. The same discrete model runs in a quasi-static Newton solver, in extended
position-based dynamics (XPBD) and in explicit and implicit dynamic finite element solvers. Rivara bisection refines
elements before damage starts, down to the size bound of the crack band, and optional crack tracking restricts damage
to one crack path grown through the mesh. A separate path-band model grows that path on an energy criterion with a
direction-dependent toughness and separates only the elements on it. A conventional isotropic crack band (one scalar
damage variable on a neo-Hookean membrane) runs in the same quasi-static test as a reference.

## Layout

| Path | Contents |
|---|---|
| `sim/` | Model and solvers: `material.py` (GOH membrane), `mesh.py` (specimens on jittered meshes or rotated right-triangle lattices), `damage.py` and `damage_nb.py` (crack-band fiber damage, NumPy and Numba), `qs.py` (quasi-static Newton), `xpbd.py` (XPBD energy constraints), `fem_explicit.py` (explicit dynamic finite elements: central differences, lumped masses, element-bound stable time step), `fem_implicit.py` (implicit dynamic finite elements: backward Euler and the trapezoidal rule as incremental potentials, solved by Newton), `damage_scalar.py` (isotropic scalar crack band, the conventional reference model), `crack_tracking.py` (optional crack tracking, attached as `Damage.tracker`), `path_band.py` (path-band fracture: a tracked crack that grows when its energy release rate reaches a direction-dependent toughness, with the fracture energy set by the path length in each element), `rivara.py` (longest-edge bisection), `tensile.py` (tensile-test driver) |
| `experiments/` | One driver per experiment (E1–E5) and per follow-up study, analysis scripts, figures, demo video |
| `tests/` | Gradient checks, closed-form uniaxial response, Rivara conformity, NumPy/Numba agreement, lattice meshes, explicit FEM (tangent, forces, energy conservation, stable step), crack tracking (path geometry, default off), implicit FEM (discrete equations, energy and momentum, agreement with the explicit solver, analytic Hessian), Rivlin–Thomas check (closed form, window split), path band (J integral, toughness and direction rule, separation on the path, chunked XPBD steps), E3 run options (lattice offsets, onset switch and its output folders, traced runs, E4 tracking fracture energy, drivers that refuse the switch), scalar crack band (material point, three-row bar), XPBD sweeps per substep and Newton step halving (both off by default) |
| `data/` | Summary statistics of Ní Annaidh et al. (2012), Table 3; the E2 test protocol and the log of later pre-specified studies |
| `results/` | Run outputs (JSON, CSV) and summaries, one folder per follow-up study; `results/no_hold/` holds the convergence comparison |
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
| | Further cases: pure shear, equibiaxial stretch, unloading, notched strip, fixed damage, wave speed | `python experiments/e1_extra.py run`, then `report` |
| | Sources of the wave-speed error, one factor at a time | `python experiments/e1_wave_sources.py run`, then `report` |
| E2 | Calibration on 0° and 90°, held-out 45° prediction | `python experiments/e2_calibration.py elastic calibrate full report` |
| | Sensitivity analyses listed in the protocol | `python experiments/e2_sensitivity.py` |
| | Identifiability of the two onset parameters | `python experiments/e2_identifiability.py` |
| | Onset location (exploratory, not in the protocol) | `python experiments/e2_onset_location.py` |
| E3 | Pure-shear tear, quasi-static | `python experiments/e3_pureshear.py run` |
| | Fracture-energy sweep | `E3_G=<G> python experiments/e3_pureshear.py run cb 0.4` |
| | Pure-shear tear on rotated lattices | `E3_MESH=lattice python experiments/e3_pureshear.py run` |
| | The same on lattices shifted against the notch tip | `E3_MESH=lattice E3_LAT_OFFSETS=1,2,3 python experiments/e3_pureshear.py run cb` |
| | Further jittered meshes per size | `E3_SEEDS=3,4,5,6,7,8,9 python experiments/e3_pureshear.py run cb` |
| | Onset parameters of the corrected E2 fit | `E3_ONSET=e2 E3_G=<G> python experiments/e3_pureshear.py run cb`, also with `E3_MESH=lattice` |
| | Energy balance of the tear | `python experiments/e3_mechanism.py` |
| | Results against η = h_e / h_crit, with process-zone reruns | `python experiments/e3_eta_map.py pz`, then `python experiments/e3_eta_map.py` |
| | Pure-shear tear, XPBD | `python experiments/e3_xpbd.py run` |
| | The same with n constraint sweeps per substep | `python experiments/e3_xpbd.py iters <n> <h> <seed>` |
| | Pure-shear tear, explicit dynamic FEM | `python experiments/e3_fem.py verify`; `python experiments/e3_fem.py jobs` and `jobs 0.4`, each line with `one`, then `report` |
| | Pure-shear tear and E1 interactive pull, implicit dynamic FEM | `python experiments/e3_implicit.py verify wave`; `python experiments/e3_implicit.py jobs <block>` for `verify_be`, `verify_trap`, `e1i`, `sweep` and `size_be_5000`, each line with `one`, then `report` |
| | Implicit FEM at the XPBD substep, and with Newton step halving | job lines `tear be cb <h> <seed> dt<4e-7 h> 1e-07 matched` and `tear ... <sub> 3`, `e1i be <ang> <N> 3`, each with `one` |
| | Conventional scalar crack band as control, and the fiber model with budget erosion | `python experiments/e3_scalar.py one scalar <h> <seed> [<rot> [<k>]]` and `one cbr1 ...`, then `report` |
| | Rivlin–Thomas energy release rate of the stored tear runs | `python experiments/e3_rivlin_thomas.py report <run globs> --out <path>`; `elastic` and `qs` (see below) |
| | Crack-band remedies in XPBD (budget erosion, bounded damage rate; off by default) | `python experiments/e3_remedies.py jobs full`, each line with `one`, then `report full` |
| | Coupled per-element XPBD solve against the scalar solver, E1 and E3x (`coupled=True`; off by default) | `python experiments/coupled_xpbd.py jobs full`, each line with `one`, then `report full` |
| | Pure-shear tear with crack tracking | `python experiments/e3_tracking.py run --ring` and `run --lattice --ring`, then `report --ring` |
| | Pure-shear tear with the path-band model | `python experiments/e3_pathband.py run --ratio <r>` and `run --lattice --ratio <r>` |
| | The same in XPBD | `python experiments/e3x_pathband.py run 0.6 0.4 0.2` |
| E4 | Crack deflection against the Langer angle | `E4_SEEDS=all python experiments/e4_deflection.py run` |
| | The same cases on rotated lattices | `E4_MESH=lattice python experiments/e4_deflection.py run` |
| | Crack deflection with crack tracking | `python experiments/e4_tracking.py run full --ring`, then `report --ring` |
| | Crack deflection with the path-band model | `python experiments/e4_pathband.py run phi0 phi30 phi45 phi60 phi90 --ratio <r>`, `run iso` and `run iso45 --ratio <r>`, then `report` |
| E5 | Refinement ahead of damage, quasi-static | `E5_SEEDS=all python experiments/e5_adaptive.py run` |
| | Uniform and adaptive runs on rotated lattices | `E5_MESH=lattice python experiments/e5_adaptive.py run` |
| | Refinement in XPBD | `python experiments/e5_xpbd.py run` |

The quasi-static drivers hold the clamps while the staggered damage loop has not converged. With `E3_HOLD=0`,
`E4_HOLD=0` or `E5_HOLD=0` they advance the clamps regardless and write to `results/no_hold/`, the comparison that
shows the held runs are converged. `report` instead of `run` prints each experiment's summary. The full set takes
several hours on a laptop; the finest explicit FEM and crack-tracking runs take hours each.

Lattice meshes: `E3_MESH=lattice`, `E4_MESH=lattice` and `E5_MESH=lattice` replace the jittered meshes by uniform
right-triangle grids of spacing h rotated by 0°, 30° and 60° about the notch (`sim.mesh.lattice_points`), one mesh
per rotation, and write to `results/e3_mesh_rotation/`, `results/e4_mesh_rotation/` and `results/e5_mesh_rotation/`.
E3 runs the crack band (`cb`) and erosion at onset (`naive`) at h = 0.6, 0.4 and 0.2 mm; E5 the uniform 0.4 mm and the
adaptive r_ref = 0.9 runs. E3 and E5 are mirror-symmetric about the crack line, so the 60° grid is the mirror image of
the 30° one and there are two independent orientations.

Explicit FEM (`sim/fem_explicit.py`, driver `e3_fem.py`): central differences with the XPBD lumped masses, the same
energy and damage update, damage frozen within a time step and updated after it, and no damping. The fracture runs use
a time step of 0.1 times the element-bound critical step (`SF_RUN`); `jobs 0.4` lists the same runs at 0.4, which
`one` writes to `results/e3_fem/sf0.4/`. `screen h sf` writes the time-step screening to `results/e3_fem/screen/`
(`x86_64/` holds screening runs on an x86_64 Linux machine, the platform comparison; `v1_damage_in_closing_kick/` holds
runs of an earlier step ordering, kept for reference), and `results/e3_fem/repeat/` holds repeated runs at
h = 0.14–0.28 mm used to estimate round-off. Once a crack runs, single runs are sensitive to round-off: 12 of the 14
repeats are bit-identical, the two that ran on another CPU type moved G_c/G by 5.5% and 11.7%, and a screening run
repeated on another platform moved by 3%, so compare means over the three meshes per size. Runs made on the x86_64
machine carry a `host` entry; the `report` table shows `local` for the others.

Crack tracking (`sim/crack_tracking.py`): a `CrackTracker` grows one crack path element by element from the notch,
normal to the largest principal stress averaged around the tip. Attached as `Damage.tracker` (NumPy `Damage` class,
`None` by default, which leaves every result unchanged), it lets only elements on the path start to damage and takes
their crack-band width along the path normal. In `e3_tracking.py` and `e4_tracking.py`, `--ring` grows the path when an
intact element near the tip reaches onset and is used for the stored full runs (`results/e3_tracking/ring/`,
`results/e4_tracking/ring/`). Without a flag the crossed element's own onset triggers growth
(`results/e4_tracking/`, written before the `trigger`, `ring` and `n_forced` fields were added); `--zone` and
`--disc` also let elements near the tip soften (exploratory runs in `zone/` and `zone_disc/`). `--lattice` runs the E3
tear on rotated lattices; the E4 job list always includes them (`_r<deg>` files).

Further E3 options, all off by default (meshes and runs unchanged without them): `E3_SEEDS=3,4,...` runs the jittered
meshes of those seeds and writes to `results/e3_extra_seeds/`. With `E3_MESH=lattice`, `E3_LAT_OFFSETS=1,2,3` shifts
each grid against the notch tip by `e3_pureshear.lattice_offset(k)` cell vectors (a third of a cell across the crack
line, in turn, and a seeded fraction along it; `offset` of `sim.mesh.lattice_points`, `lattice_offset` of `sent` and
`trouser`) and writes `_o<k>` files to `results/e3_mesh_rotation/offsets/`. `E3_ONSET=e2` takes E0 and c0 from the
selected fit of the corrected E2 calibration (`results/e2_calibration.json`) instead of `ONSET_E3_E6`, also in every
script that reads them from `e3_pureshear.py`, directly or through `e3_xpbd.setup` (such as `e3_xpbd.py`, `e3_fem.py`
and `e3_tracking.py`); they then write below `results/e3_onset_fm/` (`e3_pureshear.py` there, `e3_xpbd.py` to `xpbd/`,
`e3_fem.py` to `fem/`, `e3_tracking.py` to `e3_tracking/`, and `e4_tracking.py` with `E4_ONSET=e2` to `e4_tracking/`),
and `e3_implicit.py` runs its `tear` jobs with it (G' below, the loading of the stored corrected runs: pull to 1.5 over
0.02 × 0.5/0.35 s; results below `results/e3_onset_fm/implicit/`). `e3_mechanism.py`, `e3_eta_map.py`, `e3_remedies.py`,
`coupled_xpbd.py`, the other `e3_implicit.py` commands and `e3_rivlin_thomas.py qs` refuse it, as does `e3_scalar.py`. The runs in `results/e3_onset_fm/` use G = 18.3175 N/mm, which keeps h_crit = G /
(2 ψ_f(E0)) at its value in the other E3 runs (`g5/`: G = 5 N/mm). Options without a command-line form: `trace=True` in
`e3_xpbd.run` and `e3_fem.run` also stores the onset and d ≥ 0.5 fronts in every row and the onset data of the eroded
elements, without changing the run; `T_load` and `lam_end` of `e3_fem.run` set the loading time and final stretch; `G`
of `e4_tracking.run` overrides the fracture energy. The runs in `results/e3x_extra/`, `results/e3_fem/extra/`,
`results/e3_onset_fm/`, `results/e3_robust_checks/`, `results/e3_tracking/rerun/` and `results/e4_tracking/rerun/` were
made by calling the drivers' `run` one job at a time with the output folder set to those paths.
`results/e3_mesh_rotation/offsets/local/` and `results/e3_onset_fm/e3_mesh_rotation/local/` hold quasi-static runs
repeated locally from the same code, used where the cloud copy was lost or stopped.

Corrected and third onset parameters over eight sizes: `results/e3_onset_fm/sizes8/` holds dynamic E3 runs with the
corrected onset (as `results/e3_onset_fm/`) at h = 0.10, 0.12, 0.14, 0.17, 0.2, 0.28, 0.4 and 0.6 mm (`fem/`, `xpbd/`;
`recheck/` repeats four runs of `results/e3_onset_fm/` at h = 0.4 and 0.6 mm). `results/e3_onset_bottom/` holds the same
runs with the selected fit of the Bottom specimen series in `results/e2_calibration.json` (E0 = 0.4777, c0 = 0.5619) and
G = 9.1786 N/mm, which again keeps h_crit; these parameters are set on the `e3_pureshear` module by the caller, not by
`E3_ONSET`, and every result file records them. Its three XPBD runs at h = 0.10 mm have no explicit FEM counterpart
(those runs were not made), so the comparison of the two solvers for that set covers h = 0.12 to 0.6 mm. All were made
with the output folder set, as above.

Implicit FEM (`sim/fem_implicit.py`, driver `e3_implicit.py`): backward Euler (`be`) and the trapezoidal rule (`trap`)
with the XPBD lumped masses and the same energy and damage update, damage frozen within a step; the time step is N steps
per 60 Hz frame, or `dt<seconds>`. `jobs <block>` prints the lines of a block for `one`: `verify_be` and `verify_trap`
(E3x specimen without damage, `results/e3_implicit/verify/`), `e1i` (the E1 pull at 10 to 5000 steps per frame, `e1i/`),
`sweep` (the E3x tear at h = 0.4 mm over the time step, `sweep/`) and `size_<scheme>_<N>` (every E3x size and seed at
one step, `size_be_5000/`). `screen/` holds screening runs made with an earlier summation order of the element matrices.
`report` writes `summary.md` and `summary.json`, and shows runs that created energy as diverged. Option `refine` (last
field of a `tear` or `e1i` job line, 0 by default): a step whose Newton solve fails is solved again from its start as
two half steps, each failing half again, down to that depth; damage is still updated once per step. `refine3/` and
`e1i_ref3/` hold reruns with refine = 3 (the 0° pull at 5000 steps per frame is missing), and `matched/` backward-Euler
tear runs at the XPBD substep 4e-7 s/mm × h for h = 0.6, 0.4 and 0.28 mm (the h = 0.4 mm, seed 0 run is
`sweep/…_N104167.json`).

XPBD sweeps: `n_iter` of `e3_xpbd.run` and `damage_nb.step_coupled` sets the Gauss–Seidel constraint sweeps per substep
(multipliers accumulated, direction alternating, as `xpbd.step`); 1, the verified scheme, is the default and is not
stored. `e3_xpbd.py iters n h seed` writes the crack-band tear with n sweeps to
`results/e3x_iters/e3x_cb_h<h>_s<seed>_G5_it<n>.json` (n = 1, 2, 4 at h = 0.6, 0.4 and 0.28 mm, seeds 0–2; the n = 1
runs repeat the stored `results/e3x_cb_*` runs).

Rivlin–Thomas check (`e3_rivlin_thomas.py`): G_RT = H W(λ), the energy the pure-shear strip releases per unit crack
growth at clamp stretch λ, which does not use the damage bookkeeping. `report` reads run files by glob and writes
per-run and group tables; `results/rivlin_thomas/e3_all.*` was written by `python experiments/e3_rivlin_thomas.py report
'results/e3_ps_*.json' 'results/e3_mesh_rotation/*.json' 'results/e3_tracking/ring/*.json'
'results/e3_tracking/zone/*.json' 'results/e3_tracking/zone_disc/*.json' 'results/e3x_*.json' 'results/e3_fem/*.json'
'results/e3_fem/sf0.4/*.json' 'results/e3_fem/repeat/*.json' --out results/rivlin_thomas/e3_all`. `elastic` cuts the
crack progressively along the eroded set of stored runs (or straight, one element row wide, with `--uniform`) in the
undamaged strip and finds the window in which the energy release rate is within 5% of H W (`elastic_*.json`); `qs`
reruns the quasi-static crack band with a finer stretch increment or a jump limit (`rt_qs_*.json`). With the corrected
onset, `results/e3_onset_fm/rivlin_thomas/report.*` was written by `report
'results/e3_onset_fm/e3_ps_cb_h0.[246]_s[012]_G18.3175.json' 'results/e3_onset_fm/xpbd/e3x_cb_h*_s[012]_G18.3175.json'
'results/e3_onset_fm/fem/e3f_cb_h*_s[012]_G18.3175.json' --window 11.5 33` (`report_w11.*`: the same with the default
window), after `elastic --uniform --lam 1.3 1.4 1.5` on the corrected 0° lattice run at h = 0.4 mm
(`elastic_uniform_h0.4_r0.json`; `elastic_h0.4_s0.json`: cut along two eroded sets). `results/e3_onset_fm/implicit/matched/`
holds backward Euler at the XPBD substep with the corrected onset (`E3_ONSET=e2 python experiments/e3_implicit.py one tear
be cb <h> <seed> dt<4e-7 h> 1e-07 matched`, h = 0.6, 0.4 and 0.28 mm, seeds 0–2).

Path-band model (`sim/path_band.py`, drivers `e3_pathband.py`, `e4_pathband.py`, `e3x_pathband.py`): `PathTracker`
grows the tracked crack by one element when J_t f(t*) ≥ G_c(t*), with J_t from a domain integral (radii `R_IN` = 1.0
and `R_OUT` = 2.2 mm) and t* = argmax (J_t f(t) − G_c(t)) from the stress averaged within `radius` of the tip;
`PathBandDamage` removes each entered path element and books G_c(t_e) L_e (`separation="energy"`, the default;
`"budget"` softens the element over that budget instead). Elements off the path stay elastic. `--ratio` sets
G_perp / G_par of G_c = G_par cos²θ + G_perp sin²θ about the Langer line, scaled so that the straight path keeps
G_c = G. Results: `results/pathband/e3/` and `results/pathband/e4/` (jittered seeds 0–2 and lattices at 0°, 30° and
60°; E4 at h = 0.45 mm). `e3x_pathband.py` steps XPBD in chunks of 10 substeps and updates the path after each chunk.
`run` of `e3_pathband.py` and `e4_pathband.py` takes `radius` in mm (None, the default, is 3h); `results/pathband_v2/`
holds runs with a fixed radius (`e3/rad<R>/`, `e4/h<h>/rad<R>/`, and the XPBD runs in `e3x/`), and
`results/pathband/explore/radius1.8/` one E3 run with `radius=1.8`, each made with the output folder set to that path.

Scalar control (`sim/damage_scalar.py`, driver `e3_scalar.py`): `ScalarDamage` puts one damage variable on the total
energy, driven by the energy norm, with onset at ψ0 ≥ ψ_on, linear softening sized by the crack band (g h = G, h the
element width projected on the crack normal at onset) and removal at d = 1, so nothing is booked as eroded.
`e3_scalar.py` runs it through `e3_pureshear.run` on a neo-Hookean membrane (GOH with the fibers off) whose μ gives the
fiber model's critical stretch, with ψ_on = 2 ψ_f(E0), which gives its h_crit; meshes, loading and loop are those of E3.
Variant `cbr1` is the fiber model with per-family budget erosion, unchanged. Results: `results/e3_scalar/scalar/` and
`cbr1/` (`lattice/` for lattices; the `cbr1` lattices cover h = 0.6 and 0.4 mm only), and `summary.json` from `report`.

`python experiments/demo.py` pulls three notched sheets to failure (fibers along the pull, across it, and an
isotropic control) and writes a video to `results/demo/`.

## Data

`data/annaidh2012_table3.csv` holds the group means and standard deviations of Ní Annaidh et al., "Characterization of
the anisotropic mechanical properties of excised human skin," *J. Mech. Behav. Biomed. Mater.*, vol. 5, no. 1, pp.
139–148, 2012. `data/preregistration.md` fixes the E2 calibration and the held-out 45° test; it was committed before any
damage simulation, and later changes are logged at its end, together with the criteria of the later studies (explicit
FEM control, crack tracking, Rivlin–Thomas check, E3 robustness runs, path-band model, implicit FEM, eight sizes with
the corrected onset, scalar control, implicit FEM at the XPBD substep), each fixed before its runs.