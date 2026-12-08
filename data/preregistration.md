# Pre-registration: E2 calibration and held-out 45° prediction

Committed before any damage simulation or 45° prediction is run. Changes after this commit are listed at the end with a reason.

## Already inspected (disclosed)
- Table 3 of Ní Annaidh et al. 2012a (all groups, including 45°).
- Elastic-only (no damage) dog-bone responses with the published GOH parameters at 0/45/90°:
  - 0° and 90° gauge stress matches the closed-form solution;
  - at 45° the gauge stress is 55.8 MPa at gauge stretch 1.40, about twice the stiffness of the 0° case;
  - with fully clamped grips, peak strains sit at the grip corners.
- No failure parameter has been fitted, and no 45° failure quantity has been computed.

## Fixed modelling choices
- **Elastic model:** `sim/material.GOH_SKIN` (μ = 0.2014 MPa, k1 = 243.6, k2 = 0.1327, κ = 0.1404 population mean, γ = 41° half-angle about the Langer line). Not refitted. Fibres sit at Langer ± 41°.
- **Specimen:** digitised dog-bone (`sim/mesh.dogbone`), with fully clamped grips over 15 mm at each end.
  - Damage is disabled where element centroids lie in the straight grip ends (x < 18 or x > 97 mm), matching the usual exclusion of grip failures.
  - Sensitivity runs: sliding grips.
- **Stretch:** gauge-section stretch (markers at the 33 mm gauge ends). Secondary: clamp-to-clamp stretch.
- **Nominal stress:** reaction / 6 mm (per unit thickness).
- **Damage model:** `sim/damage.py`, two modes.
  - Fibre rupture: onset E_i ≥ E0.
  - Matrix / inter-fibre: onset I1 − 3 ≥ c0.
  - Crack-band exponential softening with G_f = G_m = 2 N/mm (2 kJ/m²); sensitivity at 1 and 4 N/mm.
  - Erosion threshold ε_er = 0.05.
- **Metrics (as in Fig. 3 of 2012a):**
  - UTS = maximum nominal stress.
  - Failure stretch = gauge stretch where stress first falls below 50% of UTS after the peak (sensitivity: stretch at UTS).
  - Elastic modulus = least-squares slope of P vs stretch on the pre-peak branch where 0.5 UTS ≤ P ≤ 0.9 UTS.
  - Strain energy = ∫P dλ up to the failure stretch (secondary).

## Calibration
- **Data:** Middle-back 0° and 90° groups (N = 9 each): UTS and failure stretch, 4 targets in total.
- **Objective:** sum of ((pred − mean)/SE)², with SE = SD/√N.
- **Candidate failure models:**
  - F: fibre mode only (E0);
  - M: matrix mode only (c0);
  - FM: both modes (E0, c0).
- **Fit method:** each candidate is fitted with an onset surrogate (the elastic run plus the first damage-onset step in the damage zone), then confirmed by full damage simulations at the fitted values. The official numbers are the full-simulation numbers.
- **Selection rule:** choose the candidate with the fewest parameters whose four calibrated predictions all lie inside the 95% CI of the group mean (mean ± t₀.₉₇₅,N−1·SE). If none qualifies, choose the lowest objective.

## Held-out prediction and pass criterion
- **Targets:** Middle 45° (N = 9).
  - Primary: UTS, failure stretch and elastic modulus.
  - Secondary: strain energy.
  - The 0° and 90° moduli are also reported as elastic predictions; they are not fitted.
- **Pass:** a prediction passes if it lies inside the 95% CI of the group mean, e.g. UTS in [22.80, 34.90] MPa. Standardised error (pred − mean)/SD is reported for every quantity.
- **Power check:** the same protocol is applied to two baselines, (i) γ = 0 (both families on the Langer line) and (ii) κ = 1/3 (isotropic fibre term). If a baseline also passes, we state that the test cannot tell the models apart.

## Secondary (labelled exploratory)
- Bottom-back set: refit on Bottom 0°/90° (N = 7 and 5), predict Bottom 45° (N = 5).
- Sensitivity of the 45° prediction to κ across the measured range (0.1009–0.1675, Table 1 of 2012b) and to the misalignment between fibre bisector and Langer line (SD of the measured deviations in Table 1 of 2012b ≈ 14°).
- G sensitivity (1, 2, 4 N/mm); grip condition (clamped vs sliding).

## Outcome handling
If the primary 45° prediction fails, the result is reported as a failure and C3 is narrowed to "calibrated on 0°/90°, with a documented off-axis limitation". Neither the model nor the parameters are changed in order to pass.

## Changes after commit
- 2026-12-02, before any damage simulation of the 45° specimen and before any full E2 run:
  1. **Softening law.** The energy-driven exponential softening was replaced by strain-driven exponential softening of the effective fibre stress, with the closed form g = ψ_f(E_on) + s0(E_on)·E_s.
     - Reason: a uniaxial-bar check showed that the energy-driven law hardens after onset on fine meshes, because the GOH fibre stiffens. Damage then spread instead of localising, and the peak stress depended on mesh size.
     - Effect: onset criteria and calibration targets are unchanged.
  2. **Inter-fibre mode.** This mode now starts softening of every taut fibre family from its current strain, instead of applying a separate whole-element damage variable. The matrix term is removed by erosion only.
     - Reason: this keeps an exact dissipation formula.
  3. **Extra G sensitivity value.** G = 20 N/mm is added as a sensitivity value, because the literature review finished after this protocol was committed (related_work/gf_values.md: pig-skin tearing energies 17–30 kJ/m²).
     - The primary E2 value stays at the pre-registered 2 N/mm.
- 2026-12-02, after the first three full runs (0° only) and before any 45° full run. **Clarified the failure-stretch definition.**
  - New definition: failure stretch = the maximum gauge stretch reached before the stress first falls below 50% of UTS.
  - Reason: the gauge markers relax after an abrupt rupture, so the stretch *at* the 50% crossing interpolated back towards 1.0.
  - This matches the paper's own definition ("the maximum stretch obtained before failure", Fig. 3 of 2012a).
  - Strain energy is integrated up to the same point.
- 2026-12-02, **after** the 45° result was known. **Damage-law correction.**
  - Change: the rupture-route onset is now capped at E0 ("return to the onset surface").
  - Motivation: unrelated to E2. Crack-tip overshoot made elements oversized in the notched-sheet test (E5).
  - Rerun: E2 Middle 0/45/90° with the corrected law, for consistency.
  - The 45° outcome is unchanged and still fails: UTS 11.25 → 10.98 MPa (CI [22.80, 34.90]). 0°: 31.99 → 31.62 MPa; 90°: unchanged at 18.39 MPa.
  - The calibration (onset parameters) was not refitted.
- 2026-12-08, **after** all E2 results were known. **Specimen geometry correction (free length).**
  - Error: the 115 mm dog-bone was clamped over 15 mm at each end (see "Specimen" above), leaving 85 mm free. The source states: "The length of the unclamped specimen was 68 mm" (Ní Annaidh et al. 2012b, Sec. 2.5). The cross-head speed of 50 mm/min at the strain rate of 0.012 /s also gives about 69 mm.
  - Change: the clamps now cover 23.5 mm at each end, which leaves 68 mm free (`sim/tensile.py`, default `clamp_len`). Nothing else changed: the damage zone (disabled for x < 18 or x > 97 mm), mesh, candidates, objective, selection rule, G = 2 N/mm, metrics and secondary analyses are as above. Check: the current code with 15 mm clamps reproduces the stored 85 mm 45° full run exactly.
  - Rerun: the whole E2 pipeline. That is the elastic runs; the calibration of GOH Middle and Bottom and of the γ = 0 and κ = 1/3 baselines; the full runs and report; `e2_sensitivity.py`; and `e2_onset_location.py`. All full runs now include the onset cap of the previous entry (before, only the Middle GOH runs did).
  - Outcome, calibration: no candidate places all four Middle targets inside their intervals (objective F 32.13, M 20.49, FM 20.49).
    - FM is selected by the lowest-objective rule, but its objective equals M's to 1e-13: its fibre route does not govern at 0° or 90°. The protocol has no tie-break; with "fewest parameters" as one, M would be selected.
    - So E0 is not determined by the calibration data: any E0 ≥ 0.652 gives the same objective.
    - Fitted values: E0 = 0.670, c0 = 0.721.
    - Full runs: 0° UTS 38.06 MPa (outside [21.70, 35.58]); 0° failure stretch 1.465 (inside); 90° UTS 14.27 MPa (inside); 90° failure stretch 1.439 (outside [1.46, 1.58]).
  - Outcome, 45° (full run): the UTS is 29.62 MPa, inside [22.80, 34.90] (standardised error +0.10).
    - Failure stretch 1.272 (outside [1.40, 1.64]) and modulus 139.0 MPa (outside [71.82, 135.16]) fail. The strain energy, 3.34 MJ/m³, is just outside [3.39, 7.37].
    - This depends on the undetermined E0. For E0 from 0.652 upwards, the 45° surrogate UTS rises from 29.5 to 39.3 MPa and leaves the interval above E0 = 0.727. With M (E0 = ∞) it is 39.3 MPa.
  - Onset location (post hoc, elastic runs): the clamp edge (x = 23.5 mm) now lies inside the damage zone; on the full-run mesh at 90° the largest onset measure is there, and the 90° full run dissipates energy from 5.75 MPa (40% of its UTS). With onset kept in the gauge and E0, c0 refitted by the same routine, all four calibration targets are inside again (objective 6.14) and the 45° UTS is 11.6 to 20.5 MPa, outside.
  - Reported as: the 45° test is **inconclusive**. As first run (geometry error) the prediction failed; with the corrected geometry the calibration criterion is not met, E0 is not identified, and the 45° UTS lies inside or outside its interval depending on E0 and on the candidate (FM or M).
  - E3–E6 were not rerun. Their stored runs used the onset parameters of the first calibration (E0 = 0.354, c0 = 0.804), which are now fixed in `sim/damage.py` (`ONSET_E3_E6`) instead of being read from `results/e2_calibration.json`.
  - Original 85 mm numbers: FM was selected with all four targets inside (objective 6.13), E0 = 0.354, c0 = 0.804.
    - 45°: UTS 10.98 MPa (11.25 before the onset cap), outside; failure stretch 1.135; modulus 95.7 MPa; strain energy 0.65 MJ/m³.
    - 0°: 31.62 MPa and 1.427. 90°: 18.39 MPa and 1.480.
- 2026-12-09, **clarification of the 2026-12-08 entry** (reporting only; nothing was rerun or refitted).
  - That entry says the corrected 45° test is "reported as inconclusive". This conflicts with the protocol above: UTS, failure stretch and modulus are all primary, each passes only inside the 95% CI of the group mean, and "if the primary 45° prediction fails, the result is reported as a failure".
  - With the corrected geometry the 45° failure stretch (1.272, CI [1.40, 1.64]) and modulus (139.0 MPa, CI [71.82, 135.16]) are outside. The failure stretch is also outside with the first (85 mm) geometry, over the whole flat range of E0 (the onset stretch rises with E0 up to M's 1.326), at every κ, with sliding grips and in the gauge-only refits; among the misalignments it is inside only at −28° and −26°, where the UTS (37.6 and 36.7 MPa) is above its interval. No variant puts both the UTS and the failure stretch inside.
  - E2 is therefore reported as a **failure**. In addition, with the corrected geometry the calibration misses its own criterion and the 45° UTS depends on E0, which the calibration data do not determine. C3 is narrowed accordingly.
  - Power check, applied as written: the selected model and both baselines all miss the calibration criterion, and neither baseline passes at 45° (κ = 1/3: UTS 15.49 MPa; γ = 0: 0.33 MPa, onset surrogate). The check shows that the test can reject these two fibre structures; it cannot show that the selected model is better supported, because that model fails as well.
