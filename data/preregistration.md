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
(none)
