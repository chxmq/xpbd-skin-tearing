# E2 secondary analyses: sensitivity of the held-out 45° prediction

Written by `experiments/e2_sensitivity.py`. These are the secondary analyses listed in `data/preregistration.md` (lines 17-18, 23, 49-52). They were pre-specified but had not been run. The calibrated values (model FM, E0 = 0.354, c0 = 0.804) are fixed; nothing is refitted.

**Where each number comes from**

- *Surrogate* (sections 1 to 3): the calibration surrogate of `e2_calibration.py`. It is an elastic dog-bone run (0.5 mm mesh) cut at the first load at which E_i ≥ E0 or I1 − 3 ≥ c0 anywhere in the damage zone. UTS is the load at that point, failure stretch the gauge stretch there.
- *Full* (section 4 and the check below): the stored full damage simulations `results/e2_full_goh_Middle_*.json` (0.4 mm mesh, G = 2 N/mm, clamped grips).
- No new full damage simulation was run (see "Not run").
- A value followed by \* lies outside the 95% CI of the measured group mean (Middle back, N = 9).

## Check: surrogate against the stored full runs

| angle | UTS, MPa: surrogate / full | failure stretch: surrogate / full | modulus, MPa: surrogate / full |
|---|---|---|---|
| 0° | 31.87 / 31.62 (+0.8%) | 1.429 / 1.427 (+0.1%) | 133.5 / 132.8 (+0.5%) |
| 45° | 11.52 / 10.98 (+4.9%) | 1.140 / 1.135 (+0.4%) | 97.8 / 95.7 (+2.2%) |
| 90° | 18.42 / 18.39 (+0.2%) | 1.481 / 1.480 (+0.0%) | 89.0 / 88.9 (+0.2%) |

The surrogate is high by 4.9% in UTS at worst (45°). Its mesh is coarser than that of the full runs, and its load step is six times the calibration step. With that step it reproduces the stored calibration values (`results/e2_calibration.json`) to 0.06% in UTS; the script asserts this.

## 1. Misalignment of the fibre bisector from the Langer line (surrogate)

The bisector is turned by an offset δ from the Langer line. In the 45° specimen it then lies at 45° + δ from the load, and the two families at 4° + δ and 86° + δ. Negative δ turns the bisector towards the load. The range is ±28°, two standard deviations (protocol: 14°; recomputed from Table 1 of the source: 13.8°). The 0° and 90° columns use the same offsets with E0 and c0 fixed.

| δ (°) | families to load (°) | 45°: UTS | 45°: stretch | 45°: modulus | 0°: UTS | 0°: stretch | 0°: modulus | 90°: UTS | 90°: stretch | 90°: modulus |
|---|---|---|---|---|---|---|---|---|---|---|
| -28 | -24, 58 | 14.64\* | 1.264\* | 94.1 | 8.46\* | 1.152\* | 82.7\* | 6.87\* | 1.221\* | 63.5 |
| -26 | -22, 60 | 12.14\* | 1.232\* | 89.6 | 8.69\* | 1.164\* | 78.7\* | 7.59\* | 1.245\* | 68.0 |
| -24 | -20, 62 | 10.82\* | 1.210\* | 85.3 | 9.51\* | 1.183\* | 80.3\* | 8.72\* | 1.273\* | 69.2 |
| -22 | -18, 64 | 9.99\* | 1.192\* | 83.7 | 10.28\* | 1.200\* | 84.5 | 10.79\* | 1.312\* | 76.1 |
| -20 | -16, 66 | 8.99\* | 1.172\* | 82.2 | 11.35\* | 1.220\* | 86.1 | 13.06 | 1.352\* | 78.8 |
| -18 | -14, 68 | 8.52\* | 1.158\* | 80.7 | 13.25\* | 1.247\* | 93.1 | 15.91 | 1.394\* | 85.9\* |
| -16 | -12, 70 | 8.50\* | 1.148\* | 81.9 | 16.10\* | 1.280\* | 97.8 | 17.62 | 1.423\* | 89.3\* |
| -14 | -10, 72 | 8.64\* | 1.139\* | 83.2 | 18.76\* | 1.310\* | 105.7 | 17.53 | 1.433\* | 89.0\* |
| -12 | -8, 74 | 8.92\* | 1.132\* | 87.4 | 20.87\* | 1.333\* | 108.3 | 17.49 | 1.443\* | 87.3\* |
| -10 | -6, 76 | 9.66\* | 1.130\* | 91.5 | 22.65 | 1.353\* | 114.1 | 17.50 | 1.452\* | 86.1\* |
| -8 | -4, 78 | 11.02\* | 1.135\* | 95.5 | 24.41 | 1.370\* | 117.6 | 17.57 | 1.460 | 87.6\* |
| -6 | -2, 80 | 13.06\* | 1.146\* | 104.2 | 26.19 | 1.387\* | 121.5 | 17.69 | 1.466 | 87.6\* |
| -4 | 0, 82 | 16.09\* | 1.168\* | 113.6 | 28.01 | 1.402\* | 125.9 | 17.88 | 1.472 | 88.2\* |
| -2 | 2, 84 | 13.90\* | 1.153\* | 106.8 | 29.89 | 1.416 | 130.8 | 18.13 | 1.477 | 87.3\* |
| +0 | 4, 86 | 11.52\* | 1.140\* | 97.8 | 31.87 | 1.429 | 133.5 | 18.42 | 1.481 | 89.0\* |
| +2 | 6, 88 | 9.19\* | 1.129\* | 89.4 | 29.89 | 1.416 | 130.8 | 18.13 | 1.477 | 87.3\* |
| +4 | 8, 90 | 7.67\* | 1.127\* | 76.5 | 28.01 | 1.402\* | 125.9 | 17.88 | 1.472 | 88.2\* |
| +6 | 10, 92 | 6.79\* | 1.133\* | 72.4 | 26.19 | 1.387\* | 121.5 | 17.69 | 1.466 | 87.6\* |
| +8 | 12, 94 | 6.37\* | 1.144\* | 68.3\* | 24.41 | 1.370\* | 117.6 | 17.57 | 1.460 | 87.6\* |
| +10 | 14, 96 | 6.32\* | 1.159\* | 64.7\* | 22.65 | 1.353\* | 114.1 | 17.50 | 1.452\* | 86.1\* |
| +12 | 16, 98 | 6.50\* | 1.178\* | 64.4\* | 20.87\* | 1.333\* | 108.3 | 17.49 | 1.443\* | 87.3\* |
| +14 | 18, 100 | 6.59\* | 1.194\* | 67.0\* | 18.76\* | 1.310\* | 105.7 | 17.53 | 1.433\* | 89.0\* |
| +16 | 20, 102 | 6.62\* | 1.210\* | 66.4\* | 16.10\* | 1.280\* | 97.8 | 17.62 | 1.423\* | 89.3\* |
| +18 | 22, 104 | 7.11\* | 1.232\* | 65.8\* | 13.25\* | 1.247\* | 93.1 | 15.91 | 1.394\* | 85.9\* |
| +20 | 24, 106 | 8.02\* | 1.258\* | 67.4\* | 11.35\* | 1.220\* | 86.1 | 13.06 | 1.352\* | 78.8 |
| +22 | 26, 108 | 9.17\* | 1.287\* | 70.6\* | 10.28\* | 1.200\* | 84.5 | 10.79\* | 1.312\* | 76.1 |
| +24 | 28, 110 | 11.38\* | 1.327\* | 75.4 | 9.51\* | 1.183\* | 80.3\* | 8.72\* | 1.273\* | 69.2 |
| +26 | 30, 112 | 13.92\* | 1.368\* | 82.2 | 8.69\* | 1.164\* | 78.7\* | 7.59\* | 1.245\* | 68.0 |
| +28 | 32, 114 | 16.40\* | 1.406 | 85.3 | 8.46\* | 1.152\* | 82.7\* | 6.87\* | 1.221\* | 63.5 |
| mean | δ ~ N(0, 14°) | 9.64\* | 1.166\* | 84.4 | 22.11 | 1.338\* | 112.1 | 16.59 | 1.432\* | 85.6\* |

- **45° UTS inside [22.80, 34.90] MPa: for no offset.** The largest value is 16.40 MPa at δ = +28°, 6.40 MPa below the lower bound. The smallest is 6.32 MPa at δ = +10°.
- With one family exactly on the load axis (δ = −4°) the UTS is 16.09 MPa. This is a local maximum, higher than the 11.52 MPa at zero offset.
- The same runs show what would be needed. The UTS exceeds 22.80 MPa only when the bisector is within 8° of the load (0° columns: 24.41 MPa at 8°, 22.65 MPa at 10°). For a 45° specimen that is an offset of −37° or beyond, 2.6 standard deviations. Towards 90° it never does (18.42 MPa at most).
- 45° failure stretch inside [1.405, 1.635]: only at δ = +28° (1.406), where the UTS is outside. 45° modulus outside [71.8, 135.2] MPa at δ = +8°, +10°, +12°, +14°, +16°, +18°, +20°, +22°.
- Mean over the offsets (normal, SD 14°, cut at ±28°): 45° UTS 9.64 MPa, lower than at zero offset; 0° UTS 22.11 MPa (interval [21.70, 35.58]); 90° UTS 16.59 MPa (interval [12.14, 20.92]).
- Calibration specimens: the 0° UTS falls from 31.87 to 22.65 MPa at ±10° and 8.46 MPa at ±28°. Each target stays inside its interval up to: 0° UTS ±10°, 0° failure stretch ±2°, 90° UTS ±20°, 90° failure stretch ±8°. All four hold only for |δ| ≤ 2°.
- Onset is by fibre rupture in every 45° and 0° case. At 90° it is inter-fibre for |δ| ≤ 16° and fibre rupture beyond.
- The 0° and 90° specimens are mirror-symmetric in δ, so they were run for δ ≥ 0 only. One run at δ = −28° (0° specimen) checks this on the unsymmetric mesh: UTS 8.86 against 8.46 MPa (+4.7%), failure stretch 1.157 against 1.152. Read off-axis UTS values as good to about 5%.
- The Newton solver missed its tolerance in 208 load steps over the 66 runs, all early in the loading. None is next to an onset, so no UTS or failure stretch depends on one (asserted). One such step lies in the range that sets a modulus (above half the UTS), in run 45_+0_0.1404_sliding (angle_offset_κ_grips); the stored curve is smooth through it.

## 2. κ at 45° (surrogate)

| κ | source | UTS | failure stretch | modulus | onset |
|---|---|---|---|---|---|
| 0.1009 | lowest in Table 1 | 10.65\* | 1.106\* | 115.6 | fibre |
| 0.1404 | used (mean of Table 1) | 11.52\* | 1.140\* | 97.8 | fibre |
| 0.1535 | fitted parallel specimen (Table 2) | 11.78\* | 1.154\* | 90.5 | fibre |
| 0.1675 | highest in Table 1 | 12.02\* | 1.171\* | 87.1 | fibre |

UTS moves from 10.65 to 12.02 MPa over the measured range of κ. None of the values is inside [22.80, 34.90] MPa.

## 3. G = 1 and 4 N/mm, and sliding grips

The protocol defines these as full dog-bone simulations (`full_extra` in `e2_calibration.py`). They were **not run**. The first 6 load steps of the 45° full configuration took 93 s on one core with the other jobs running (15 s per step, every Newton solve at its 40-iteration cap). The stored 45° run has 115 steps, which gives 20 to 30 minutes, at or above the 20-minute limit set for this task. The 0° and 90° runs have 348 and 403 steps. Surrogate-based estimates:

- **G.** G does not enter the surrogate, so its estimate is 11.52 MPa for any G (full run at G = 2: 10.98 MPa). In the stored full runs the dissipated energy at the peak step is 0 at all three angles, and the load one step later is below 4e-04 MPa. The peak precedes any softening. G = 1 N/mm follows the same path up to the first onset and softens faster, so the UTS is expected to be unchanged. G = 4 N/mm can raise the UTS only if the specimen carries more load after the first onset. That was not measured.
- **Sliding grips.** The surrogate was run with sliding grips (elastic run, same onset rule):

| angle | clamped: UTS | stretch | modulus | sliding: UTS | stretch | modulus | onset (sliding) |
|---|---|---|---|---|---|---|---|
| 0° | 31.87 | 1.429 | 133.5 | 31.74 | 1.428 | 131.9 | fibre |
| 45° | 11.52\* | 1.140\* | 97.8 | 11.94\* | 1.144\* | 97.5 | fibre |
| 90° | 18.42 | 1.481 | 89.0\* | 18.45 | 1.481 | 88.0\* | inter-fibre |

Sliding grips change the 45° UTS from 11.52 to 11.94 MPa. The grips act on the elastic field, which the surrogate resolves. What is missing is the softening after onset.

## 4. Clamp-to-clamp stretch (full, stored curves)

The same stored curves, with the stretch taken clamp to clamp (free length 85 mm) instead of over the 33 mm gauge. UTS does not depend on the stretch measure.

| angle | UTS | failure stretch: gauge | clamp | measured interval | modulus: gauge | clamp | measured interval | strain energy: gauge | clamp | measured interval |
|---|---|---|---|---|---|---|---|---|---|---|
| 0° | 31.62 | 1.427 | 1.336\* | [1.406, 1.514] | 132.8 | 162.9\* | [84.4, 140.5] | 4.07 | 3.32 | [3.13, 5.43] |
| 45° | 10.98\* | 1.135\* | 1.110\* | [1.405, 1.635] | 95.7 | 116.9 | [71.8, 135.2] | 0.65\* | 0.54\* | [3.39, 7.37] |
| 90° | 18.39 | 1.480 | 1.389\* | [1.459, 1.581] | 88.9\* | 108.1\* | [44.8, 82.7] | 2.06\* | 1.72\* | [2.30, 3.66] |

Clamp to clamp, the 45° failure stretch is 1.110 (gauge: 1.135), further below [1.405, 1.635]. The calibrated 0° and 90° failure stretches (1.336 and 1.389) also leave their intervals, because the calibration was done on gauge stretch. The source took stretch from the cross-head displacement divided by "the initial length" of the specimen (`arXiv:1302.3022 (pdftotext -layout text)`, lines 206-207 and 256-257). It does not say whether that is the gauge or the clamp-to-clamp length. The protocol's alternative definition, stretch at UTS, gives the same values as the failure stretch in the stored runs (largest difference 0.0000).

## 5. Conclusion

1. **No pre-specified variation brings the 45° prediction inside its interval.** UTS must reach 22.80 MPa. Bisector offsets within ±28° give 6.32 to 16.40 MPa. κ over its measured range gives 10.65 to 12.02 MPa. Sliding grips give 11.94 MPa. G does not enter the surrogate, and no full run at G = 1 or 4 N/mm was made. The best case is 16.40 MPa (δ = +28°), 6.40 MPa short. The surrogate error (5%) and the mesh effect (5%) are small against this gap. Clamp-to-clamp stretch does not change the UTS and moves the failure stretch further from its interval.
2. **The result weakens the statement that the failure is caused by the published fibre structure.** The argument for it is that the fixed half-angle about the Langer line puts one family 4° from the load. Turning the structure anywhere within two standard deviations of the measured misalignment keeps the UTS at or below 16.40 MPa, and averaging over the misalignment lowers the prediction (9.64 against 11.52 MPa). The interval is reached only with the bisector within 8° of the load, an offset of 2.6 standard deviations. The configuration named in that argument is not the weak one either: with a family exactly on the load axis the UTS is 16.09 MPa, and the minimum of 6.32 MPa is at δ = +10°, with the families at 14° and 96°.
3. **The same misalignment undoes the calibration.** With E0 and c0 fixed, the four calibration targets stay inside their intervals only for |δ| ≤ 2°, and the 0° UTS drops to 8.46 MPa at ±28°. The model gives 6.32 to 16.40 MPa whenever the bisector is 17° to 73° from the load, against 31.87 MPa at 0°. The measurements show no such drop: the 45° mean is 28.85 MPa and the 0° mean 28.64 MPa.

Still untested: a half-angle other than 41° or two unequal families (not in the protocol), offset and κ varied together, and full damage simulations of any case in sections 1 to 3. A post hoc follow-up on where the first onset occurs is at the end of this file, under "Exploratory (post hoc)".

## Not run

- Full damage simulations at G = 1 and 4 N/mm and with sliding grips (section 3 gives the reason and the surrogate-based estimates).
- G = 20 N/mm, added to the protocol as a sensitivity value on 2 December 2026, for the same reason.
- The Bottom-back refit (protocol line 50) was already run and is in `results/e2_report.json`; it is not repeated here.

## Exploratory (post hoc)

**Not pre-specified.** Written by `experiments/e2_onset_location.py` after the results above were known, to follow up one observation made while running them. Read it as a lead to be tested, not as a confirmed result. It changes no result above this heading. All numbers are from elastic runs (the surrogate, or the elastic state on the mesh of the full runs). No damage simulation was run.

### E1. Where the first onset occurs

The stored full runs keep no element data. They are elastic up to their peak row (dissipated energy zero), so the elastic state at the next load step, where the run first detected onset, was recomputed on the same 0.4 mm mesh. The surrogate rows are the state at its interpolated onset (0.5 mm mesh). The gauge runs from x = 41 to 74 mm, where it joins the tapers; its centre is at 57.5 mm and its edges at y = ±3 mm. "Mid-line" is the median over the elements within 0.5 mm of the centre line and 12 mm of the gauge centre. E is the larger fibre strain of the two families.

| run | angle | onset by | element x, y (mm) | beyond the junction (mm) | from the edge (mm) | E there | I1 − 3 there | mid-line E | mid-line I1 − 3 | element / mid-line |
|---|---|---|---|---|---|---|---|---|---|---|
| full-run mesh | 0° | fibre | 77.0, +3.33 | 3.0, in the taper | 0.06 | 0.354 | 0.582 | 0.286 | 0.621 | 1.24 |
| full-run mesh | 45° | fibre | 40.2, -2.96 | 0.8, in the taper | 0.07 | 0.355 | 0.167 | 0.158 | 0.073 | 2.24 |
| full-run mesh | 90° | inter-fibre | 40.2, +2.98 | 0.8, in the taper | 0.05 | 0.223 | 0.808 | 0.202 | 0.788 | 1.03 |
| surrogate | 0° | fibre | 76.9, -3.29 | 2.9, in the taper | 0.08 | 0.354 | 0.587 | 0.287 | 0.621 | 1.23 |
| surrogate | 45° | fibre | 74.9, +2.96 | 0.9, in the taper | 0.08 | 0.354 | 0.175 | 0.163 | 0.077 | 2.17 |
| surrogate | 90° | inter-fibre | 40.3, -2.95 | 0.7, in the taper | 0.08 | 0.224 | 0.804 | 0.201 | 0.787 | 1.02 |

- In all six cases the first onset is in an element on the specimen edge, in the taper, 0.7 to 3.0 mm beyond the gauge-taper junction. The junction at the other end reaches at least 99.6% of the same value.
- The strain that governs onset is 1.24 times its mid-line value at 0°, 2.24 times at 45° and 1.03 times at 90° (full-run mesh; the surrogate gives 1.23, 2.17 and 1.02).
- At the predicted 45° failure the mid-line fibre strain is 0.158, against E0 = 0.354.

Largest onset ratio over the width (the larger of E/E0 and (I1 − 3)/c0) at the first-onset load, by distance from the gauge centre (surrogate mesh):

| angle | mid-line | within ±4 mm | within ±8 mm | within ±12 mm | whole gauge | taper, first 3 mm |
|---|---|---|---|---|---|---|
| 0° | 0.81 | 0.81 | 0.81 | 0.81 | 0.86 | 1.00 |
| 45° | 0.46 | 0.51 | 0.55 | 0.62 | 0.87 | 1.00 |
| 90° | 0.98 | 0.98 | 0.98 | 0.98 | 0.99 | 1.00 |

### E2. Onset allowed only in a central part of the gauge (surrogate)

The surrogate can restrict the onset region: `damage_zone` of `run_tensile` sets where the largest E and I1 − 3 are recorded, and the elastic path is the same. The region centre ±12 mm leaves 4.5 mm (0.75 gauge widths) to each junction. At 0° and 90° the strain is uniform inside it (table above), so the choice does not matter there. At 45° there is no uniform part: the largest strain over the width rises all the way from the centre to the junction. The 45° result therefore depends on the region, and four regions are given.

**E0 and c0 unchanged** (0.354, 0.804):

| onset allowed in | 0°: UTS | 0°: stretch | 0°: modulus | 45°: UTS | 45°: stretch | 45°: modulus | 90°: UTS | 90°: stretch | 90°: modulus |
|---|---|---|---|---|---|---|---|---|---|
| damage zone, 18 to 97 mm (as calibrated) | 31.87 | 1.429 | 133.5 | 11.52\* | 1.140\* | 97.8 | 18.42 | 1.481 | 89.0\* |
| whole gauge, ±16.5 mm | 38.65\* | 1.468 | 145.2\* | 14.02\* | 1.162\* | 103.3 | 18.77 | 1.484 | 91.1\* |
| centre ±12 mm | 42.05\* | 1.487 | 154.3\* | 21.66\* | 1.220\* | 122.8 | 19.38 | 1.490 | 91.1\* |
| centre ±8 mm | 42.06\* | 1.487 | 154.3\* | 24.89 | 1.242\* | 128.5 | 19.39 | 1.490 | 91.1\* |
| centre ±4 mm | 42.07\* | 1.487 | 154.3\* | 26.68 | 1.254\* | 131.5 | 19.39 | 1.490 | 91.1\* |

With E0 and c0 unchanged the 45° UTS enters its interval for the two smallest regions, but the 0° UTS rises to 42.05 MPa and leaves its own interval. The calibration would have changed: E0 = 0.354 was fitted to the strain at the junction, and the gauge strain at the calibrated 0° failure is 0.287.

**E0 and c0 refitted on 0° and 90° with the same onset region**, using the protocol's routine (`e2.fit_variant`: candidates F, M, FM and its selection rule). This refit exists only in this section. The same routine on the unrestricted curves returns the stored calibration (asserted to 1%).

| onset allowed in | model | E0 | c0 | calibration targets inside | 45°: UTS | stretch | modulus |
|---|---|---|---|---|---|---|---|
| damage zone, 18 to 97 mm (as calibrated) | FM | 0.354 | 0.804 | 4 of 4 | 11.52\* | 1.140\* | 97.8 |
| whole gauge, ±16.5 mm | FM | 0.305 | 0.797 | 4 of 4 | 11.37\* | 1.138\* | 95.1 |
| centre ±12 mm | FM | 0.287 | 0.786 | 4 of 4 | 16.33\* | 1.180\* | 108.7 |
| centre ±8 mm | FM | 0.287 | 0.786 | 4 of 4 | 18.92\* | 1.200\* | 114.3 |
| centre ±4 mm | FM | 0.287 | 0.786 | 4 of 4 | 20.41\* | 1.211\* | 117.1 |

Limiting onset to the whole gauge changes nothing (11.37 MPa): the concentration reaches into the last millimetres of the gauge. The UTS rises only when those ends are left out as well.

### E3. What the source says about where the specimens failed

From `arXiv:1302.3022 (pdftotext -layout text)` (line numbers of that file):

- "A total of 56 samples were tested successfully." (171-172)
- "Samples were clamped using specially designed anti-slip clamps, to counteract the tendency of samples to slip in ordinary grips." (178-180)
- "Each tensile test was videoed [...] This was to record any abnormal behaviour during the experiments and also for the subsequent use of Digital Image Correlation." (182-184)
- "a local magnification of the stretch ratio occurred just before rupture, close to the rupture site [...] For some samples this magnification was very localised while for others it was distributed over a larger area." (463-467)
- Fig. 7(b), caption: "Note the area of localised magnification in red. This is the location where rupture subsequently occurred." (511-512)
- Table 4: local maximum stretch 1.47 to 1.70 against overall stretch 1.38 to 1.50 in five samples (485-493).

The source does not say where along the specimen the ruptures occurred, and it gives no rule for excluding specimens that failed at the grips or in the taper. "Tested successfully" implies that some tests were not counted, without saying which or why. Fig. 7(b) of the PDF shows one specimen of unstated orientation: the red area lies in the narrow section and the taper visible in the image is at low strain (read off a small figure). The protocol's wording "matching the usual exclusion of grip failures" (line 16) is therefore an assumption about the experiments, not something the source reports.

### E4. Conclusion

1. **The strain concentration at the gauge-taper junction is real and explains part of the 45° failure.** Every simulated specimen first reaches onset on its edge, within 3.0 mm beyond the gauge. The governing strain there is 2.24 times its mid-line value at 45°, against 1.24 at 0° and 1.03 at 90°. The calibration absorbed the 0° and 90° factors into E0 and c0; the larger 45° factor then brings onset early.
2. **It does not explain all of it.** With onset limited to a central part of the gauge and E0, c0 refitted the same way, the 45° UTS rises from 11.52 to 16.33 MPa (centre ±12 mm) and 20.41 MPa (centre ±4 mm). That is 43% to 79% of the way to the lower bound of 22.80 MPa, and the failure stretch stays at 1.180 to 1.211 against [1.405, 1.635]. With E0 and c0 unchanged the UTS does enter the interval (24.89 and 26.68 MPa for ±8 and ±4 mm), but the 0° UTS is then 42.06 MPa, outside its own, so that comparison is not valid.
3. **Still untested:** full damage simulations with onset limited to the gauge; the misalignment sweep of section 1 with onset limited to the gauge (its values include the junction effect); how far the concentration depends on the taper shape, which `sim/mesh.py` digitised from a figure and replaced by a cosine, and on the edge elements (the 0.4 and 0.5 mm meshes agree); and where the real specimens failed, which the source does not report.
