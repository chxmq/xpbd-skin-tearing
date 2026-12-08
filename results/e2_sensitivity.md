# E2 secondary analyses: sensitivity of the held-out 45° prediction

Written by `experiments/e2_sensitivity.py`. These are the secondary analyses listed in `data/preregistration.md` (lines 17-18, 23, 49-52). They were pre-specified but had not been run. The calibrated values (model FM, E0 = 0.670, c0 = 0.721) are fixed; nothing is refitted.

**Where each number comes from**

- *Surrogate* (sections 1 to 3): the calibration surrogate of `e2_calibration.py`. It is an elastic dog-bone run (0.5 mm mesh) cut at the first load at which E_i ≥ E0 or I1 − 3 ≥ c0 anywhere in the damage zone. UTS is the load at that point, failure stretch the gauge stretch there.
- *Full* (section 4 and the check below): the stored full damage simulations `results/e2_full_goh_Middle_*.json` (0.4 mm mesh, G = 2 N/mm, clamped grips).
- No new full damage simulation was run (see "Not run").
- A value followed by \* lies outside the 95% CI of the measured group mean (Middle back, N = 9).

## Check: surrogate against the stored full runs

| angle | UTS, MPa: surrogate / full | failure stretch: surrogate / full | modulus, MPa: surrogate / full |
|---|---|---|---|
| 0° | 37.97 / 38.06 (-0.3%) | 1.464 / 1.465 (-0.0%) | 146.7 / 145.9 (+0.6%) |
| 45° | 30.75 / 29.62 (+3.8%) | 1.278 / 1.272 (+0.5%) | 140.6 / 139.0 (+1.2%) |
| 90° | 14.20 / 14.27 (-0.5%) | 1.438 / 1.439 (-0.1%) | 79.5 / 79.5 (+0.0%) |

The surrogate is high by 3.8% in UTS at worst (45°). Its mesh is coarser than that of the full runs, and its load step is six times the calibration step. With that step it reproduces the stored calibration values (`results/e2_calibration.json`) to 0.02% in UTS; the script asserts this.

## 1. Misalignment of the fibre bisector from the Langer line (surrogate)

The bisector is turned by an offset δ from the Langer line. In the 45° specimen it then lies at 45° + δ from the load, and the two families at 4° + δ and 86° + δ. Negative δ turns the bisector towards the load. The range is ±28°, two standard deviations (protocol: 14°; recomputed from Table 1 of the source: 13.8°). The 0° and 90° columns use the same offsets with E0 and c0 fixed.

| δ (°) | families to load (°) | 45°: UTS | 45°: stretch | 45°: modulus | 0°: UTS | 0°: stretch | 0°: modulus | 90°: UTS | 90°: stretch | 90°: modulus |
|---|---|---|---|---|---|---|---|---|---|---|
| -28 | -24, 58 | 37.57\* | 1.423 | 147.3\* | 26.57 | 1.301\* | 128.9 | 14.57 | 1.310\* | 88.9\* |
| -26 | -22, 60 | 36.75\* | 1.409 | 147.9\* | 27.80 | 1.320\* | 131.3 | 13.90 | 1.319\* | 82.9\* |
| -24 | -20, 62 | 33.90 | 1.383\* | 141.3\* | 30.69 | 1.349\* | 133.7 | 13.35 | 1.329\* | 82.4 |
| -22 | -18, 64 | 31.91 | 1.361\* | 138.6\* | 33.01 | 1.373\* | 140.0 | 12.90 | 1.339\* | 82.2 |
| -20 | -16, 66 | 28.99 | 1.333\* | 132.5 | 35.00 | 1.395\* | 142.7\* | 12.55 | 1.349\* | 77.3 |
| -18 | -14, 68 | 27.03 | 1.309\* | 126.6 | 37.89\* | 1.420 | 145.7\* | 12.26 | 1.358\* | 77.7 |
| -16 | -12, 70 | 26.37 | 1.294\* | 131.3 | 37.28\* | 1.426 | 149.0\* | 12.11\* | 1.368\* | 73.8 |
| -14 | -10, 72 | 26.02 | 1.280\* | 128.9 | 36.83\* | 1.431 | 145.3\* | 12.07\* | 1.378\* | 75.0 |
| -12 | -8, 74 | 26.04 | 1.269\* | 130.0 | 36.55\* | 1.436 | 142.1\* | 12.13\* | 1.389\* | 76.5 |
| -10 | -6, 76 | 27.23 | 1.266\* | 130.8 | 36.43\* | 1.442 | 146.4\* | 12.31 | 1.399\* | 74.0 |
| -8 | -4, 78 | 29.89 | 1.272\* | 141.8\* | 36.47\* | 1.447 | 144.0\* | 12.57 | 1.408\* | 76.5 |
| -6 | -2, 80 | 32.84 | 1.281\* | 148.8\* | 36.65\* | 1.452 | 142.2\* | 12.91 | 1.417\* | 74.9 |
| -4 | 0, 82 | 34.77 | 1.289\* | 150.1\* | 36.98\* | 1.456 | 144.4\* | 13.32 | 1.426\* | 78.2 |
| -2 | 2, 84 | 36.11\* | 1.299\* | 155.9\* | 37.44\* | 1.461 | 147.0\* | 13.73 | 1.433\* | 77.5 |
| +0 | 4, 86 | 30.75 | 1.278\* | 140.6\* | 37.97\* | 1.464 | 146.7\* | 14.20 | 1.438\* | 79.5 |
| +2 | 6, 88 | 25.90 | 1.263\* | 127.2 | 37.44\* | 1.461 | 147.0\* | 13.73 | 1.433\* | 77.5 |
| +4 | 8, 90 | 22.49\* | 1.257\* | 116.5 | 36.98\* | 1.456 | 144.4\* | 13.32 | 1.426\* | 78.2 |
| +6 | 10, 92 | 20.78\* | 1.263\* | 112.4 | 36.65\* | 1.452 | 142.2\* | 12.91 | 1.417\* | 74.9 |
| +8 | 12, 94 | 20.19\* | 1.278\* | 108.3 | 36.47\* | 1.447 | 144.0\* | 12.57 | 1.408\* | 76.5 |
| +10 | 14, 96 | 18.66\* | 1.284\* | 101.0 | 36.43\* | 1.442 | 146.4\* | 12.31 | 1.399\* | 74.0 |
| +12 | 16, 98 | 17.25\* | 1.291\* | 97.0 | 36.55\* | 1.436 | 142.1\* | 12.13\* | 1.389\* | 76.5 |
| +14 | 18, 100 | 16.08\* | 1.299\* | 93.0 | 36.83\* | 1.431 | 145.3\* | 12.07\* | 1.378\* | 75.0 |
| +16 | 20, 102 | 15.06\* | 1.307\* | 89.3 | 37.28\* | 1.426 | 149.0\* | 12.11\* | 1.368\* | 73.8 |
| +18 | 22, 104 | 14.24\* | 1.315\* | 85.8 | 37.89\* | 1.420 | 145.7\* | 12.26 | 1.358\* | 77.7 |
| +20 | 24, 106 | 13.56\* | 1.324\* | 85.1 | 35.00 | 1.395\* | 142.7\* | 12.55 | 1.349\* | 77.3 |
| +22 | 26, 108 | 13.03\* | 1.333\* | 79.7 | 33.01 | 1.373\* | 140.0 | 12.90 | 1.339\* | 82.2 |
| +24 | 28, 110 | 12.61\* | 1.343\* | 79.6 | 30.69 | 1.349\* | 133.7 | 13.35 | 1.329\* | 82.4 |
| +26 | 30, 112 | 12.32\* | 1.353\* | 75.1 | 27.80 | 1.320\* | 131.3 | 13.90 | 1.319\* | 82.9\* |
| +28 | 32, 114 | 12.14\* | 1.363\* | 75.7 | 26.57 | 1.301\* | 128.9 | 14.57 | 1.310\* | 88.9\* |
| mean | δ ~ N(0, 14°) | 25.11 | 1.292\* | 122.6 | 36.22\* | 1.434 | 143.9\* | 12.88 | 1.396\* | 77.1 |

- **45° UTS inside [22.80, 34.90] MPa for δ = -24°, -22°, -20°, -18°, -16°, -14°, -12°, -10°, -8°, -6°, -4°, +0°, +2°.** Over the sweep it runs from 12.14 MPa (δ = +28°) to 37.57 MPa (δ = -28°); at zero offset it is 30.75 MPa, and with one family exactly on the load axis (δ = −4°) 34.77 MPa.
- 45° failure stretch inside [1.405, 1.635]: only at δ = -28° (1.423, UTS outside), -26° (1.409, UTS outside). 45° modulus outside [71.8, 135.2] MPa at δ = -28°, -26°, -24°, -22°, -8°, -6°, -4°, -2°, +0°.
- Mean over the offsets (normal, SD 14°, cut at ±28°): 45° UTS 25.11 MPa (inside), lower than at zero offset; 0° UTS 36.22 MPa (interval [21.70, 35.58]); 90° UTS 12.88 MPa (interval [12.14, 20.92]).
- Calibration specimens (E0 and c0 fixed): the 0° UTS is 37.97 MPa at zero offset, 36.43 MPa at ±10° and 26.57 MPa at ±28°. Each target is inside its interval: 0° UTS not even at δ = 0, 0° failure stretch up to ±18°, 90° UTS up to ±10°, 90° failure stretch not even at δ = 0. The four are not all inside even at zero offset.
- Onset is inter-fibre at 0°: |δ| = 0°, 2°, 4°, 6°, 8°, 10°, 12°, 14°, 16°, 18°; 45°: δ = -28°, -6°, -4°, 10°, 12°, 14°, 16°, 18°, 20°, 22°, 24°, 26°, 28°; 90°: |δ| = 0°, 2°, 4°, 6°, 8°, 10°, 12°, 14°, 16°, 18°, 20°, 22°, 24°, 26°, 28°, and by fibre rupture elsewhere.
- The 0° and 90° specimens are mirror-symmetric in δ, so they were run for δ ≥ 0 only. One run at δ = −28° (0° specimen) checks this on the unsymmetric mesh: UTS 27.61 against 26.57 MPa (+3.9%), failure stretch 1.308 against 1.301. Read off-axis UTS values as good to about 5%.
- The Newton solver missed its tolerance in 125 load steps over the 66 runs. None is next to an onset, so no UTS or failure stretch depends on one (asserted), and none lies in the range that sets a modulus (above half the UTS).

## 2. κ at 45° (surrogate)

| κ | source | UTS | failure stretch | modulus | onset |
|---|---|---|---|---|---|
| 0.1009 | lowest in Table 1 | 28.20 | 1.219\* | 157.5\* | fibre |
| 0.1404 | used (mean of Table 1) | 30.75 | 1.278\* | 140.6\* | fibre |
| 0.1535 | fitted parallel specimen (Table 2) | 31.42 | 1.301\* | 137.4\* | fibre |
| 0.1675 | highest in Table 1 | 32.06 | 1.328\* | 129.3 | fibre |

UTS moves from 28.20 to 32.06 MPa over the measured range of κ; 4 of the 4 values are inside [22.80, 34.90] MPa.

## 3. G = 1 and 4 N/mm, and sliding grips

The protocol defines these as full dog-bone simulations (`full_extra` in `e2_calibration.py`). They were **not run**. The first 6 load steps of the 45° full configuration took 93 s on one core with the other jobs running (15 s per step, every Newton solve at its 40-iteration cap). The stored 45° run has 199 steps, which gives 20 to 30 minutes, at or above the 20-minute limit set for this task. The 0° and 90° runs have 325 and 305 steps. Surrogate-based estimates:

- **G.** G does not enter the surrogate, so its estimate is 30.75 MPa for any G (full run at G = 2: 29.62 MPa). In the stored full runs energy is first dissipated at 0° in the peak step; at 45° after the peak step; at 90° from P = 5.75 MPa (gauge stretch 1.331), before the peak step. Where nothing is dissipated before the peak step, G = 1 N/mm follows the same path up to the peak; where energy is dissipated earlier, G can change the UTS. G = 4 N/mm can raise the UTS only if the specimen carries more load after the first onset. That was not measured.
- **Sliding grips.** The surrogate was run with sliding grips (elastic run, same onset rule):

| angle | clamped: UTS | stretch | modulus | sliding: UTS | stretch | modulus | onset (sliding) |
|---|---|---|---|---|---|---|---|
| 0° | 37.97\* | 1.464 | 146.7\* | 24.50 | 1.380\* | 119.5 | inter-fibre |
| 45° | 30.75 | 1.278\* | 140.6\* | 31.32 | 1.282\* | 143.7\* | fibre |
| 90° | 14.20 | 1.438\* | 79.5 | 5.19\* | 1.322\* | 54.3 | inter-fibre |

Sliding grips change the 45° UTS from 30.75 to 31.32 MPa. The grips act on the elastic field, which the surrogate resolves. What is missing is the softening after onset.

## 4. Clamp-to-clamp stretch (full, stored curves)

The same stored curves, with the stretch taken clamp to clamp (free length 68 mm) instead of over the 33 mm gauge. UTS does not depend on the stretch measure.

| angle | UTS | failure stretch: gauge | clamp | measured interval | modulus: gauge | clamp | measured interval | strain energy: gauge | clamp | measured interval |
|---|---|---|---|---|---|---|---|---|---|---|
| 0° | 38.06\* | 1.465 | 1.392\* | [1.406, 1.514] | 145.9\* | 163.6\* | [84.4, 140.5] | 5.39 | 4.82 | [3.13, 5.43] |
| 45° | 29.62 | 1.272\* | 1.239\* | [1.405, 1.635] | 139.0\* | 156.9\* | [71.8, 135.2] | 3.34\* | 2.96\* | [3.39, 7.37] |
| 90° | 14.27 | 1.439\* | 1.368\* | [1.459, 1.581] | 79.5 | 87.5\* | [44.8, 82.7] | 1.39\* | 1.29\* | [2.30, 3.66] |

Clamp to clamp, the failure stretch is 1.392 at 0° (gauge 1.465; clamp value outside [1.406, 1.514]), 1.239 at 45° (gauge 1.272; clamp value outside [1.405, 1.635]), 1.368 at 90° (gauge 1.439; clamp value outside [1.459, 1.581]). The calibration was done on gauge stretch. The source took stretch from the cross-head displacement divided by "the initial length" of the specimen (`arXiv:1302.3022 (pdftotext -layout text)`, lines 206-207 and 256-257). It does not say whether that is the gauge or the clamp-to-clamp length. The protocol's alternative definition, stretch at UTS, gives the same values as the failure stretch in the stored runs (largest difference 0.0000).

## 5. Conclusion

1. **The pre-specified variations move the 45° UTS across its interval [22.80, 34.90] MPa.** Bisector offsets within ±28° give 12.14 to 37.57 MPa, inside for δ = -24° to +2° (not at every offset in between); κ over its measured range gives 28.20 to 32.06 MPa; sliding grips give 31.32 MPa (inside). G does not enter the surrogate, and no full run at G = 1 or 4 N/mm was made. The surrogate error (4%) and the mesh effect (4%) are small against the spread over δ.
2. **The calibration criterion is not met.** At zero offset the 0° UTS (37.97 MPa) and the 90° failure stretch (1.438) lie outside their intervals. FM was selected by the protocol's fallback rule (lowest objective).
3. **E0 is not identified.** Every E0 ≥ 0.652 gives the same calibration objective, because the fibre route does not govern at the 0° and 90° onsets. Over that range the 45° surrogate UTS runs from 29.51 to 39.27 MPa (the value of M), and it leaves the interval above E0 = 0.727. At the fitted E0 = 0.670 it is 30.74 MPa.
4. Within the pre-specified variations, and within the range of E0 that fits equally well, the 45° UTS lies inside its interval in some cases and outside it in others.

Still untested: a half-angle other than 41° or two unequal families (not in the protocol), offset and κ varied together, and full damage simulations of any case in sections 1 to 3. A post hoc follow-up on where the first onset occurs is at the end of this file, under "Exploratory (post hoc)".

## Not run

- Full damage simulations at G = 1 and 4 N/mm and with sliding grips (section 3 gives the reason and the surrogate-based estimates).
- G = 20 N/mm, added to the protocol as a sensitivity value on 2 December 2026, for the same reason.
- The Bottom-back refit (protocol line 50) was already run and is in `results/e2_report.json`; it is not repeated here.

## Exploratory (post hoc)

**Not pre-specified.** Written by `experiments/e2_onset_location.py` after the results above were known, to follow up one observation made while running them. Read it as a lead to be tested, not as a confirmed result. It changes no result above this heading. All numbers are from elastic runs (the surrogate, or the elastic state on the mesh of the full runs). No damage simulation was run.

### E1. Where the first onset occurs

The stored full runs keep no element data, so the elastic state at the load step after the peak row was recomputed on the same 0.4 mm mesh. The 0° full run first dissipates energy in its peak row. The 45° full run dissipates nothing before its peak row. The 90° full run dissipates energy from P = 5.75 MPa, before its peak of 14.27 MPa, so its recomputed state shows where the elastic onset measure is largest at the peak load, not the first damage. The surrogate rows are the state at its interpolated onset (0.5 mm mesh). The gauge runs from x = 41 to 74 mm, where it joins the tapers; its centre is at 57.5 mm and its edges at y = ±3 mm. The clamps end at x = 23.5 and 91.5 mm, inside the protocol's damage zone (18 to 97 mm). "Mid-line" is the median over the elements within 0.5 mm of the centre line and 12 mm of the gauge centre. E is the larger fibre strain of the two families.

| run | angle | onset by | element x, y (mm) | beyond the junction (mm) | from the edge (mm) | E there | I1 − 3 there | mid-line E | mid-line I1 − 3 | element / mid-line |
|---|---|---|---|---|---|---|---|---|---|---|
| full-run mesh | 0° | inter-fibre | 40.2, +2.98 | 0.8, in the taper | 0.05 | 0.376 | 0.729 | 0.330 | 0.691 | 1.05 |
| full-run mesh | 45° | fibre | 40.2, -2.96 | 0.8, in the taper | 0.07 | 0.670 | 0.446 | 0.361 | 0.235 | 1.86 |
| full-run mesh | 90° | inter-fibre | 23.4, +11.22 | 17.6, at the clamp edge | 0.06 | 0.131 | 0.919 | 0.166 | 0.714 | 1.29 |
| surrogate | 0° | inter-fibre | 40.3, -2.95 | 0.7, in the taper | 0.08 | 0.376 | 0.721 | 0.328 | 0.687 | 1.05 |
| surrogate | 45° | fibre | 74.9, +2.96 | 0.9, in the taper | 0.08 | 0.670 | 0.457 | 0.370 | 0.243 | 1.81 |
| surrogate | 90° | inter-fibre | 74.3, -2.92 | 0.3, in the taper | 0.08 | 0.174 | 0.721 | 0.163 | 0.708 | 1.02 |

- In 5 of 6 cases the first onset is in an element on the specimen edge, in the taper, 0.3 to 0.9 mm beyond the gauge-taper junction. The junction at the other end reaches at least 99.2% of the same value.
- Full-run mesh, 90°: the largest onset measure is on the specimen edge at the clamp edge (x = 23.4 mm), 1.28 times the onset value; the largest value at the other end of the specimen is 1.02 (x = 91.4 mm).
- The measure that governs onset at the element of the table is 1.05, 1.86 and 1.29 times its mid-line value at 0°, 45° and 90° (full-run mesh); the surrogate gives 1.05, 1.81 and 1.02.
- At the predicted 45° failure the mid-line fibre strain is 0.361, against E0 = 0.670.

Largest onset ratio over the width (the larger of E/E0 and (I1 − 3)/c0) at the first-onset load, by distance from the gauge centre (surrogate mesh):

| angle | mid-line | within ±4 mm | within ±8 mm | within ±12 mm | whole gauge | taper, first 3 mm |
|---|---|---|---|---|---|---|
| 0° | 0.95 | 0.95 | 0.95 | 0.95 | 0.98 | 1.00 |
| 45° | 0.55 | 0.59 | 0.62 | 0.68 | 0.89 | 1.00 |
| 90° | 0.98 | 0.98 | 0.98 | 0.98 | 0.99 | 1.00 |

### E2. Onset allowed only in a central part of the gauge (surrogate)

The surrogate can restrict the onset region: `damage_zone` of `run_tensile` sets where the largest E and I1 − 3 are recorded, and the elastic path is the same. The region centre ±12 mm leaves 4.5 mm (0.75 gauge widths) to each junction. At 0° and 90° the strain is uniform inside it (table above), so the choice does not matter there. At 45° there is no uniform part: the largest strain over the width rises all the way from the centre to the junction. The 45° result therefore depends on the region, and four regions are given.

**E0 and c0 unchanged** (0.670, 0.721):

| onset allowed in | 0°: UTS | 0°: stretch | 0°: modulus | 45°: UTS | 45°: stretch | 45°: modulus | 90°: UTS | 90°: stretch | 90°: modulus |
|---|---|---|---|---|---|---|---|---|---|
| damage zone, 18 to 97 mm (as calibrated) | 37.97\* | 1.464 | 146.7\* | 30.75 | 1.278\* | 140.6\* | 14.20 | 1.438\* | 79.5 |
| whole gauge, ±16.5 mm | 39.04\* | 1.470 | 146.7\* | 36.51\* | 1.311\* | 151.4\* | 14.42 | 1.441\* | 79.5 |
| centre ±12 mm | 41.16\* | 1.482 | 150.2\* | 53.39\* | 1.392\* | 186.7\* | 14.87 | 1.445\* | 81.7 |
| centre ±8 mm | 41.16\* | 1.482 | 150.2\* | 59.88\* | 1.419 | 199.8\* | 14.88 | 1.446\* | 81.7 |
| centre ±4 mm | 41.17\* | 1.482 | 150.2\* | no onset | no onset | no onset | 14.88 | 1.446\* | 81.7 |

With E0 and c0 unchanged the 45° UTS is 36.51 MPa, 53.39 MPa, 59.88 MPa, without onset up to stretch 1.75 for the four regions, and the 0° UTS is 39.04 to 41.17 MPa (interval [21.70, 35.58]). These are not a valid prediction: E0 and c0 were fitted with onset allowed in the whole damage zone.

**E0 and c0 refitted on 0° and 90° with the same onset region**, using the protocol's routine (`e2.fit_variant`: candidates F, M, FM and its selection rule). This refit exists only in this section. The same routine on the unrestricted curves returns the stored model, c0 and objective (asserted to 1%; E0 is not identified there).

| onset allowed in | model | E0 | c0 | calibration targets inside | 45°: UTS | stretch | modulus |
|---|---|---|---|---|---|---|---|
| damage zone, 18 to 97 mm (as calibrated) | FM | 0.670 | 0.721 | 2 of 4 | 30.75 | 1.278\* | 140.6\* |
| whole gauge, ±16.5 mm | FM | 0.305 | 0.798 | 4 of 4 | 11.62\* | 1.140\* | 94.9 |
| centre ±12 mm | FM | 0.287 | 0.787 | 4 of 4 | 16.49\* | 1.182\* | 110.6 |
| centre ±8 mm | FM | 0.287 | 0.787 | 4 of 4 | 19.00\* | 1.201\* | 117.0 |
| centre ±4 mm | FM | 0.287 | 0.787 | 4 of 4 | 20.46\* | 1.211\* | 117.0 |

With onset kept in the whole gauge the refitted 45° UTS is 11.62 MPa, and 16.49 to 20.46 MPa for the central regions, against 30.75 MPa with onset allowed in the whole damage zone.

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

1. **Where onset starts.** Next to the gauge, the governing measure is 1.86 times its mid-line value at 45°, against 1.05 at 0° and 1.02 at 90° (surrogate). On the full-run mesh at 90° the largest value is at the clamp edge, which lies inside the protocol's damage zone with the 68 mm free length. No first onset lies in the gauge section.
2. **Onset kept in the gauge.** With onset limited to the gauge or a central part of it and E0, c0 refitted the same way, all four calibration targets are inside their intervals (objective 6.14), and the 45° UTS is 11.62 to 20.46 MPa, below 22.80 MPa; the failure stretch is 1.140 to 1.211, outside [1.405, 1.635]. With onset allowed in the whole damage zone, 2 of the 4 calibration targets are inside and the 45° UTS is 30.75 MPa, inside its interval. In these runs the 45° UTS reaches its interval only when onset outside the gauge section is allowed.
3. **Still untested:** full damage simulations with onset limited to the gauge; the misalignment sweep of section 1 with onset limited to the gauge (its values include the junction effect); how far the concentration depends on the taper shape, which `sim/mesh.py` digitised from a figure and replaced by a cosine, and on the edge elements; and where the real specimens failed, which the source does not report.
