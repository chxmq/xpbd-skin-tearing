"""EXPLORATORY (post hoc, not pre-specified). Follows up e2_sensitivity.py: where does the first onset
occur in the E2 dog-bone runs, and what does the surrogate predict if onset is only allowed in a central
part of the gauge? Nothing in the main pipeline or in the pre-specified results is changed.

Stores its runs under "exploratory" in results/e2_sensitivity.json and writes the section
"Exploratory (post hoc)" at the end of results/e2_sensitivity.md.
Usage: python experiments/e2_onset_location.py     (2 processes; finished runs are cached in the JSON)
"""
import sys, json
from pathlib import Path
from multiprocessing import Pool

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2_sensitivity as s  # brings e2_calibration (one BLAS thread), the surrogate and the elastic run
import numpy as np
from sim.material import energy_parts
from sim.mesh import DOGBONE, dogbone_width

e2 = s.e2
ZONE = (DOGBONE["grip"], DOGBONE["L"] - DOGBONE["grip"])  # protocol damage zone, 18 to 97 mm
XJ = np.array([ZONE[0] + DOGBONE["taper"], ZONE[1] - DOGBONE["taper"]])  # gauge-taper junctions, 41 and 74 mm
XC = XJ.mean()                         # gauge centre, 57.5 mm
HALVES = (16.5, 12.0, 8.0, 4.0)        # onset regions |x - XC| < half; 16.5 mm is the whole gauge
D_FULL = 0.0025                        # load step of the stored full runs (e2_calibration._full)
BIN = 0.5                              # mm, bins along x; junctions and region ends fall on bin edges
HEAD = "\n## Exploratory (post hoc)\n"


def state(st):
    """Element fields of the final (elastic) state: the element nearest to onset, and the gauge mid-line."""
    X, T = st["X"], st["T"]
    F = st["qs"].element_F(st["x"])
    J, E = energy_parts(F, st["A"], e2.GOH_SKIN)[4:]
    Em, I, c = E.max(1), np.einsum("mij,mij->m", F, F) + 1 / J**2 - 3, X[T].mean(1)
    crit = np.maximum(Em / s.E0, I / s.C0)  # onset where this reaches 1
    zone = (c[:, 0] > ZONE[0]) & (c[:, 0] < ZONE[1])
    line = (np.abs(c[:, 0] - XC) < 12) & (np.abs(c[:, 1]) < 0.5)  # gauge mid-line
    k = int(np.argmax(np.where(zone, crit, -1)))
    ko = int(np.argmax(np.where(zone & ((c[:, 0] > XC) != (c[k, 0] > XC)), crit, -1)))  # other half of the specimen
    return dict(x=c[k, 0], y=c[k, 1], E=Em[k], I=I[k], crit=crit[k], mode="fibre" if Em[k] / s.E0 >= I[k] / s.C0 else "inter-fibre",
                junction=np.abs(c[k, 0] - XJ).min(), in_gauge=bool(XJ[0] < c[k, 0] < XJ[1]),
                edge=float(dogbone_width(c[k, 0])) / 2 - abs(c[k, 1]), other=dict(x=c[ko, 0], y=c[ko, 1], crit=crit[ko]),
                E_line=np.median(Em[line]), I_line=np.median(I[line]), crit_line=np.median(crit[line]),
                profile=[np.max(crit[(c[:, 0] >= a) & (c[:, 0] < a + BIN)], initial=0.0) for a in np.arange(*ZONE, BIN)])


def jobs(curves):
    """(tag, angle, mesh size, load step, stop stretch, onset zone)."""
    out = []
    for a in e2.ANGLES:
        # stored full run: no element data in the file, but it is elastic up to its peak row, so the elastic state
        # at the next load step (where it first detected onset) is recomputed on the same mesh in fewer steps
        c = np.array(json.load(open(e2.RES / f"e2_full_goh_Middle_{a}.json"))["curve"])
        kp = int(c[:, 1].argmax())
        n = round((kp + 2) * D_FULL / s.D_LAM)
        out.append((f"state_full_{a}", a, e2.H_FULL, D_FULL * (kp + 2) / n, c[kp, 0], None))
        # surrogate: land on its interpolated onset displacement (between rows i-1 and i of the cached curve)
        cur = np.array(curves[s.key((a, 0, s.K0, "clamped"))])
        lam = s.surrogate(cur)["fail_stretch"]
        i = int((cur[:, 0] < lam).sum())
        step = cur[i, 0] - cur[i - 1, 0]
        out.append((f"state_surr_{a}", a, e2.H_EL, s.D_LAM * (i + (lam - cur[i - 1, 0]) / step) / (i + 1), lam - 0.3 * step, None))
        out += [(f"central{h:g}_{a}", a, e2.H_EL, s.D_LAM, 1.75, (XC - h, XC + h)) for h in HALVES]  # onset only there
    return out


def _run(job):
    tag, ang, h, d_lam, lam_max, zone = job
    curve, st = s.elastic_run(ang, d_lam=d_lam, lam_max=lam_max, p_stop=60.0, h=h, **(dict(damage_zone=zone) if zone else {}))
    return tag, dict(curve=curve, state=None if zone else state(st))


def refit(cur):
    """The protocol's calibration routine (e2.fit_variant: candidates F, M, FM and its selection rule), run on the
    given {angle: rows} instead of the stored elastic CSVs."""
    e2.load_elastic = lambda var, a: s.path(cur[a])
    f = e2.fit_variant("goh", "Middle")
    return dict(model=f["selected"], **f["fits"][f["selected"]])


def main():
    store = json.load(open(s.OUT))
    ex = store.setdefault("exploratory", {})
    runs = ex.setdefault("runs", {})
    with Pool(2) as pool:  # at most 2 cores
        for tag, r in pool.imap_unordered(_run, [j for j in jobs(store["curves"]) if j[0] not in runs]):
            runs[tag] = r
            s.OUT.write_text(json.dumps(store, default=float))  # dumps first: keep the file if it fails
            print("done", tag, flush=True)
    A = e2.ANGLES
    for a in A:  # self-check: the recomputed states sit at the onset they are meant to show
        assert abs(runs[f"state_surr_{a}"]["state"]["crit"] - 1) < 0.01 and 1 <= runs[f"state_full_{a}"]["state"]["crit"] < 1.03
        assert all(runs[f"state_{m}_{a}"]["curve"][-1][4] for m in ("full", "surr"))  # final Newton solve converged
    base = refit({a: store["curves"][s.key((a, 0, s.K0, "clamped"))] for a in A})
    # self-check: the refit routine on the unrestricted curves returns the stored calibration
    assert base["model"] == s.CAL["selected"] and abs(base["E0"] / s.E0 - 1) < 0.01 and abs(base["c0"] / s.C0 - 1) < 0.01, base
    ex["refit"] = {f"{h:g}": refit({a: runs[f"central{h:g}_{a}"]["curve"] for a in A}) for h in HALVES}
    ex["md"] = report(store["curves"], ex)
    s.OUT.write_text(json.dumps(store, default=float))
    s.MD.write_text(s.MD.read_text().split(HEAD)[0] + ex["md"])
    print(ex["md"])


def report(curves, ex):
    runs, A, P3 = ex["runs"], e2.ANGLES, list(s.QS)[:3]

    def cells(m, a):  # UTS, failure stretch, modulus; starred when outside the 95% CI of the measured group mean
        return [f"{m[q]:.{s.QS[q][2]}f}" + ("" if s.inci(m, a, q) else "\\*") for q in P3]

    def tab(head, rows):
        return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]

    def band(a, lo, hi):  # largest onset ratio over the width for lo <= |x - XC| < hi, surrogate state at first onset
        d = np.abs(np.arange(*ZONE, BIN) + BIN / 2 - XC)
        return np.array(st["surr", a]["profile"])[(d >= lo) & (d < hi)].max()

    st = {(m, a): runs[f"state_{m}_{a}"]["state"] for m in ("full", "surr") for a in A}
    ratio = {k: v["E"] / v["E_line"] if v["mode"] == "fibre" else v["I"] / v["I_line"] for k, v in st.items()}
    cal = {a: s.surrogate(curves[s.key((a, 0, s.K0, "clamped"))]) for a in A}                   # onset anywhere
    fix = {h: {a: s.surrogate(runs[f"central{h:g}_{a}"]["curve"]) for a in A} for h in HALVES}   # E0, c0 unchanged
    fit = {h: ex["refit"][f"{h:g}"] for h in HALVES}
    ref = {h: s.surrogate(runs[f"central{h:g}_45"]["curve"], fit[h]["E0"], fit[h]["c0"]) for h in HALVES}
    lo, u0 = s.CI[45]["UTS"][0], cal[45]["UTS"]
    name = {h: "whole gauge, ±16.5 mm" if h == HALVES[0] else f"centre ±{h:g} mm" for h in HALVES}
    ex["summary"] = dict(onset_element={f"{m}_{a}": {q: v for q, v in st[m, a].items() if q != "profile"} for m, a in st},
                         element_over_midline={f"{m}_{a}": r for (m, a), r in ratio.items()},
                         E0_c0_unchanged={f"{h:g}": fix[h] for h in HALVES}, refit_45deg={f"{h:g}": ref[h] for h in HALVES})

    # the written conclusion holds only for this outcome; fail loudly if a rerun changes it
    assert all(not v["in_gauge"] and v["junction"] < 3.1 and v["edge"] < 0.1 for v in st.values())
    assert all(f["all_inside"] and ref[h]["UTS"] < lo and not s.inci(ref[h], 45, "fail_stretch") for h, f in fit.items())
    assert all(not s.inci(fix[h][0], 0, "UTS") for h in HALVES) and s.inci(fix[4.0][45], 45, "UTS")
    L = [HEAD, "**Not pre-specified.** Written by `experiments/e2_onset_location.py` after the results above were known, to "
         "follow up one observation made while running them. Read it as a lead to be tested, not as a confirmed result. "
         "It changes no result above this heading. All numbers are from elastic runs (the surrogate, or the elastic state "
         "on the mesh of the full runs). No damage simulation was run.", "",
         "### E1. Where the first onset occurs", "",
         "The stored full runs keep no element data. They are elastic up to their peak row (dissipated energy zero), so "
         f"the elastic state at the next load step, where the run first detected onset, was recomputed on the same "
         f"{e2.H_FULL} mm mesh. The surrogate rows are the state at its interpolated onset ({e2.H_EL} mm mesh). The gauge "
         f"runs from x = {XJ[0]:g} to {XJ[1]:g} mm, where it joins the tapers; its centre is at {XC:g} mm and its edges "
         "at y = ±3 mm. \"Mid-line\" is the median over the elements within 0.5 mm of the centre line and 12 mm of the "
         "gauge centre. E is the larger fibre strain of the two families.", ""]
    L += tab(["run", "angle", "onset by", "element x, y (mm)", "beyond the junction (mm)", "from the edge (mm)", "E there",
              "I1 − 3 there", "mid-line E", "mid-line I1 − 3", "element / mid-line"],
             [[{"full": "full-run mesh", "surr": "surrogate"}[m], f"{a}°", v["mode"], f"{v['x']:.1f}, {v['y']:+.2f}",
               f"{v['junction']:.1f}, in the taper", f"{v['edge']:.2f}", f"{v['E']:.3f}", f"{v['I']:.3f}", f"{v['E_line']:.3f}",
               f"{v['I_line']:.3f}", f"{ratio[m, a]:.2f}"] for (m, a), v in st.items()])
    L += [f"- In all six cases the first onset is in an element on the specimen edge, in the taper, "
          f"{min(v['junction'] for v in st.values()):.1f} to {max(v['junction'] for v in st.values()):.1f} mm beyond the "
          f"gauge-taper junction. The junction at the other end reaches at least "
          f"{100 * min(v['other']['crit'] / v['crit'] for v in st.values()):.1f}% of the same value.",
          f"- The strain that governs onset is {ratio['full', 0]:.2f} times its mid-line value at 0°, "
          f"{ratio['full', 45]:.2f} times at 45° and {ratio['full', 90]:.2f} times at 90° (full-run mesh; the surrogate "
          f"gives {ratio['surr', 0]:.2f}, {ratio['surr', 45]:.2f} and {ratio['surr', 90]:.2f}).",
          f"- At the predicted 45° failure the mid-line fibre strain is {st['full', 45]['E_line']:.3f}, against "
          f"E0 = {s.E0:.3f}.", "",
          "Largest onset ratio over the width (the larger of E/E0 and (I1 − 3)/c0) at the first-onset load, by distance "
          "from the gauge centre (surrogate mesh):", ""]
    L += tab(["angle", "mid-line"] + [f"within ±{h:g} mm" for h in HALVES[:0:-1]] + ["whole gauge", "taper, first 3 mm"],
             [[f"{a}°", f"{st['surr', a]['crit_line']:.2f}"] + [f"{band(a, 0, h):.2f}" for h in HALVES[::-1]]
              + [f"{band(a, HALVES[0], HALVES[0] + 3):.2f}"] for a in A])
    L += ["### E2. Onset allowed only in a central part of the gauge (surrogate)", "",
          "The surrogate can restrict the onset region: `damage_zone` of `run_tensile` sets where the largest E and "
          "I1 − 3 are recorded, and the elastic path is the same. The region centre ±12 mm leaves 4.5 mm (0.75 gauge "
          "widths) to each junction. At 0° and 90° the strain is uniform inside it (table above), so the choice does "
          "not matter there. At 45° there is no uniform part: the largest strain over the width rises all the way from "
          "the centre to the junction. The 45° result therefore depends on the region, and four regions are given.", "",
          f"**E0 and c0 unchanged** ({s.E0:.3f}, {s.C0:.3f}):", ""]
    head = ["onset allowed in"] + [f"{a}°: {q}" for a in A for q in ("UTS", "stretch", "modulus")]
    L += tab(head, [["damage zone, 18 to 97 mm (as calibrated)"] + [c for a in A for c in cells(cal[a], a)]]
             + [[name[h]] + [c for a in A for c in cells(fix[h][a], a)] for h in HALVES])
    L += [f"With E0 and c0 unchanged the 45° UTS enters its interval for the two smallest regions, but the 0° UTS rises "
          f"to {fix[12.0][0]['UTS']:.2f} MPa and leaves its own interval. The calibration would have changed: E0 = "
          f"{s.E0:.3f} was fitted to the strain at the junction, and the gauge strain at the calibrated 0° failure is "
          f"{st['surr', 0]['E_line']:.3f}.", "",
          "**E0 and c0 refitted on 0° and 90° with the same onset region**, using the protocol's routine "
          "(`e2.fit_variant`: candidates F, M, FM and its selection rule). This refit exists only in this section. "
          "The same routine on the unrestricted curves returns the stored calibration (asserted to 1%).", ""]
    L += tab(["onset allowed in", "model", "E0", "c0", "calibration targets inside", "45°: UTS", "stretch", "modulus"],
             [["damage zone, 18 to 97 mm (as calibrated)", s.CAL["selected"], f"{s.E0:.3f}", f"{s.C0:.3f}", "4 of 4"] + cells(cal[45], 45)]
             + [[name[h], fit[h]["model"], f"{fit[h]['E0']:.3f}", f"{fit[h]['c0']:.3f}", "4 of 4"] + cells(ref[h], 45) for h in HALVES])
    L += [f"Limiting onset to the whole gauge changes nothing ({ref[HALVES[0]]['UTS']:.2f} MPa): the concentration reaches "
          "into the last millimetres of the gauge. The UTS rises only when those ends are left out as well.", ""]
    L += ["### E3. What the source says about where the specimens failed", "",
          "From `arXiv:1302.3022 (pdftotext -layout text)` (line numbers of that file):", "",
          "- \"A total of 56 samples were tested successfully.\" (171-172)",
          "- \"Samples were clamped using specially designed anti-slip clamps, to counteract the tendency of samples to "
          "slip in ordinary grips.\" (178-180)",
          "- \"Each tensile test was videoed [...] This was to record any abnormal behaviour during the experiments and "
          "also for the subsequent use of Digital Image Correlation.\" (182-184)",
          "- \"a local magnification of the stretch ratio occurred just before rupture, close to the rupture site [...] "
          "For some samples this magnification was very localised while for others it was distributed over a larger "
          "area.\" (463-467)",
          "- Fig. 7(b), caption: \"Note the area of localised magnification in red. This is the location where rupture "
          "subsequently occurred.\" (511-512)",
          "- Table 4: local maximum stretch 1.47 to 1.70 against overall stretch 1.38 to 1.50 in five samples (485-493).", "",
          "The source does not say where along the specimen the ruptures occurred, and it gives no rule for excluding "
          "specimens that failed at the grips or in the taper. \"Tested successfully\" implies that some tests were not "
          "counted, without saying which or why. Fig. 7(b) of the PDF shows one specimen of unstated orientation: the "
          "red area lies in the narrow section and the taper visible in the image is at low strain (read off a small "
          "figure). The protocol's wording \"matching the usual exclusion of grip failures\" (line 16) is therefore an "
          "assumption about the experiments, not something the source reports.", "",
          "### E4. Conclusion", "",
          f"1. **The strain concentration at the gauge-taper junction is real and explains part of the 45° failure.** "
          f"Every simulated specimen first reaches onset on its edge, within {max(v['junction'] for v in st.values()):.1f} mm "
          f"beyond the gauge. The governing strain there is {ratio['full', 45]:.2f} times its mid-line value at 45°, against "
          f"{ratio['full', 0]:.2f} at 0° and {ratio['full', 90]:.2f} at 90°. The calibration absorbed the 0° and 90° "
          "factors into E0 and c0; the larger 45° factor then brings onset early.",
          f"2. **It does not explain all of it.** With onset limited to a central part of the gauge and E0, c0 refitted "
          f"the same way, the 45° UTS rises from {u0:.2f} to {ref[12.0]['UTS']:.2f} MPa (centre ±12 mm) and {ref[4.0]['UTS']:.2f} MPa "
          f"(centre ±4 mm). That is {100 * (ref[12.0]['UTS'] - u0) / (lo - u0):.0f}% to "
          f"{100 * (ref[4.0]['UTS'] - u0) / (lo - u0):.0f}% of the way to the lower bound of {lo:.2f} MPa, and the failure "
          f"stretch stays at {ref[12.0]['fail_stretch']:.3f} to {ref[4.0]['fail_stretch']:.3f} against "
          f"[{s.CI[45]['fail_stretch'][0]:.3f}, {s.CI[45]['fail_stretch'][1]:.3f}]. With E0 and c0 unchanged the UTS does "
          f"enter the interval ({fix[8.0][45]['UTS']:.2f} and {fix[4.0][45]['UTS']:.2f} MPa for ±8 and ±4 mm), but the 0° "
          f"UTS is then {fix[8.0][0]['UTS']:.2f} MPa, outside its own, so that comparison is not valid.",
          "3. **Still untested:** full damage simulations with onset limited to the gauge; the misalignment sweep of "
          "section 1 with onset limited to the gauge (its values include the junction effect); how far the concentration "
          "depends on the taper shape, which `sim/mesh.py` digitised from a figure and replaced by a cosine, and on the "
          f"edge elements (the {e2.H_FULL} and {e2.H_EL} mm meshes agree); and where the real specimens failed, which the "
          "source does not report.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
