"""EXPLORATORY (post hoc, not pre-specified). Follows up e2_sensitivity.py: where does the first onset
occur in the E2 dog-bone runs, and what does the surrogate predict if onset is only allowed in a central
part of the gauge? Nothing in the main pipeline or in the pre-specified results is changed.

Stores its runs under "exploratory" in results/e2_sensitivity.json and writes the section
"Exploratory (post hoc)" at the end of results/e2_sensitivity.md.
Usage: python experiments/e2_onset_location.py     (2 processes; finished runs are cached in the JSON)
"""
import sys, json, inspect
from pathlib import Path
from multiprocessing import Pool

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2_sensitivity as s  # brings e2_calibration (one BLAS thread), the surrogate and the elastic run
import numpy as np
from sim.material import energy_parts
from sim.mesh import DOGBONE, dogbone_width
from sim.tensile import run_tensile

e2 = s.e2
ZONE = (DOGBONE["grip"], DOGBONE["L"] - DOGBONE["grip"])  # protocol damage zone, 18 to 97 mm
XJ = np.array([ZONE[0] + DOGBONE["taper"], ZONE[1] - DOGBONE["taper"]])  # gauge-taper junctions, 41 and 74 mm
XC = XJ.mean()                         # gauge centre, 57.5 mm
HALVES = (16.5, 12.0, 8.0, 4.0)        # onset regions |x - XC| < half; 16.5 mm is the whole gauge
D_FULL = 0.0025                        # load step of the stored full runs (e2_calibration._full)
BIN = 0.5                              # mm, bins along x; junctions and region ends fall on bin edges
HEAD = "\n## Exploratory (post hoc)\n"
CLAMP = inspect.signature(run_tensile).parameters["clamp_len"].default  # clamp edges at CLAMP and L - CLAMP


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
    early = {a: bool(np.array(json.load(open(e2.RES / f"e2_full_goh_Middle_{a}.json"))["curve"])[:, 3][:peak_row(a)].any())
             for a in A}  # full run dissipates energy before its peak row: the recomputed state is past first onset
    for a in A:  # self-check: the recomputed states sit at the onset they are meant to show
        c = runs[f"state_full_{a}"]["state"]["crit"]
        assert abs(runs[f"state_surr_{a}"]["state"]["crit"] - 1) < 0.01 and (1 <= c < 1.03 or early[a] and c >= 1)
        assert all(runs[f"state_{m}_{a}"]["curve"][-1][4] for m in ("full", "surr"))  # final Newton solve converged
    base = refit({a: store["curves"][s.key((a, 0, s.K0, "clamped"))] for a in A})
    # self-check: the refit routine on the unrestricted curves returns the stored model, c0 and objective (E0 is not
    # compared: when FM ties M the objective does not depend on E0 above the fibre strain at the 0 and 90 deg onsets)
    assert base["model"] == s.CAL["selected"] and abs(base["c0"] / s.C0 - 1) < 0.01 and abs(base["obj"] / s.FIT["obj"] - 1) < 0.01, base
    ex["refit"] = {f"{h:g}": refit({a: runs[f"central{h:g}_{a}"]["curve"] for a in A}) for h in HALVES}
    ex["md"] = report(store["curves"], ex)
    s.OUT.write_text(json.dumps(store, default=float))
    s.MD.write_text(s.MD.read_text().split(HEAD)[0] + ex["md"])
    print(ex["md"])


def peak_row(a):
    return int(np.array(json.load(open(e2.RES / f"e2_full_goh_Middle_{a}.json"))["curve"])[:, 1].argmax())


def report(curves, ex):
    runs, A, P3 = ex["runs"], e2.ANGLES, list(s.QS)[:3]

    def cells(m, a):  # UTS, failure stretch, modulus; starred when outside the 95% CI of the measured group mean
        if not np.isfinite(m["UTS"]):
            return ["no onset"] * 3
        return [f"{m[q]:.{s.QS[q][2]}f}" + ("" if s.inci(m, a, q) else "\\*") for q in P3]

    def n_in(f):  # calibration targets (0 and 90 deg UTS and failure stretch) inside their intervals
        return sum(int(s.CI[a]["UTS"][0] <= f[f"surr_{a}"]["P"] <= s.CI[a]["UTS"][1])
                   + int(s.CI[a]["fail_stretch"][0] <= f[f"surr_{a}"]["lam"] <= s.CI[a]["fail_stretch"][1]) for a in (0, 90))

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

    full = {a: np.array(json.load(open(e2.RES / f"e2_full_goh_Middle_{a}.json"))["curve"]) for a in A}
    pk, fd = {a: peak_row(a) for a in A}, {a: int(np.argmax(full[a][:, 3] > 0)) for a in A}
    nj = [k for k, v in st.items() if v["junction"] < 3.1]   # next to a gauge-taper junction
    cl = [k for k in st if k not in nj]                       # elsewhere: at a clamp edge (asserted)
    where = {k: "in the taper" if k in nj else "at the clamp edge" for k in st}

    # the written conclusion holds only for this outcome; fail loudly if a rerun changes it
    assert all(not v["in_gauge"] and v["edge"] < 0.1 for v in st.values())
    assert all(min(abs(st[k]["x"] - CLAMP), abs(st[k]["x"] - DOGBONE["L"] + CLAMP)) < 1 for k in cl)
    assert all(f["all_inside"] and ref[h]["UTS"] < lo and not s.inci(ref[h], 45, "fail_stretch") for h, f in fit.items())
    assert u0 >= lo and n_in(s.FIT) < 4
    L = [HEAD, "**Not pre-specified.** Written by `experiments/e2_onset_location.py` after the results above were known, to "
         "follow up one observation made while running them. Read it as a lead to be tested, not as a confirmed result. "
         "It changes no result above this heading. All numbers are from elastic runs (the surrogate, or the elastic state "
         "on the mesh of the full runs). No damage simulation was run.", "",
         "### E1. Where the first onset occurs", "",
         "The stored full runs keep no element data, so the elastic state at the load step after the peak row was "
         f"recomputed on the same {e2.H_FULL} mm mesh. "
         + " ".join(f"The {a}° full run " + ("dissipates nothing before its peak row." if fd[a] > pk[a] else
                    "first dissipates energy in its peak row." if fd[a] == pk[a] else
                    f"dissipates energy from P = {full[a][fd[a], 1]:.2f} MPa, before its peak of {full[a][pk[a], 1]:.2f} MPa, "
                    "so its recomputed state shows where the elastic onset measure is largest at the peak load, not the "
                    "first damage.") for a in A)
         + f" The surrogate rows are the state at its interpolated onset ({e2.H_EL} mm mesh). The gauge "
         f"runs from x = {XJ[0]:g} to {XJ[1]:g} mm, where it joins the tapers; its centre is at {XC:g} mm and its edges "
         f"at y = ±3 mm. The clamps end at x = {CLAMP:g} and {DOGBONE['L'] - CLAMP:g} mm, inside the protocol's damage "
         f"zone ({ZONE[0]:g} to {ZONE[1]:g} mm). \"Mid-line\" is the median over the elements within 0.5 mm of the centre "
         "line and 12 mm of the gauge centre. E is the larger fibre strain of the two families.", ""]
    L += tab(["run", "angle", "onset by", "element x, y (mm)", "beyond the junction (mm)", "from the edge (mm)", "E there",
              "I1 − 3 there", "mid-line E", "mid-line I1 − 3", "element / mid-line"],
             [[{"full": "full-run mesh", "surr": "surrogate"}[m], f"{a}°", v["mode"], f"{v['x']:.1f}, {v['y']:+.2f}",
               f"{v['junction']:.1f}, {where[m, a]}", f"{v['edge']:.2f}", f"{v['E']:.3f}", f"{v['I']:.3f}", f"{v['E_line']:.3f}",
               f"{v['I_line']:.3f}", f"{ratio[m, a]:.2f}"] for (m, a), v in st.items()])
    L += [f"- In {len(nj)} of {len(st)} cases the first onset is in an element on the specimen edge, in the taper, "
          f"{min(st[k]['junction'] for k in nj):.1f} to {max(st[k]['junction'] for k in nj):.1f} mm beyond the "
          f"gauge-taper junction. The junction at the other end reaches at least "
          f"{100 * min(st[k]['other']['crit'] / st[k]['crit'] for k in nj):.1f}% of the same value."]
    L += [f"- {'Full-run mesh' if m == 'full' else 'Surrogate'}, {a}°: the largest onset measure is on the specimen edge at the "
          f"clamp edge (x = {st[m, a]['x']:.1f} mm), {st[m, a]['crit']:.2f} times the onset value; the largest value at the "
          f"other end of the specimen is {st[m, a]['other']['crit']:.2f} (x = {st[m, a]['other']['x']:.1f} mm)." for m, a in cl]
    L += [f"- The measure that governs onset at the element of the table is {ratio['full', 0]:.2f}, {ratio['full', 45]:.2f} "
          f"and {ratio['full', 90]:.2f} times its mid-line value at 0°, 45° and 90° (full-run mesh); the surrogate "
          f"gives {ratio['surr', 0]:.2f}, {ratio['surr', 45]:.2f} and {ratio['surr', 90]:.2f}.",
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
    L += [f"With E0 and c0 unchanged the 45° UTS is " + ", ".join(
          f"{fix[h][45]['UTS']:.2f} MPa" if np.isfinite(fix[h][45]["UTS"]) else "without onset up to stretch 1.75"
          for h in HALVES) + " for the four regions, and the 0° UTS is "
          f"{min(fix[h][0]['UTS'] for h in HALVES):.2f} to {max(fix[h][0]['UTS'] for h in HALVES):.2f} MPa (interval "
          f"[{s.CI[0]['UTS'][0]:.2f}, {s.CI[0]['UTS'][1]:.2f}]). These are not a valid prediction: E0 and c0 were "
          "fitted with onset allowed in the whole damage zone.", "",
          "**E0 and c0 refitted on 0° and 90° with the same onset region**, using the protocol's routine "
          "(`e2.fit_variant`: candidates F, M, FM and its selection rule). This refit exists only in this section. "
          "The same routine on the unrestricted curves returns the stored model, c0 and objective (asserted to 1%; E0 is "
          "not identified there).", ""]
    L += tab(["onset allowed in", "model", "E0", "c0", "calibration targets inside", "45°: UTS", "stretch", "modulus"],
             [["damage zone, 18 to 97 mm (as calibrated)", s.CAL["selected"], f"{s.E0:.3f}", f"{s.C0:.3f}", f"{n_in(s.FIT)} of 4"]
              + cells(cal[45], 45)]
             + [[name[h], fit[h]["model"], f"{fit[h]['E0']:.3f}", f"{fit[h]['c0']:.3f}", f"{n_in(fit[h])} of 4"] + cells(ref[h], 45)
                for h in HALVES])
    L += [f"With onset kept in the whole gauge the refitted 45° UTS is {ref[HALVES[0]]['UTS']:.2f} MPa, and "
          f"{ref[12.0]['UTS']:.2f} to {ref[4.0]['UTS']:.2f} MPa for the central regions, against {u0:.2f} MPa with onset "
          "allowed in the whole damage zone.", ""]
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
          f"1. **Where onset starts.** Next to the gauge, the governing measure is {ratio['full', 45]:.2f} times its mid-line "
          f"value at 45°, against {ratio['full', 0]:.2f} at 0° and {ratio['surr', 90]:.2f} at 90° (surrogate). "
          + ("On the full-run mesh at " + " and ".join(f"{a}°" for m, a in cl if m == "full") + " the largest value is at "
             "the clamp edge, which lies inside the protocol's damage zone with the 68 mm free length. " if cl else "")
          + "No first onset lies in the gauge section.",
          f"2. **Onset kept in the gauge.** With onset limited to the gauge or a central part of it and E0, c0 refitted "
          f"the same way, all four calibration targets are inside their intervals (objective {fit[12.0]['obj']:.2f}), "
          f"and the 45° UTS is {min(ref[h]['UTS'] for h in HALVES):.2f} to {max(ref[h]['UTS'] for h in HALVES):.2f} MPa, "
          f"below {lo:.2f} MPa; the failure stretch is {min(ref[h]['fail_stretch'] for h in HALVES):.3f} to "
          f"{max(ref[h]['fail_stretch'] for h in HALVES):.3f}, outside [{s.CI[45]['fail_stretch'][0]:.3f}, "
          f"{s.CI[45]['fail_stretch'][1]:.3f}]. With onset allowed in the whole damage zone, {n_in(s.FIT)} of the 4 "
          f"calibration targets are inside and the 45° UTS is {u0:.2f} MPa, inside its interval. In these runs the 45° UTS "
          "reaches its interval only when onset outside the gauge section is allowed.",
          "3. **Still untested:** full damage simulations with onset limited to the gauge; the misalignment sweep of "
          "section 1 with onset limited to the gauge (its values include the junction effect); how far the concentration "
          "depends on the taper shape, which `sim/mesh.py` digitised from a figure and replaced by a cosine, and on the "
          "edge elements; and where the real specimens failed, which the "
          "source does not report.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
