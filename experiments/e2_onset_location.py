"""E2: where the first onset occurs in the dog-bone runs, and what the surrogate predicts if onset is only allowed in a
central part of the gauge (E0 and c0 unchanged, or refitted to the 0 and 90 deg specimens with the same onset region).

Elastic runs only. Stores its runs under "onset_location" in results/e2_sensitivity.json and prints the tables.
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
ZONE = (DOGBONE["grip"], DOGBONE["L"] - DOGBONE["grip"])  # damage zone of e2_calibration.py, 18 to 97 mm
XJ = np.array([ZONE[0] + DOGBONE["taper"], ZONE[1] - DOGBONE["taper"]])  # gauge-taper junctions, 41 and 74 mm
XC = XJ.mean()                         # gauge centre, 57.5 mm
HALVES = (16.5, 12.0, 8.0, 4.0)        # onset regions |x - XC| < half; 16.5 mm is the whole gauge
D_FULL = 0.0025                        # load step of the stored full runs (e2_calibration._full)
BIN = 0.5                              # mm, bins along x; junctions and region ends fall on bin edges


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
    """The calibration routine (e2.fit_variant: candidates F, M, FM and its selection rule), run on the given
    {angle: rows} instead of the stored elastic CSVs."""
    e2.load_elastic = lambda var, a: s.path(cur[a])
    f = e2.fit_variant("goh", "Middle")
    return dict(model=f["selected"], **f["fits"][f["selected"]])


def main():
    store = json.load(open(s.OUT))
    ex = store.setdefault("onset_location", {})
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
    text = report(store["curves"], ex)   # fills ex["summary"]
    s.OUT.write_text(json.dumps(store, default=float))
    print(text)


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
    ex["summary"] = dict(onset_element={f"{m}_{a}": {q: v for q, v in st[m, a].items() if q != "profile"} for m, a in st},
                         element_over_midline={f"{m}_{a}": r for (m, a), r in ratio.items()},
                         E0_c0_unchanged={f"{h:g}": fix[h] for h in HALVES}, refit_45deg={f"{h:g}": ref[h] for h in HALVES})

    L = ["# E2: element at which the onset measure is largest", "",
         f"Gauge from x = {XJ[0]:g} to {XJ[1]:g} mm, edges at y = ±3 mm. full: the mesh of the stored full runs, one load step after "
         "the peak; surr: the surrogate at its onset. ratio: governing measure at the element over its value on the mid-line of the gauge.", ""]
    L += tab(["run", "angle", "onset by", "x, y (mm)", "from the gauge end (mm)", "from the edge (mm)", "E", "I1 - 3", "over onset", "ratio"],
             [[m, f"{a}°", v["mode"], f"{v['x']:.1f}, {v['y']:+.2f}", f"{v['junction']:.1f}", f"{v['edge']:.2f}", f"{v['E']:.3f}", f"{v['I']:.3f}",
               f"{v['crit']:.2f}", f"{ratio[m, a]:.2f}"] for (m, a), v in st.items()])
    L += ["## Largest onset measure over the width at first onset, by distance from the gauge centre (surrogate)", ""]
    L += tab(["angle", "mid-line"] + [f"±{h:g} mm" for h in HALVES[::-1]] + ["taper, first 3 mm"],
             [[f"{a}°", f"{st['surr', a]['crit_line']:.2f}"] + [f"{band(a, 0, h):.2f}" for h in HALVES[::-1]]
              + [f"{band(a, HALVES[0], HALVES[0] + 3):.2f}"] for a in A])
    L += [f"## Onset allowed only in a central part of the gauge, E0 = {s.E0:.3f} and c0 = {s.C0:.3f} unchanged (surrogate)", ""]
    L += tab(["onset allowed in"] + [f"{a}°: {q}" for a in A for q in ("UTS", "stretch", "modulus")],
             [["damage zone"] + [c for a in A for c in cells(cal[a], a)]]
             + [[f"±{h:g} mm"] + [c for a in A for c in cells(fix[h][a], a)] for h in HALVES])
    L += ["## The same with E0 and c0 refitted to 0° and 90° (surrogate)", ""]
    L += tab(["onset allowed in", "model", "E0", "c0", "targets inside", "45°: UTS", "stretch", "modulus"],
             [["damage zone", s.CAL["selected"], f"{s.E0:.3f}", f"{s.C0:.3f}", f"{n_in(s.FIT)} of 4"] + cells(cal[45], 45)]
             + [[f"±{h:g} mm", fit[h]["model"], f"{fit[h]['E0']:.3f}", f"{fit[h]['c0']:.3f}", f"{n_in(fit[h])} of 4"] + cells(ref[h], 45)
                for h in HALVES])
    return "\n".join(L)


if __name__ == "__main__":
    main()
