"""E2 secondary analyses that data/preregistration.md lists (lines 17-18, 23, 49-52) and that were never run.

Sensitivity of the held-out 45 deg prediction to (1) misalignment of the fibre bisector from the Langer
line, (2) kappa, (3) G and the grip condition, and (4) clamp-to-clamp stretch as the stretch measure.
E0 and c0 stay at the calibrated values of results/e2_calibration.json; nothing is refitted.

Items 1-3 use the calibration surrogate of e2_calibration.py (elastic dog-bone run, cut at the first
onset crossing); item 4 uses the stored full runs. No full damage simulation is run here.
Writes results/e2_sensitivity.json and results/e2_sensitivity.md.
Usage: python experiments/e2_sensitivity.py     (2 processes; finished elastic runs are cached in the JSON)
"""
import sys, io, json, contextlib
from pathlib import Path
from multiprocessing import Pool

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2_calibration as e2  # before numpy: it pins BLAS to one thread
import numpy as np

OUT, MD = e2.RES / "e2_sensitivity.json", e2.RES / "e2_sensitivity.md"
CAL = json.load(open(e2.RES / "e2_calibration.json"))["goh_Middle"]
FIT = CAL["fits"][CAL["selected"]]
E0, C0 = FIT["E0"], FIT["c0"]
K0 = e2.GOH_SKIN["kappa"]
KAPPAS = (0.1009, K0, 0.1535, 0.1675)  # 2012b: Table 1 range, value used, Table 2 fitted parallel specimen
SD = 14.0                              # deg, protocol: SD of the bisector deviations in Table 1 of 2012b
OFFSETS = list(range(-28, 29, 2))      # +/- 2 SD
DEV = (-6, 20, -7, 1, -2, -14, -2, 0, 16, -32, -1, -17)  # Table 1 of 2012b: preferred minus Langer orientation, deg
D_LAM = 0.03  # 6x the calibration load step; the elastic path does not depend on it (self-check below)
QS = dict(UTS=("UTS_MPa", "UTS_sd", 2), fail_stretch=("fail_stretch", "fail_stretch_sd", 3),
          modulus=("modulus_MPa", "modulus_sd", 1), energy=("energy_MJm3", "energy_sd", 2))
T3 = e2.table3()
CI = {a: {q: e2.ci95(T3[a, "Middle"][m], T3[a, "Middle"][s], T3[a, "Middle"]["N"]) for q, (m, s, _) in QS.items()}
      for a in e2.ANGLES}


def key(case):
    return "%d_%+d_%g_%s" % case


def cases():
    """(specimen angle, bisector offset, kappa, grips). The bisector sits at angle + offset from the load."""
    cl = "clamped"
    cs = [(a, 0, K0, cl) for a in e2.ANGLES]  # the calibration points first (self-check)
    cs += [(45, d, K0, cl) for d in OFFSETS if d]
    # 0 and 90 deg specimens are mirror-symmetric in the offset: run d > 0 only, plus one run to check that
    cs += [(a, d, K0, cl) for a in (0, 90) for d in OFFSETS if d > 0] + [(0, -28, K0, cl)]
    cs += [(45, 0, k, cl) for k in KAPPAS if k != K0]
    cs += [(a, 0, K0, "sliding") for a in e2.ANGLES]
    return cs


def path(curve):
    """Cached rows -> the curve dict that e2.onset and e2.objective take."""
    c = np.array(curve)
    return dict(lam=c[:, 0], P=c[:, 1], E=np.maximum.accumulate(c[:, 2]), I=np.maximum.accumulate(c[:, 3]))


def surrogate(curve, E0=E0, C0=C0):
    """Protocol metrics on the elastic path cut at the first onset crossing (the calibration surrogate)."""
    c, cur = np.array(curve), path(curve)
    lam, P = e2.onset(cur, E0, C0)
    if not np.isfinite(lam):
        return dict(UTS=np.nan)
    k = cur["lam"] < lam
    m = e2.metrics(np.c_[np.r_[cur["lam"][k], lam, lam], np.r_[cur["P"][k], P, 0.0]])  # load drops at onset
    m["mode"] = "fibre" if np.interp(lam, cur["lam"], cur["E"]) > E0 * (1 - 1e-6) else "inter-fibre"
    used = (c[:, 1] >= 0.5 * P) & (np.arange(len(c)) <= k.sum())  # rows that set modulus, UTS, failure stretch
    m["unconverged"] = int((c[used, 4] == 0).sum())
    m["onset_converged"] = bool(c[max(k.sum() - 1, 0):k.sum() + 1, 4].all())  # the two steps that bracket onset
    return m


def elastic_run(angle, kappa=K0, grips="clamped", d_lam=D_LAM, lam_max=1.52, p_stop=40.0, h=e2.H_EL, **kw):
    """Elastic dog-bone run -> rows [gauge stretch, P, max E, max I1-3, Newton converged], final state."""
    X, T = e2.dogbone(h, 2.0, 0)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):  # verbose output is the only place Newton failures are reported
        rows, st = e2.run_tensile(X, T, np.deg2rad(angle), dict(e2.GOH_SKIN, kappa=kappa), None, grips=grips,
                                  d_lam=d_lam, lam_max=lam_max, p_stop=p_stop, verbose=True, **kw)
    bad = {l.split("u=")[1] for l in buf.getvalue().splitlines() if l.startswith("newton not converged")}
    curve = [[round(r[q], 6) for q in ("lam_gauge", "P", "Emax", "I1m3max")] + [int("%.3f" % r["u"] not in bad)]
             for r in rows]  # 6 decimals, as in the calibration's elastic CSVs
    return curve, dict(st, X=X, T=T)


def _elastic(case):
    ang, off, kappa, grips = case
    for lam_max, p_stop in ((1.52, 40.0), (1.75, 120.0)):  # stop soon after onset; go on only if there is none
        curve, _ = elastic_run(ang + off, kappa, grips, lam_max=lam_max, p_stop=p_stop)
        if np.isfinite(surrogate(curve)["UTS"]):
            break
    return key(case), curve


def main():
    store = json.load(open(OUT)) if OUT.exists() else {}
    curves = store.setdefault("curves", {})
    with Pool(2) as pool:  # at most 2 cores
        for batch in (cases()[:3], cases()[3:]):
            for k, curve in pool.imap_unordered(_elastic, [c for c in batch if key(c) not in curves]):
                curves[k] = curve
                OUT.write_text(json.dumps(store, default=float))  # cache: a rerun only does what is missing
                print("done", k, flush=True)
            for a in e2.ANGLES:  # self-check: this code path reproduces the stored calibration surrogate
                s, ref = surrogate(curves[key((a, 0, K0, "clamped"))]), FIT[f"surr_{a}"]
                assert abs(s["UTS"] / ref["P"] - 1) < 2e-3 and abs(s["fail_stretch"] - ref["lam"]) < 5e-4, (a, s, ref)
    report(curves, store.get("exploratory"))


def inci(m, a, q):
    return CI[a][q][0] <= m[q] <= CI[a][q][1]


def report(curves, post=None):
    """post: the exploratory block that e2_onset_location.py stores in the JSON; kept as it is."""
    def S(a, d=0, kappa=K0, grips="clamped"):
        return surrogate(curves[key((a, d if a == 45 else abs(d), kappa, grips))])

    def cell(m, a, q):  # value, starred when outside the 95% CI of the measured group mean
        return f"{m[q]:.{QS[q][2]}f}" + ("" if inci(m, a, q) else "\\*")

    def tab(head, rows):
        return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]

    def rng(a, q):
        return "[%.*f, %.*f]" % (QS[q][2], CI[a][q][0], QS[q][2], CI[a][q][1])

    def held(a, q):  # largest |offset| up to which a calibration target stays inside its interval
        return max(d for d in OFFSETS if d >= 0 and all(inci(S(a, e), a, q) for e in range(0, d + 1, 2)))

    A, P3 = e2.ANGLES, list(QS)[:3]
    full = {a: np.array(json.load(open(e2.RES / f"e2_full_goh_Middle_{a}.json"))["curve"]) for a in A}
    fg = {a: e2.metrics(full[a][:, :2]) for a in A}       # gauge stretch (primary)
    fc = {a: e2.metrics(full[a][:, [2, 1]]) for a in A}   # clamp-to-clamp stretch (secondary)
    pk = {a: int(full[a][:, 1].argmax()) for a in A}
    w = np.exp(-0.5 * (np.array(OFFSETS) / SD) ** 2)
    w /= w.sum()
    wmean = {a: {q: float(w @ [S(a, d)[q] for d in OFFSETS]) for q in P3} for a in A}
    lo, hi = CI[45]["UTS"]
    u45 = {d: S(45, d)["UTS"] for d in OFFSETS}
    inside = [d for d in OFFSETS if lo <= u45[d] <= hi]
    top, low = max(u45, key=u45.get), min(u45, key=u45.get)
    kap = {k: S(45, kappa=k) for k in KAPPAS}
    sl = {a: S(a, grips="sliding") for a in A}
    mir = {d: surrogate(curves[key((0, d, K0, "clamped"))]) for d in (-28, 28)}
    hold = {f"{a}_{q}": held(a, q) for a in (0, 90) for q in P3[:2]}  # the four calibration targets
    err = {a: {q: S(a)[q] / fg[a][q] - 1 for q in P3} for a in A}
    cal_err = max(abs(S(a)["UTS"] / FIT[f"surr_{a}"]["P"] - 1) for a in A)
    best = max(list(u45.values()) + [m["UTS"] for m in kap.values()] + [sl[45]["UTS"]])
    n_bad = sum(r[4] == 0 for c in curves.values() for r in c)
    bad_used = [k for k, c in curves.items() if surrogate(c)["unconverged"]]
    fs_in = [d for d in OFFSETS if inci(S(45, d), 45, "fail_stretch")]
    mod_out = [d for d in OFFSETS if not inci(S(45, d), 45, "modulus")]
    need = max(d for d in OFFSETS if d >= 0 and S(0, d)["UTS"] >= lo)  # bisector-to-load angle that reaches the interval
    res = dict(
        fixed=dict(model=CAL["selected"], E0=E0, c0=C0, kappa=K0, G=e2.G_REF, d_lam=D_LAM, h=e2.H_EL),
        source=dict(surrogate="sections 1-3 (elastic dog-bone run cut at first onset)", full="section 4 (stored runs)",
                    new_full_runs=0),
        ci95={a: CI[a] for a in A},
        surrogate_vs_full={a: dict(surrogate=S(a), full=fg[a], rel_err=err[a]) for a in A},
        misalignment=dict(sd_deg=SD, sd_table1_deg=float(np.std(DEV, ddof=1)), offsets_deg=OFFSETS,
                          surrogate={a: [S(a, d) for d in OFFSETS] for a in A}, offsets_45_UTS_inside_CI=inside,
                          offsets_45_fail_stretch_inside_CI=fs_in, bisector_to_load_deg_needed_for_45_UTS=need,
                          mean_over_offsets=wmean, calibration_targets_inside_up_to_deg=hold, mirror_check_0deg=mir),
        kappa_45deg=kap, grips=dict(clamped={a: S(a) for a in A}, sliding=sl),
        G=dict(full_runs_done=False, surrogate_45deg_any_G=S(45),
               stored_full_G2={a: dict(P_peak=full[a][pk[a], 1], dissipated_at_peak=full[a][pk[a], 3],
                                       P_next_step=full[a][pk[a] + 1, 1]) for a in A}),
        clamp_to_clamp_full={a: dict(gauge=fg[a], clamp=fc[a]) for a in A},
        newton=dict(unconverged_steps=n_bad, cases_with_unconverged_step_in_modulus_range=bad_used),
        conclusion=dict(any_variation_inside_45_UTS_CI=bool(inside or lo <= best <= hi), largest_45_UTS=best,
                        verdict="weakens"),
        curves=curves, **({"exploratory": post} if post else {}))
    OUT.write_text(json.dumps(res, default=float))  # dumps first: a failed dump must not truncate the cache

    # the written verdict below holds only for this outcome; fail loudly if a rerun changes it
    assert not inside and best < lo and u45[top] == best and wmean[45]["UTS"] < u45[0] and u45[-4] > u45[0]
    assert all(surrogate(c)["onset_converged"] for c in curves.values())  # no UTS or failure stretch from a failed solve
    assert all(S(a, d)["mode"] == "fibre" for a in (0, 45) for d in OFFSETS)
    m45, f45 = S(45), fg[45]
    L = ["# E2 secondary analyses: sensitivity of the held-out 45° prediction", "",
         "Written by `experiments/e2_sensitivity.py`. These are the secondary analyses listed in "
         "`data/preregistration.md` (lines 17-18, 23, 49-52). They were pre-specified but had not been run. "
         f"The calibrated values (model {CAL['selected']}, E0 = {E0:.3f}, c0 = {C0:.3f}) are fixed; nothing is refitted.", "",
         "**Where each number comes from**", "",
         "- *Surrogate* (sections 1 to 3): the calibration surrogate of `e2_calibration.py`. It is an elastic "
         f"dog-bone run ({e2.H_EL} mm mesh) cut at the first load at which E_i ≥ E0 or I1 − 3 ≥ c0 anywhere in the "
         "damage zone. UTS is the load at that point, failure stretch the gauge stretch there.",
         "- *Full* (section 4 and the check below): the stored full damage simulations "
         f"`results/e2_full_goh_Middle_*.json` ({e2.H_FULL} mm mesh, G = {e2.G_REF:g} N/mm, clamped grips).",
         "- No new full damage simulation was run (see \"Not run\").",
         "- A value followed by \\* lies outside the 95% CI of the measured group mean (Middle back, N = 9).", "",
         "## Check: surrogate against the stored full runs", ""]
    L += tab(["angle", "UTS, MPa: surrogate / full", "failure stretch: surrogate / full", "modulus, MPa: surrogate / full"],
             [[f"{a}°"] + [f"{S(a)[q]:.{QS[q][2]}f} / {fg[a][q]:.{QS[q][2]}f} ({100 * err[a][q]:+.1f}%)" for q in P3] for a in A])
    L += [f"The surrogate is high by {100 * max(e['UTS'] for e in err.values()):.1f}% in UTS at worst (45°). Its mesh is "
          f"coarser than that of the full runs, and its load step is six times the calibration step. With that step it "
          f"reproduces the stored calibration values (`results/e2_calibration.json`) to {100 * cal_err:.2f}% in UTS; "
          "the script asserts this.", "",
          "## 1. Misalignment of the fibre bisector from the Langer line (surrogate)", "",
          "The bisector is turned by an offset δ from the Langer line. In the 45° specimen it then lies at 45° + δ "
          "from the load, and the two families at 4° + δ and 86° + δ. Negative δ turns the bisector towards the load. "
          f"The range is ±28°, two standard deviations (protocol: {SD:g}°; recomputed from Table 1 of the source: "
          f"{np.std(DEV, ddof=1):.1f}°). The 0° and 90° columns use the same offsets with E0 and c0 fixed.", ""]
    L += tab(["δ (°)", "families to load (°)", "45°: UTS", "45°: stretch", "45°: modulus", "0°: UTS", "0°: stretch",
              "0°: modulus", "90°: UTS", "90°: stretch", "90°: modulus"],
             [[f"{d:+d}", f"{4 + d}, {86 + d}"] + [cell(S(a, d), a, q) for a in (45, 0, 90) for q in P3] for d in OFFSETS]
             + [["mean", "δ ~ N(0, 14°)"] + [cell(wmean[a], a, q) for a in (45, 0, 90) for q in P3]])
    L += [f"- **45° UTS inside {rng(45, 'UTS')} MPa: for no offset.** The largest value is {u45[top]:.2f} MPa at "
          f"δ = {top:+d}°, {lo - u45[top]:.2f} MPa below the lower bound. The smallest is {u45[low]:.2f} MPa at δ = {low:+d}°.",
          f"- With one family exactly on the load axis (δ = −4°) the UTS is {u45[-4]:.2f} MPa. This is a local maximum, "
          f"higher than the {u45[0]:.2f} MPa at zero offset.",
          f"- The same runs show what would be needed. The UTS exceeds {lo:.2f} MPa only when the bisector is within "
          f"{need}° of the load (0° columns: {S(0, need)['UTS']:.2f} MPa at {need}°, {S(0, need + 2)['UTS']:.2f} MPa at "
          f"{need + 2}°). For a 45° specimen that is an offset of −{45 - need}° or beyond, "
          f"{(45 - need) / SD:.1f} standard deviations. Towards 90° it never does ({S(90)['UTS']:.2f} MPa at most).",
          f"- 45° failure stretch inside {rng(45, 'fail_stretch')}: only at δ = "
          + ", ".join(f"{d:+d}° ({S(45, d)['fail_stretch']:.3f})" for d in fs_in) + ", where the UTS is outside. "
          f"45° modulus outside {rng(45, 'modulus')} MPa at δ = " + ", ".join(f"{d:+d}°" for d in mod_out) + ".",
          f"- Mean over the offsets (normal, SD {SD:g}°, cut at ±28°): 45° UTS {wmean[45]['UTS']:.2f} MPa, lower than at "
          f"zero offset; 0° UTS {wmean[0]['UTS']:.2f} MPa (interval {rng(0, 'UTS')}); 90° UTS {wmean[90]['UTS']:.2f} MPa "
          f"(interval {rng(90, 'UTS')}).",
          f"- Calibration specimens: the 0° UTS falls from {S(0)['UTS']:.2f} to {S(0, 10)['UTS']:.2f} MPa at ±10° and "
          f"{S(0, 28)['UTS']:.2f} MPa at ±28°. Each target stays inside its interval up to: 0° UTS ±{hold['0_UTS']}°, "
          f"0° failure stretch ±{hold['0_fail_stretch']}°, 90° UTS ±{hold['90_UTS']}°, 90° failure stretch "
          f"±{hold['90_fail_stretch']}°. All four hold only for |δ| ≤ {min(hold.values())}°.",
          f"- Onset is by fibre rupture in every 45° and 0° case. At 90° it is inter-fibre for |δ| ≤ "
          f"{max(d for d in OFFSETS if S(90, d)['mode'] == 'inter-fibre')}° and fibre rupture beyond.",
          "- The 0° and 90° specimens are mirror-symmetric in δ, so they were run for δ ≥ 0 only. One run at δ = −28° "
          f"(0° specimen) checks this on the unsymmetric mesh: UTS {mir[-28]['UTS']:.2f} against {mir[28]['UTS']:.2f} MPa "
          f"({100 * (mir[-28]['UTS'] / mir[28]['UTS'] - 1):+.1f}%), failure stretch {mir[-28]['fail_stretch']:.3f} against "
          f"{mir[28]['fail_stretch']:.3f}. Read off-axis UTS values as good to about 5%.",
          f"- The Newton solver missed its tolerance in {n_bad} load steps over the {len(curves)} runs, all early in the "
          "loading. None is next to an onset, so no UTS or failure stretch depends on one (asserted). One such step "
          f"lies in the range that sets a modulus (above half the UTS), in run {', '.join(bad_used)} "
          "(angle_offset_κ_grips); the stored curve is smooth through it.", "",
          "## 2. κ at 45° (surrogate)", ""]
    L += tab(["κ", "source", "UTS", "failure stretch", "modulus", "onset"],
             [[f"{k:.4f}", n] + [cell(kap[k], 45, q) for q in P3] + [kap[k]["mode"]] for k, n in
              zip(KAPPAS, ("lowest in Table 1", "used (mean of Table 1)", "fitted parallel specimen (Table 2)", "highest in Table 1"))])
    L += [f"UTS moves from {kap[KAPPAS[0]]['UTS']:.2f} to {kap[KAPPAS[-1]]['UTS']:.2f} MPa over the measured range of κ. "
          f"None of the values is inside {rng(45, 'UTS')} MPa.", "",
          "## 3. G = 1 and 4 N/mm, and sliding grips", "",
          "The protocol defines these as full dog-bone simulations (`full_extra` in `e2_calibration.py`). They were "
          "**not run**. The first 6 load steps of the 45° full configuration took 93 s on one core with the other jobs "
          "running (15 s per step, every Newton solve at its 40-iteration cap). The stored 45° run has "
          f"{len(full[45])} steps, which gives 20 to 30 minutes, at or above the 20-minute limit set for this task. "
          f"The 0° and 90° runs have {len(full[0])} and {len(full[90])} steps. Surrogate-based estimates:", "",
          f"- **G.** G does not enter the surrogate, so its estimate is {m45['UTS']:.2f} MPa for any G (full run at "
          f"G = 2: {f45['UTS']:.2f} MPa). In the stored full runs the dissipated energy at the peak step is "
          f"{max(full[a][pk[a], 3] for a in A):g} at all three angles, and the load one step later is below "
          f"{max(abs(full[a][pk[a] + 1, 1]) for a in A):.0e} MPa. The peak precedes any softening. G = 1 N/mm follows the "
          "same path up to the first onset and softens faster, so the UTS is expected to be unchanged. G = 4 N/mm can "
          "raise the UTS only if the specimen carries more load after the first onset. That was not measured.",
          "- **Sliding grips.** The surrogate was run with sliding grips (elastic run, same onset rule):", ""]
    L += tab(["angle", "clamped: UTS", "stretch", "modulus", "sliding: UTS", "stretch", "modulus", "onset (sliding)"],
             [[f"{a}°"] + [cell(m, a, q) for m in (S(a), sl[a]) for q in P3] + [sl[a]["mode"]] for a in A])
    L += [f"Sliding grips change the 45° UTS from {m45['UTS']:.2f} to {sl[45]['UTS']:.2f} MPa. The grips act on the "
          "elastic field, which the surrogate resolves. What is missing is the softening after onset.", ""]
    L += ["## 4. Clamp-to-clamp stretch (full, stored curves)", "",
          "The same stored curves, with the stretch taken clamp to clamp (free length 85 mm) instead of over the 33 mm "
          "gauge. UTS does not depend on the stretch measure.", ""]
    L += tab(["angle", "UTS", "failure stretch: gauge", "clamp", "measured interval", "modulus: gauge", "clamp",
              "measured interval", "strain energy: gauge", "clamp", "measured interval"],
             [[f"{a}°", cell(fg[a], a, "UTS")] + [x for q in ("fail_stretch", "modulus", "energy")
                                                 for x in (cell(fg[a], a, q), cell(fc[a], a, q), rng(a, q))] for a in A])
    L += [f"Clamp to clamp, the 45° failure stretch is {fc[45]['fail_stretch']:.3f} (gauge: {fg[45]['fail_stretch']:.3f}), "
          f"further below {rng(45, 'fail_stretch')}. The calibrated 0° and 90° failure stretches "
          f"({fc[0]['fail_stretch']:.3f} and {fc[90]['fail_stretch']:.3f}) also leave their intervals, because the "
          "calibration was done on gauge stretch. The source took stretch from the cross-head displacement divided by "
          "\"the initial length\" of the specimen (`arXiv:1302.3022 (pdftotext -layout text)`, lines 206-207 and 256-257). It does "
          "not say whether that is the gauge or the clamp-to-clamp length. The protocol's alternative definition, "
          "stretch at UTS, gives the same values as the failure stretch in the stored runs (largest difference "
          f"{max(abs(fg[a]['stretch_at_UTS'] - fg[a]['fail_stretch']) for a in A):.4f}).", "",
          "## 5. Conclusion", "",
          f"1. **No pre-specified variation brings the 45° prediction inside its interval.** UTS must reach "
          f"{lo:.2f} MPa. Bisector offsets within ±28° give {u45[low]:.2f} to {u45[top]:.2f} MPa. κ over its measured "
          f"range gives {kap[KAPPAS[0]]['UTS']:.2f} to {kap[KAPPAS[-1]]['UTS']:.2f} MPa. Sliding grips give "
          f"{sl[45]['UTS']:.2f} MPa. G does not enter the surrogate, and no full run at G = 1 or 4 N/mm was made. "
          f"The best case is {best:.2f} MPa (δ = {top:+d}°), {lo - best:.2f} MPa short. The surrogate error "
          f"({100 * err[45]['UTS']:.0f}%) and the mesh effect ({100 * abs(mir[-28]['UTS'] / mir[28]['UTS'] - 1):.0f}%) "
          "are small against this gap. Clamp-to-clamp stretch does not change the UTS and moves the failure stretch "
          "further from its interval.",
          "2. **The result weakens the statement that the failure is caused by the published fibre structure.** "
          "The argument for it is that the fixed half-angle about the Langer line puts one family 4° from the load. "
          f"Turning the structure anywhere within two standard deviations of the measured misalignment keeps the UTS "
          f"at or below {u45[top]:.2f} MPa, and averaging over the misalignment lowers the prediction "
          f"({wmean[45]['UTS']:.2f} against {u45[0]:.2f} MPa). The interval is reached only with the bisector within "
          f"{need}° of the load, an offset of {(45 - need) / SD:.1f} standard deviations. The configuration named in "
          f"that argument is not the weak one either: with a family exactly on the load axis the UTS is {u45[-4]:.2f} MPa, "
          f"and the minimum of {u45[low]:.2f} MPa is at δ = {low:+d}°, with the families at {4 + low}° and {86 + low}°.",
          f"3. **The same misalignment undoes the calibration.** With E0 and c0 fixed, the four calibration targets "
          f"stay inside their intervals only for |δ| ≤ {min(hold.values())}°, and the 0° UTS drops to "
          f"{S(0, 28)['UTS']:.2f} MPa at ±28°. The model gives {u45[low]:.2f} to {u45[top]:.2f} MPa whenever the "
          f"bisector is 17° to 73° from the load, against {S(0)['UTS']:.2f} MPa at 0°. The measurements show no such "
          f"drop: the 45° mean is {T3[45, 'Middle']['UTS_MPa']:.2f} MPa and the 0° mean {T3[0, 'Middle']['UTS_MPa']:.2f} MPa.", "",
          "Still untested: a half-angle other than 41° or two unequal families (not in the protocol), offset and κ "
          "varied together, and full damage simulations of any case in sections 1 to 3."
          + (" A post hoc follow-up on where the first onset occurs is at the end of this file, under \"Exploratory "
             "(post hoc)\"." if post else ""), "",
          "## Not run", "",
          "- Full damage simulations at G = 1 and 4 N/mm and with sliding grips (section 3 gives the reason and the "
          "surrogate-based estimates).",
          "- G = 20 N/mm, added to the protocol as a sensitivity value on 2 December 2026, for the same reason.",
          "- The Bottom-back refit (protocol line 50) was already run and is in `results/e2_report.json`; it is not "
          "repeated here.", ""]
    open(MD, "w").write("\n".join(L) + (post["md"] if post else ""))
    print("\n".join(L))


if __name__ == "__main__":
    main()
