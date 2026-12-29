"""E2: sensitivity of the predicted 45 deg response to (1) misalignment of the fibre bisector from the Langer line,
(2) kappa, (3) the grip condition, and (4) clamp-to-clamp stretch as the stretch measure.
E0 and c0 stay at the calibrated values of results/e2_calibration.json; nothing is refitted.

Items 1-3 use the calibration surrogate of e2_calibration.py (elastic dog-bone run, cut at the first
onset crossing); item 4 uses the stored full runs. No full damage simulation is run here.
Writes results/e2_sensitivity.json and prints the tables.
Usage: python experiments/e2_sensitivity.py     (2 processes; finished elastic runs are cached in the JSON)
"""
import sys, io, json, contextlib
from pathlib import Path
from multiprocessing import Pool

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2_calibration as e2  # before numpy: it pins BLAS to one thread
import numpy as np
from scipy.optimize import brentq

OUT = e2.RES / "e2_sensitivity.json"
CAL = json.load(open(e2.RES / "e2_calibration.json"))["goh_Middle"]
FIT = CAL["fits"][CAL["selected"]]
E0, C0 = FIT["E0"], FIT["c0"]
K0 = e2.GOH_SKIN["kappa"]
KAPPAS = (0.1009, K0, 0.1535, 0.1675)  # arXiv:1203.4733: Table 1 range, value used, Table 2 fitted parallel specimen
SD = 14.0                              # deg: SD of the bisector deviations in Table 1 of arXiv:1203.4733
OFFSETS = list(range(-28, 29, 2))      # +/- 2 SD
DEV = (-6, 20, -7, 1, -2, -14, -2, 0, 16, -32, -1, -17)  # Table 1 of arXiv:1203.4733: preferred minus Langer orientation, deg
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
    """Metrics of the elastic path cut at the first onset crossing (the calibration surrogate)."""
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
    report(curves, store.get("onset_location"))


def inci(m, a, q):
    return CI[a][q][0] <= m[q] <= CI[a][q][1]


def report(curves, location=None):
    """location: what e2_onset_location.py stores in the JSON; kept as it is."""
    def S(a, d=0, kappa=K0, grips="clamped"):
        return surrogate(curves[key((a, d if a == 45 else abs(d), kappa, grips))])

    def cell(m, a, q):  # value, starred when outside the 95% CI of the measured group mean
        return f"{m[q]:.{QS[q][2]}f}" + ("" if inci(m, a, q) else "\\*")

    def tab(head, rows):
        return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]

    def rng(a, q):
        return "[%.*f, %.*f]" % (QS[q][2], CI[a][q][0], QS[q][2], CI[a][q][1])

    def held(a, q):  # largest |offset| up to which a calibration target stays inside its interval (nan: not even at 0)
        return max((d for d in OFFSETS if d >= 0 and all(inci(S(a, e), a, q) for e in range(0, d + 1, 2))), default=np.nan)

    A, P3 = e2.ANGLES, list(QS)[:3]
    full = {a: np.array(json.load(open(e2.RES / f"e2_full_goh_Middle_{a}.json"))["curve"]) for a in A}
    fg = {a: e2.metrics(full[a][:, :2]) for a in A}       # gauge stretch
    fc = {a: e2.metrics(full[a][:, [2, 1]]) for a in A}   # clamp-to-clamp stretch
    pk = {a: int(full[a][:, 1].argmax()) for a in A}
    w = np.exp(-0.5 * (np.array(OFFSETS) / SD) ** 2)
    w /= w.sum()
    wmean = {a: {q: float(w @ [S(a, d)[q] for d in OFFSETS]) for q in P3} for a in A}
    lo, hi = CI[45]["UTS"]
    u45 = {d: S(45, d)["UTS"] for d in OFFSETS}
    inside = [d for d in OFFSETS if lo <= u45[d] <= hi]
    kap = {k: S(45, kappa=k) for k in KAPPAS}
    sl = {a: S(a, grips="sliding") for a in A}
    mir = {d: surrogate(curves[key((0, d, K0, "clamped"))]) for d in (-28, 28)}
    hold = {f"{a}_{q}": held(a, q) for a in (0, 90) for q in P3[:2]}  # the four calibration targets
    err = {a: {q: S(a)[q] / fg[a][q] - 1 for q in P3} for a in A}
    best = max(list(u45.values()) + [m["UTS"] for m in kap.values()] + [sl[45]["UTS"]])
    n_bad = sum(r[4] == 0 for c in curves.values() for r in c)
    bad_used = [k for k, c in curves.items() if surrogate(c)["unconverged"]]
    fs_in = [d for d in OFFSETS if inci(S(45, d), 45, "fail_stretch")]
    need = max((d for d in OFFSETS if d >= 0 and S(0, d)["UTS"] >= lo), default=np.nan)  # bisector-to-load angle that reaches the interval (capped by the sweep)
    fd = {a: int(np.argmax(full[a][:, 3] > 0)) for a in A}  # first row of each full run with dissipated energy
    # FM tying M: if the fibre route does not govern at the 0 and 90 deg onsets, every E0 above the largest fibre
    # strain there gives the same calibration objective; the 45 deg surrogate UTS across that range
    ec = {a: e2.load_elastic("goh", a) for a in A}
    e0_min = max(float(np.interp(e2.onset(ec[a], np.inf, C0)[0], ec[a]["lam"], ec[a]["E"])) for a in (0, 90))
    u_e0 = lambda e: e2.onset(ec[45], e, C0)[1]
    flat = None if e0_min > E0 else dict(
        E0_min=e0_min, UTS45_at_E0_min=u_e0(e0_min), UTS45_at_fit=u_e0(E0), UTS45_M=u_e0(np.inf),
        E0_UTS45_leaves_CI=brentq(lambda e: u_e0(e) - hi, e0_min, 2.0) if u_e0(e0_min) < hi < u_e0(2.0) else np.nan)
    res = dict(
        fixed=dict(model=CAL["selected"], E0=E0, c0=C0, kappa=K0, G=e2.G_REF, d_lam=D_LAM, h=e2.H_EL),
        source=dict(surrogate="elastic dog-bone run cut at first onset", full="stored runs (clamp_to_clamp_full)"),
        ci95={a: CI[a] for a in A},
        surrogate_vs_full={a: dict(surrogate=S(a), full=fg[a], rel_err=err[a]) for a in A},
        misalignment=dict(sd_deg=SD, sd_table1_deg=float(np.std(DEV, ddof=1)), offsets_deg=OFFSETS,
                          surrogate={a: [S(a, d) for d in OFFSETS] for a in A}, offsets_45_UTS_inside_CI=inside,
                          offsets_45_fail_stretch_inside_CI=fs_in, bisector_to_load_deg_needed_for_45_UTS=need,
                          mean_over_offsets=wmean, calibration_targets_inside_up_to_deg=hold, mirror_check_0deg=mir),
        kappa_45deg=kap, grips=dict(clamped={a: S(a) for a in A}, sliding=sl),
        G=dict(full_runs_done=False, surrogate_45deg_any_G=S(45),
               stored_full_G2={a: dict(P_peak=full[a][pk[a], 1], dissipated_at_peak=full[a][pk[a], 3],
                                       P_next_step=full[a][pk[a] + 1, 1], first_dissipation_row=fd[a], peak_row=pk[a],
                                       P_first_dissipation=full[a][fd[a], 1], lam_first_dissipation=full[a][fd[a], 0]) for a in A}),
        clamp_to_clamp_full={a: dict(gauge=fg[a], clamp=fc[a]) for a in A},
        newton=dict(unconverged_steps=n_bad, cases_with_unconverged_step_in_modulus_range=bad_used),
        calibration_flat_E0=flat,
        any_variation_inside_45_UTS_CI=bool(inside or lo <= best <= hi), largest_45_UTS=best,
        curves=curves, **({"onset_location": location} if location else {}))
    OUT.write_text(json.dumps(res, default=float))  # dumps first: a failed dump must not truncate the cache

    assert all(surrogate(c)["onset_converged"] for c in curves.values())  # no UTS or failure stretch from a failed solve
    P3_ = ["UTS (MPa)", "failure stretch", "modulus (MPa)"]
    L = [f"# E2 sensitivity: model {CAL['selected']}, E0 = {E0:.3f}, c0 = {C0:.3f}; \\* outside the 95% CI of the measured mean", "",
         "## Surrogate / stored full run", ""]
    L += tab(["angle"] + P3_, [[f"{a}°"] + [f"{S(a)[q]:.{QS[q][2]}f} / {fg[a][q]:.{QS[q][2]}f} ({100 * err[a][q]:+.1f}%)" for q in P3] for a in A])
    L += ["## Offset of the bisector from the Langer line (surrogate)", ""]
    L += tab(["offset"] + [f"{a}°: {q}" for a in (45, 0, 90) for q in P3_],
             [[f"{d:+d}°"] + [cell(S(a, d), a, q) for a in (45, 0, 90) for q in P3] for d in OFFSETS]
             + [[f"mean, SD {SD:g}°"] + [cell(wmean[a], a, q) for a in (45, 0, 90) for q in P3]])
    L += ["## kappa at 45° (surrogate)", ""]
    L += tab(["kappa"] + P3_ + ["onset"], [[f"{k:.4f}"] + [cell(kap[k], 45, q) for q in P3] + [kap[k]["mode"]] for k in KAPPAS])
    L += ["## Clamped and sliding grips (surrogate)", ""]
    L += tab(["angle"] + [f"{g}: {q}" for g in ("clamped", "sliding") for q in P3_], [[f"{a}°"] + [cell(m, a, q) for m in (S(a), sl[a]) for q in P3] for a in A])
    L += ["## Gauge and clamp-to-clamp stretch (stored full runs)", ""]
    L += tab(["angle"] + [f"{n}: {q}" for q in ("failure stretch", "modulus (MPa)", "strain energy (MJ/m³)") for n in ("gauge", "clamp", "measured")],
             [[f"{a}°"] + [x for q in ("fail_stretch", "modulus", "energy") for x in (cell(fg[a], a, q), cell(fc[a], a, q), rng(a, q))] for a in A])
    L += [f"Load steps in which Newton missed its tolerance: {n_bad} in {len(curves)} runs, none next to an onset."]
    print("\n".join(L))


if __name__ == "__main__":
    main()
