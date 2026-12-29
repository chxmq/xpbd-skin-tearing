"""E2: onset parameters fitted to the Middle 0 and 90 deg specimens; the 45 deg specimens, not used in the fit, are predicted.

Stages (each caches to results/):
  elastic   - elastic dog-bone runs per model variant x angle (onset surrogate input)
  calibrate - fit candidate failure models F, M, FM on the surrogate; apply the selection rule
  full      - full damage simulations at the calibrated parameters
  report    - metrics against the data with 95% CIs and standardised errors
  full_bc   - check: goh Middle full runs with damage also disabled within BC_MARGIN mm beyond each clamp
              edge; writes results/e2_bc_check/
  full_extra - full, and goh Middle also at G = 1 and 4 N/mm and with sliding grips (these extra runs are not in the repository)
Usage: python experiments/e2_calibration.py elastic calibrate full report
"""
import os, sys, json, csv, time, inspect
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one BLAS thread per worker process (avoids oversubscription)
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.optimize import minimize_scalar, minimize
from scipy.stats import t as tdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim.material import GOH_SKIN
from sim.mesh import dogbone, DOGBONE
from sim.damage import DamageParams
from sim.tensile import run_tensile

RES = ROOT / "results"
RES.mkdir(exist_ok=True)
VARIANTS = {"goh": dict(GOH_SKIN), "gamma0": dict(GOH_SKIN, gamma=0.0), "iso": dict(GOH_SKIN, kappa=1.0 / 3.0)}
ANGLES = [0, 45, 90]
G_REF = 2.0  # N/mm; full_extra also runs 1 and 4
H_EL, H_FULL = 0.5, 0.4
BC_MARGIN = 2.0  # mm, full_bc only


def table3():
    rows = [r for r in csv.reader(open(ROOT / "data/annaidh2012_table3.csv")) if r and not r[0].startswith("#")]
    hdr = rows[0]
    return {(int(r[0]), r[1]): {k: (float(v) if k not in ("location",) else v) for k, v in zip(hdr, r)} for r in rows[1:]}


def ci95(mean, sd, n):
    hw = tdist.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return mean - hw, mean + hw


# ---------------- elastic stage ----------------
def _elastic(job):
    var, ang = job
    X, T = dogbone(H_EL, 2.0, 0)
    rows, _ = run_tensile(X, T, np.deg2rad(ang), VARIANTS[var], None, d_lam=0.005, lam_max=1.75, p_stop=120.0)
    out = RES / f"e2_elastic_{var}_{ang}.csv"
    with open(out, "w") as f:
        f.write("lam_gauge,P,Emax,I1m3max\n")
        for r in rows:
            f.write(f"{r['lam_gauge']:.6f},{r['P']:.6f},{r['Emax']:.6f},{r['I1m3max']:.6f}\n")
    return str(out)


def stage_elastic():
    jobs = [(v, a) for v in VARIANTS for a in ANGLES]
    with Pool(min(len(jobs), 8)) as p:
        for o in p.imap_unordered(_elastic, jobs):
            print("wrote", o, flush=True)


# ---------------- calibration (onset surrogate) ----------------
def load_elastic(var, ang):
    d = np.loadtxt(RES / f"e2_elastic_{var}_{ang}.csv", delimiter=",", skiprows=1)
    return dict(lam=d[:, 0], P=d[:, 1], E=np.maximum.accumulate(d[:, 2]), I=np.maximum.accumulate(d[:, 3]))


def onset(curve, E0, c0):
    """First crossing of either onset criterion along the elastic path -> (lam_on, P_on)."""
    best = None
    for key, thr in (("E", E0), ("I", c0)):
        y = curve[key]
        if not np.isfinite(thr) or y[-1] < thr:
            continue
        k = int(np.argmax(y >= thr))
        if k == 0:
            lam = curve["lam"][0]
        else:
            f = (thr - y[k - 1]) / max(y[k] - y[k - 1], 1e-15)
            lam = curve["lam"][k - 1] + f * (curve["lam"][k] - curve["lam"][k - 1])
        best = lam if best is None else min(best, lam)
    if best is None:
        return np.nan, np.nan
    return best, float(np.interp(best, curve["lam"], curve["P"]))


def objective(params, curves, data):
    E0, c0 = params
    s = 0.0
    for ang in (0, 90):
        lam, P = onset(curves[ang], E0, c0)
        if not np.isfinite(lam):
            return 1e9
        d = data[ang]
        s += ((P - d["UTS_MPa"]) / (d["UTS_sd"] / np.sqrt(d["N"]))) ** 2
        s += ((lam - d["fail_stretch"]) / (d["fail_stretch_sd"] / np.sqrt(d["N"]))) ** 2
    return s


def fit_variant(var, loc):
    T3 = table3()
    data = {a: T3[(a, loc)] for a in (0, 90)}
    curves = {a: load_elastic(var, a) for a in ANGLES}
    fits = {}
    gE, gc = np.linspace(0.005, 1.2, 400), np.linspace(0.005, 3.0, 400)
    # F: fibre only
    k = np.argmin([objective((e, np.inf), curves, data) for e in gE])
    r = minimize_scalar(lambda e: objective((e, np.inf), curves, data), bounds=(gE[max(k - 2, 0)], gE[min(k + 2, 399)]), method="bounded")
    fits["F"] = dict(E0=float(r.x), c0=np.inf, obj=float(r.fun), k=1)
    # M: matrix only
    k = np.argmin([objective((np.inf, c), curves, data) for c in gc])
    r = minimize_scalar(lambda c: objective((np.inf, c), curves, data), bounds=(gc[max(k - 2, 0)], gc[min(k + 2, 399)]), method="bounded")
    fits["M"] = dict(E0=np.inf, c0=float(r.x), obj=float(r.fun), k=1)
    # FM: both
    G = np.array([[objective((e, c), curves, data) for c in gc[::4]] for e in gE[::4]])
    i, j = np.unravel_index(np.argmin(G), G.shape)
    r = minimize(lambda q: objective(q, curves, data), [gE[::4][i], gc[::4][j]], method="Nelder-Mead",
                 options=dict(xatol=1e-5, fatol=1e-8, maxiter=4000))
    fits["FM"] = dict(E0=float(r.x[0]), c0=float(r.x[1]), obj=float(r.fun), k=2)
    for name, f in fits.items():
        inside = []
        for ang in (0, 90):
            lam, P = onset(curves[ang], f["E0"], f["c0"])
            d = data[ang]
            inside += [ci95(d["UTS_MPa"], d["UTS_sd"], d["N"])[0] <= P <= ci95(d["UTS_MPa"], d["UTS_sd"], d["N"])[1],
                       ci95(d["fail_stretch"], d["fail_stretch_sd"], d["N"])[0] <= lam <= ci95(d["fail_stretch"], d["fail_stretch_sd"], d["N"])[1]]
            f[f"surr_{ang}"] = dict(lam=lam, P=P)
        f["all_inside"] = bool(all(inside))
        f["surr_45"] = dict(zip(("lam", "P"), onset(curves[45], f["E0"], f["c0"])))
    # selection rule: fewest parameters with all four inside the CI, else lowest objective
    ok = [n for n in ("F", "M", "FM") if fits[n]["all_inside"]]
    if ok:
        kmin = min(fits[n]["k"] for n in ok)
        sel = min((n for n in ok if fits[n]["k"] == kmin), key=lambda n: fits[n]["obj"])
    else:
        sel = min(fits, key=lambda n: fits[n]["obj"])
    return dict(fits=fits, selected=sel)


def stage_calibrate():
    out = {}
    for var in VARIANTS:
        for loc in ("Middle", "Bottom"):
            if var != "goh" and loc == "Bottom":
                continue
            out[f"{var}_{loc}"] = fit_variant(var, loc)
            s = out[f"{var}_{loc}"]
            print(var, loc, "selected", s["selected"], {k: (round(v["E0"], 4), round(v["c0"], 4), round(v["obj"], 2), v["all_inside"]) for k, v in s["fits"].items()})
    json.dump(out, open(RES / "e2_calibration.json", "w"), indent=1, default=float)


# ---------------- full damage simulations ----------------
def _full(job):
    tag, var, ang, E0, c0, G, grips = job[:7]
    zone = job[7] if len(job) > 7 else None  # damage zone (x from, x to) in mm; None: run_tensile's default, the grip ends
    t0, cpu0 = time.time(), time.process_time()
    X, T = dogbone(H_FULL, 2.0, 0)
    pd = DamageParams(E0=E0, c0=c0, Gf=G)
    rows, st = run_tensile(X, T, np.deg2rad(ang), VARIANTS[var], pd, grips=grips, d_lam=0.0025, lam_max=1.9, p_stop=200.0,
                           **({} if zone is None else dict(damage_zone=zone)))
    d = st["dmg"]
    res = dict(tag=tag, var=var, ang=ang, E0=E0, c0=c0, G=G, grips=grips, damage_zone=zone,
               curve=[(r["lam_gauge"], r["P"], r["lam_clamp"], r["dissipated"], r["eroded"], r["n_dead"]) for r in rows],
               oversized_f=int(d.oversized_f.sum()), oversized_m=int(d.oversized_m.sum()),
               onset_f=int((d.mode == 1).sum()), onset_m=int((d.mode == 2).sum()), first_onset=st["first_onset"],
               wall=time.time() - t0, cpu=time.process_time() - cpu0)
    out = RES if zone is None else RES / "e2_bc_check"
    out.mkdir(exist_ok=True)
    json.dump(res, open(out / f"e2_full_{tag}.json", "w"), default=float)
    return tag


def full_jobs(cal, extra=False):
    jobs = []
    for key, s in cal.items():
        var, loc = key.split("_")
        f = s["fits"][s["selected"]]
        for ang in ANGLES:
            jobs.append((f"{key}_{ang}", var, ang, f["E0"], f["c0"], G_REF, "clamped"))
    if extra:  # other G and sliding grips, goh fitted to Middle
        f = cal["goh_Middle"]["fits"][cal["goh_Middle"]["selected"]]
        for ang in ANGLES:
            for G in (1.0, 4.0):
                jobs.append((f"goh_Middle_{ang}_G{G:g}", "goh", ang, f["E0"], f["c0"], G, "clamped"))
            jobs.append((f"goh_Middle_{ang}_sliding", "goh", ang, f["E0"], f["c0"], G_REF, "sliding"))
    return jobs


def stage_full(extra=False):
    cal = json.load(open(RES / "e2_calibration.json"))
    jobs = [j for j in full_jobs(cal, extra) if not (RES / f"e2_full_{j[0]}.json").exists()]
    with Pool(min(8, len(jobs) or 1)) as p:
        for tag in p.imap_unordered(_full, jobs):
            print("done", tag, flush=True)


def stage_full_bc():
    """goh Middle at the calibrated E0/c0 and G_REF, damage zone shrunk to BC_MARGIN mm beyond each clamp edge."""
    s = json.load(open(RES / "e2_calibration.json"))["goh_Middle"]
    f, cl = s["fits"][s["selected"]], inspect.signature(run_tensile).parameters["clamp_len"].default
    zone = (cl + BC_MARGIN, DOGBONE["L"] - cl - BC_MARGIN)
    jobs = [(f"goh_Middle_{a}", "goh", a, f["E0"], f["c0"], G_REF, "clamped", zone) for a in ANGLES]
    jobs = [j for j in jobs if not (RES / "e2_bc_check" / f"e2_full_{j[0]}.json").exists()]
    with Pool(len(jobs) or 1) as p:
        for tag in p.imap_unordered(_full, jobs):
            print("done", tag, flush=True)


# ---------------- report ----------------
def metrics(curve):
    """Metrics of Ni Annaidh et al. 2012 (arXiv:1302.3022), Fig. 3. Failure stretch = maximum gauge stretch reached before the
    stress first falls below 50% of UTS (gauge markers relax after rupture, so the stretch *at* the
    crossing is not meaningful for abrupt failure). Strain energy integrates up to that point."""
    c = np.array(curve)
    lam, P = c[:, 0], c[:, 1]
    k = int(np.argmax(P))
    uts = float(P[k])
    after = np.nonzero(P[k:] < 0.5 * uts)[0]
    j = k + after[0] if len(after) else len(P)
    lf = float(lam[:j].max())
    pre = (np.arange(len(P)) <= k) & (P >= 0.5 * uts) & (P <= 0.9 * uts)
    mod = float(np.polyfit(lam[pre], P[pre], 1)[0]) if pre.sum() >= 2 else np.nan
    energy = float(np.trapezoid(np.r_[0.0, P[:j]], np.r_[1.0, lam[:j]]))
    return dict(UTS=uts, fail_stretch=lf, stretch_at_UTS=float(lam[k]), modulus=mod, energy=energy)


def stage_report():
    T3 = table3()
    cal = json.load(open(RES / "e2_calibration.json"))
    rep = {}
    keymap = dict(UTS=("UTS_MPa", "UTS_sd"), fail_stretch=("fail_stretch", "fail_stretch_sd"),
                  modulus=("modulus_MPa", "modulus_sd"), energy=("energy_MJm3", "energy_sd"))
    for key in cal:
        var, loc = key.split("_")
        for ang in ANGLES:
            p = RES / f"e2_full_{key}_{ang}.json"
            if not p.exists():
                continue
            m = metrics(json.load(open(p))["curve"])
            d = T3[(ang, loc)]
            row = {}
            for q, (mk, sk) in keymap.items():
                lo, hi = ci95(d[mk], d[sk], d["N"])
                row[q] = dict(pred=m[q], mean=d[mk], sd=d[sk], ci=(lo, hi), inside=bool(lo <= m[q] <= hi),
                              z=(m[q] - d[mk]) / d[sk])
            row["stretch_at_UTS"] = m["stretch_at_UTS"]
            row["role"] = "held-out" if ang == 45 else "calibration"
            rep[f"{key}_{ang}"] = row
            flag = lambda q: "IN " if row[q]["inside"] else "OUT"
            print(f"{key:12s} {ang:3d} [{row['role']:11s}] UTS {m['UTS']:6.2f} ({d['UTS_MPa']:.2f}) {flag('UTS')} | "
                  f"fail {m['fail_stretch']:.3f} ({d['fail_stretch']:.2f}) {flag('fail_stretch')} | "
                  f"mod {m['modulus']:6.1f} ({d['modulus_MPa']:.1f}) {flag('modulus')} | "
                  f"W {m['energy']:.2f} ({d['energy_MJm3']:.2f}) {flag('energy')}")
    json.dump(rep, open(RES / "e2_report.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    for st in sys.argv[1:]:
        {"elastic": stage_elastic, "calibrate": stage_calibrate, "full": stage_full,
         "full_extra": lambda: stage_full(True), "full_bc": stage_full_bc, "report": stage_report}[st]()
