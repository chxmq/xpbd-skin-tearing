"""E3x: pure-shear tear test in XPBD (same geometry, BCs, damage model and metrics as e3_pureshear.py).

Trouser-cut strip 40 x 5 mm, notch to x = 8, clamps y = +-2.5 pulled apart (lambda = clamp separation
/ 5 mm), Langer pi/2, damage zone |y| < 1, 7 < x < 38, calibrated E0/c0 (goh_Middle FM), G = 5 N/mm.
XPBD in verification mode: physical GOH_SKIN, rho = 1.1e-9 t/mm^3 (no mass scaling), dt_sub = DT_H * h,
one damage update per substep (sim/damage_nb.step_coupled), cosine-eased pull to LAM_END over T_LOAD.
Variants: cb, local (band width frozen at h_ref = 0.4), naive (erode at onset), levine (erode when
psi_f reaches G/(2h), h = sqrt(2 area)).
Usage: python experiments/e3_xpbd.py run [h ...] | seeds variant[,v] seed[,s] [h ...] | diag | fix c_damp | report
       | plot | iters n h seed (cb with n sweeps per substep -> results/e3x_iters/)
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import glob  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import e3_pureshear as PS  # noqa: E402  (constants, lam_c, summarise)
from sim import xpbd  # noqa: E402
from sim.damage import DamageParams, psi_f_of_E  # noqa: E402
from sim.damage_nb import DamageNB, step_coupled  # noqa: E402
from sim.material import GOH_SKIN, fibre_dirs  # noqa: E402
from sim.mesh import trouser  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figs"
RHO = 1.1e-9
DT_H = 4e-7          # s/mm: dt_sub / h, < 0.5 % solver error in E1
T_LOAD, LAM_END = 0.02, 1.35
SEG = 100            # substeps per call: grip target update, W_ext integration and one row
TIP_X = (12.0, 20.0, 28.0)
HS = [0.6, 0.4, 0.28, 0.2, 0.14]
WORKERS = int(os.environ.get("E3X_PROCS", "6"))  # shared machine: <= 6 processes
OUT = RES            # where run() writes (experiments/e3_remedies.py points it at its own folder)
if PS.ONSET_E2:      # E3_ONSET=e2 (see e3_pureshear.py): never next to the stored runs, whose names are the same
    OUT = RES / "e3_onset_fm" / "xpbd"


def setup(variant, h, seed, G, pd_kw=None):
    X, T = trouser(PS.L, PS.H0, PS.A0, h=h, band=1.5, seed=seed)
    m = len(T)
    A = fibre_dirs(PS.LANGER, GOH_SKIN["gamma"], m)
    top, bot = X[:, 1] > PS.H0 / 2 - 1e-9, X[:, 1] < -PS.H0 / 2 + 1e-9
    st = xpbd.make_state(X, T, A, RHO, top | bot)
    c = X[T].mean(1)
    zone = (c[:, 0] > PS.A0 - 1.0) & (c[:, 0] < PS.L - 2.0) & (np.abs(c[:, 1]) < PS.BAND)
    pd = DamageParams(E0=PS.E0, c0=PS.C0, Gf=G, instant=variant in ("naive", "levine"), **(pd_kw or {}))
    e0s = None
    if variant == "levine":
        e_cr = np.array([brentq(lambda e: psi_f_of_E(e, GOH_SKIN) - 0.5 * G / hh, 1e-6, 20.0)
                         for hh in np.sqrt(2 * st.area)])
        e0s, pd.c0 = e_cr / PS.E0, np.inf
    dmg = DamageNB(X, T, A, GOH_SKIN, pd, zone=zone, e0_scale=e0s,
                   h_ref=PS.H_REF if variant == "local" else 0.0)
    return st, dmg, top, bot, c


DAMP_EVERY = 10      # substeps between applications of the optional velocity damping


def fronts(dmg, c):
    """Furthest centroid x of elements with any onset (x_on) and with a family at d >= 0.5 (x_d50); A0 if none."""
    f = lambda sel: float(c[sel, 0].max()) if sel.any() else PS.A0  # noqa: E731
    return dict(x_on=f(dmg.on_f.any(1)), x_d50=f((dmg.d_f >= 0.5).any(1)))


def traced(dmg):
    """Per-element onset data of the eroded elements, and onset counts (stored with trace=True)."""
    dead = ~dmg.alive
    return dict(h_dead=dmg.h[dead].tolist(), mode_dead=dmg.mode[dead].tolist(), oversized_dead=dmg.oversized[dead].tolist(),
                n_onset=int(dmg.on_f.any(1).sum()), modes_onset=np.bincount(dmg.mode[dmg.on_f], minlength=3).tolist())


def run(job, T_load=T_LOAD, tag="", c_damp=0.0, dt_h=DT_H, lam_end=LAM_END, pd_kw=None, coupled=False, trace=False,
        n_iter=1):
    """c_damp (1/s): mass-proportional viscous damping, v *= exp(-c_damp * dt) applied every DAMP_EVERY
    substeps (0 = none, the verified scheme). dt_h overrides DT_H (dt_sub = dt_h * h). pd_kw: extra DamageParams
    (R1 budget, R2 tau_c; see experiments/e3_remedies.py). coupled: per-element 3x3 XPBD solve (step_coupled).
    trace: every row also stores the onset and d >= 0.5 fronts (fronts), the result the eroded elements' onset data
    (traced); the run itself is unchanged. n_iter: Gauss-Seidel sweeps per substep (damage_nb.step_coupled; 1 = the
    verified scheme)."""
    variant, h, seed, G = job
    t0 = time.time()
    st, dmg, top, bot, c = setup(variant, h, seed, G, pd_kw)
    dt = dt_h * h
    n_tot = int(round(T_load / dt))
    lam_of = lambda k: 1 + (lam_end - 1) * 0.5 * (1 - np.cos(np.pi * min(k, n_tot) / n_tot))
    free = ~st.fixed
    react = lambda: [xpbd.reaction_force(st, GOH_SKIN, *dmg.factors(), nodes)[1] for nodes in (top, bot)]
    rows, k, Wext, R0, lam0, cpu = [], 0, 0.0, [0.0, 0.0], 1.0, time.process_time()
    while k < n_tot:
        k += SEG
        lam = lam_of(k)
        tg = st.x.copy()
        tg[top | bot, 1] = st.X[top | bot, 1] * lam
        if c_damp > 0.0:
            x0 = st.x.copy()
            for j in range(SEG // DAMP_EVERY):  # same linear target path as one call of SEG substeps
                step_coupled(st, dmg, DAMP_EVERY * dt, DAMP_EVERY, x0 + (tg - x0) * (j + 1) * DAMP_EVERY / SEG,
                             coupled=coupled, n_iter=n_iter)
                st.v *= np.exp(-c_damp * DAMP_EVERY * dt)
        else:
            step_coupled(st, dmg, SEG * dt, SEG, tg, coupled=coupled, n_iter=n_iter)
        R = react()
        dy = 0.5 * PS.H0 * (lam - lam0)  # top moves +dy, bottom -dy
        Wext += 0.5 * (R[0] + R0[0]) * dy - 0.5 * (R[1] + R0[1]) * dy
        R0, lam0 = R, lam
        s_m, s_f, alive = dmg.factors()
        U = xpbd.energies(st, GOH_SKIN, s_m, s_f, alive)[0]
        K = 0.5 * float((st.mass[:, None] * st.v ** 2 * free).sum())
        dead = ~alive
        tip = float(c[dead, 0].max()) if dead.any() else PS.A0
        rows.append(dict(lam=lam, t=k * dt, F=R[0], Wext=Wext, U=U, K=K, D=dmg.dissipated,
                         Er=dmg.eroded, tip=tip, n_dead=int(dead.sum()), **(fronts(dmg, c) if trace else {})))
        if tip > PS.L - 6.0:
            break
    out = dict(variant=variant, h=h, seed=seed, G=G, m=len(st.T), lam_c=PS.lam_c(G), rows=rows,
               oversized=int(dmg.oversized.sum()), dt=dt, T_load=T_load, substeps=st.substeps,
               inverted=st.n_inverted, cpu=time.process_time() - cpu, c_damp=c_damp, dt_h=dt_h,
               dead_xy=c[~dmg.alive].tolist(), d_dead=dmg.d_f[~dmg.alive].tolist(),
               damaged_alive_xy=c[dmg.alive & (dmg.d_f.max(1) > 0.1)].tolist(), wall=time.time() - t0,
               pd_kw=pd_kw or {}, area_dead=st.area[~dmg.alive].tolist(), Df_dead=dmg.D_f[~dmg.alive].tolist(),
               g_dead=(dmg.Y0 + dmg.s_on * dmg.Es)[~dmg.alive].tolist(),
               off_alive_xy=c[dmg.alive & dmg.off_f.any(1)].tolist(), **(traced(dmg) if trace else {}))
    if lam_end != LAM_END:
        out["lam_end"] = lam_end
    if n_iter != 1:
        out["n_iter"] = n_iter
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / f"e3x_{variant}_h{h:g}_s{seed}_G{G:g}{tag}.json", "w"))
    return f"{variant} h={h} s={seed}{tag}: m={out['m']} substeps={st.substeps} cpu={out['cpu']:.0f}s " \
           f"wall={out['wall']:.0f}s " \
           f"tip={rows[-1]['tip']:.1f} lam={rows[-1]['lam']:.3f}"


def band_thickness(r, x0=11.0, x1=32.0):
    """Eroded area per unit crack length (mm) for tip in (x0, x1), from the run's dead centroids."""
    X, T = trouser(PS.L, PS.H0, PS.A0, h=r["h"], band=1.5, seed=r["seed"])
    P = X[T]
    area = 0.5 * np.abs((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1])
                        - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1]))
    c, d = P.mean(1), np.array(r["dead_xy"]).reshape(-1, 2)
    idx = np.array([np.argmin(((c - q) ** 2).sum(1)) for q in d], int)
    return area[idx[(c[idx, 0] > x0) & (c[idx, 0] < x1)]].sum() / (x1 - x0)


def metrics(r):
    """Same metrics as e3_pureshear.summarise plus R-curve points, KE/U before initiation, budget."""
    s = PS.summarise(r) or {}
    s["band_mm"] = band_thickness(r)
    R = r["rows"]
    lam, tip = np.array([q["lam"] for q in R]), np.array([q["tip"] for q in R])
    for x in TIP_X:
        s[f"lam_tip{x:g}"] = float(lam[np.argmax(tip >= x)]) if (tip >= x).any() else np.nan
    pre = [q for q in R if q["D"] == 0 and q["lam"] >= 1.02]  # loaded, before any damage
    s["KU_pre"] = max((q.get("K", 0.0) / q["U"] for q in pre), default=np.nan)
    if pre and "K" in pre[-1]:
        q = pre[-1]
        s["resid_pre"] = (q["Wext"] - q["U"] - q["K"]) / q["Wext"]
    q = R[-1]
    if "K" in q:
        s["budget_resid"] = (q["Wext"] - q["U"] - q["K"] - q["D"] - q["Er"]) / q["Wext"]
        s["K_end_over_Wext"] = q["K"] / q["Wext"]
    return s


C_DAMP = (2e4, 1e5)   # 1/s, diagnostic damping rates (one setting for all h)
DIAG = [(h, f"_dg_c{c:g}", dict(c_damp=c)) for h in (0.28, 0.2) for c in (0.0,) + C_DAMP] + \
       [(0.28, "_dg_dt0.5", dict(dt_h=DT_H / 2))]


def diag_metrics(r):
    """Damage state of the eroded band: eroded with max d < 0.9, damaged (d > 0.1) never eroded."""
    s, c = metrics(r), np.array(r["dead_xy"]).reshape(-1, 2)
    sel = (c[:, 0] > 11) & (c[:, 0] < 32)
    dd = np.array(r["d_dead"]).reshape(-1, 2)[sel]
    da = np.array(r["damaged_alive_xy"]).reshape(-1, 2)
    return dict(G_end=s["G_end"] / 5, G_dmg=s["G_dmg"] / 5, band_mm=s["band_mm"], n_eroded=int(sel.sum()),
                eroded_dmax_lt_0p9=int((dd.max(1) < 0.9).sum()), mean_d_eroded=dd.mean(0).tolist(),
                damaged_not_eroded=int(((da[:, 0] > 11) & (da[:, 0] < 32)).sum()),
                K_end=s["K_end_over_Wext"], resid=s["budget_resid"], lam_tip20=s["lam_tip20"])


def _run(a):
    return run(*a)


def load(pattern):
    out = {}
    for p in sorted(glob.glob(str(RES / pattern))):
        r = json.load(open(p))
        out[(r["variant"], r["h"], r["seed"])] = (r, metrics(r))
    return out


def report(write=True):
    """write=False: only redraw figs/e3x_convergence.pdf from the stored runs (no table, no summary)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from experiments.figstyle import C1, C2, C3, INK, INK2, W2, panel_labels  # applies the shared figure style
    X = load("e3x_*_G5.json")
    N = load("e3_ps_*_G5.json")
    cols = ["variant", "h", "seed", "m", "lam_run", "G_meas/G", "G_dmg/G", "G_tot/G", "band_mm",
            *[f"lam_tip{x:g}" for x in TIP_X], "KU_pre", "K_end/Wext", "budget_resid", "oversized",
            "inverted", "cpu_s"]
    rows = []
    for (v, h, sd), (r, s) in sorted(X.items()):
        rows.append([v, h, sd, r["m"], s.get("lam_run", np.nan), s.get("G_meas", np.nan) / r["G"],
                     s.get("G_dmg", np.nan) / r["G"], s.get("G_tot", np.nan) / r["G"], s["band_mm"],
                     *[s[f"lam_tip{x:g}"] for x in TIP_X], s["KU_pre"], s.get("K_end_over_Wext", np.nan),
                     s.get("budget_resid", np.nan), r["oversized"], r["inverted"], r["cpu"]])
    if write:
        with open(RES / "e3x_table.csv", "w") as f:
            f.write(",".join(cols) + "\n")
            for q in rows:
                f.write(",".join(x if isinstance(x, str) else f"{x:.6g}" for x in q) + "\n")

    def by_h(src, v, key="G_dmg"):
        g = {}
        for (vv, h, sd), (r, s) in src.items():
            if vv == v and np.isfinite(s.get(key, np.nan)):
                g.setdefault(h, []).append(s[key] / r["G"] if key.startswith("G_") else s[key])
        return {h: (np.mean(a), np.std(a, ddof=1) if len(a) > 1 else 0.0, len(a)) for h, a in sorted(g.items())}  # sample SD

    def spread(g, hmax=np.inf):
        mu = [m for h, (m, _, _) in g.items() if h <= hmax]
        return (max(mu) - min(mu)) / np.mean(mu) if len(mu) > 1 else np.nan

    H_CRIT = 0.81
    L = ["# E3x summary: pure-shear tear test in XPBD (generated by experiments/e3_xpbd.py report)", "",
         f"Same geometry, BCs, damage model and metrics as experiments/e3_pureshear.py (Newton reference). "
         f"XPBD verification mode: rho = {RHO:g} t/mm^3 (no mass scaling), dt_sub = {DT_H:g} s/mm x h, "
         f"one damage update per substep, cosine-eased pull to stretch {LAM_END} over {T_LOAD:g} s, stop when "
         "the tip passes x = 34. G = 5 N/mm, E0/c0 = sim.damage.ONSET_E3_E6.", "",
         "## G_dmg / G (damage dissipation per unit crack growth, tip in 11-32 mm), mean +- sd (n)", "",
         "| variant | " + " | ".join(f"h = {h:g}" for h in sorted({k[1] for k in X})) + " | spread (h <= 0.81) |",
         "|---|" + "---|" * (len({k[1] for k in X}) + 1)]
    gates = {}
    for v in ("cb", "local", "naive", "levine"):
        g = by_h(X, v)
        if not g:
            continue
        cells = [f"{g[h][0]:.3f} +- {g[h][1]:.3f} ({g[h][2]})" if h in g else "-" for h in sorted({k[1] for k in X})]
        gates[v] = spread(g, H_CRIT)
        L.append(f"| {v} | " + " | ".join(cells) + f" | {100 * gates[v]:.1f} % |")
    hs_all = sorted({k[1] for k in X})
    L += ["", "## G_end / G = (D + eroded) at the end / (tip - 8 mm) / G, mean +- sd (n)", "",
          "| variant | " + " | ".join(f"h = {h:g}" for h in hs_all) + " | spread (h <= 0.81) |",
          "|---|" + "---|" * (len(hs_all) + 1)]
    for v in ("cb", "local", "naive", "levine"):
        g = by_h(X, v, "G_end")
        if g:
            L.append(f"| {v} | " + " | ".join(f"{g[h][0]:.3f} +- {g[h][1]:.3f} ({g[h][2]})" if h in g else "-"
                                              for h in hs_all) + f" | {100 * spread(g, H_CRIT):.1f} % |")
            gates[v + "_end"] = spread(g, H_CRIT)
    gn = by_h(N, "cb", "G_end")
    L.append("| cb Newton | " + " | ".join(f"{gn[h][0]:.3f} ({gn[h][2]})" if h in gn else "-" for h in hs_all) + " | |")
    rb = by_h(X, "cb", "budget_resid")
    L += ["", "Energy residual (W_ext - U - K - D - eroded) / W_ext at the end of the cb runs vs h: "
          + ", ".join(f"h = {h:g}: {rb[h][0]:+.3f}" for h in rb)]
    diag_rows = []
    for pth in sorted(glob.glob(str(RES / "e3x_cb_h*_s0_G5_dg_*.json"))) + \
            sorted(glob.glob(str(RES / "e3x_cb_h*_s0_G5_fix_*.json"))):
        r = json.load(open(pth))
        q = diag_metrics(r)
        diag_rows.append(f"| {r['h']:g} | {Path(pth).stem.split('G5_')[1]} | {q['G_end']:.3f} | {q['G_dmg']:.3f} | "
                         f"{q['band_mm']:.2f} | {q['n_eroded']} | {q['eroded_dmax_lt_0p9']} | "
                         f"{q['mean_d_eroded'][0]:.2f}, {q['mean_d_eroded'][1]:.2f} | {q['damaged_not_eroded']} | "
                         f"{q['K_end']:.3f} | {q['resid']:+.3f} | {q['lam_tip20']:.4f} |")
    if diag_rows:
        L += ["", "## Objectivity diagnosis (cb, seed 0)", "",
              "dg_c<c>: viscous damping rate c (1/s, 0 = none); dg_dt0.5: dt_sub halved; fix_c<c>: one damping "
              "rate at every h. Eroded: elements in the band (tip 11-32 mm); 'd max < 0.9': eroded while both "
              "families were below d = 0.9; 'damaged, not eroded': alive elements with d > 0.1 in the band.", "",
              "| h | run | G_end/G | G_dmg/G | band (mm) | eroded | eroded with d max < 0.9 | mean d at erosion "
              "| damaged, not eroded | K_end/W_ext | residual | lambda at tip 20 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|", *diag_rows]
    dg = {}
    for pth in glob.glob(str(RES / "e3x_cb_h*_s0_G5_dg_*.json")) + glob.glob(str(RES / "e3x_cb_h*_s0_G5_fix_*.json")):
        r = json.load(open(pth))
        dg[(r["h"], Path(pth).stem.split("G5_")[1])] = diag_metrics(r)
    if dg:
        def el(q, h):
            return q["band_mm"] / h
        lines_d = []
        for c in (0,) + C_DAMP:
            a, b = dg.get((0.28, f"dg_c{c:g}")), dg.get((0.2, f"dg_c{c:g}"))
            if a and b:
                lines_d.append(f"c = {c:g} 1/s: G_end/G {a['G_end']:.2f} (h = 0.28) vs {b['G_end']:.2f} (h = 0.2), "
                               f"ratio {b['G_end'] / a['G_end']:.2f}; eroded band {el(a, 0.28):.1f} vs {el(b, 0.2):.1f} "
                               f"elements; residual {a['resid']:+.2f} / {b['resid']:+.2f}")
        q0, qd = dg.get((0.28, "dg_c0")), dg.get((0.28, "dg_dt0.5"))
        fix = {h: q for (h, t), q in dg.items() if t.startswith("fix")}
        L += ["", "### Findings", "",
              "1. Dynamics / stress waves (viscous damping v *= exp(-c dt), one rate for all h): "
              + "; ".join(lines_d) + ". Damping thins the eroded band towards the ~2 elements of Newton, but the "
              "h = 0.2 / 0.28 ratio of G_end does not move, so dynamics widen the band but are not what makes "
              "G_end depend on h.",
              f"2. Erosion of partly damaged elements: {sum(q['eroded_dmax_lt_0p9'] for q in dg.values())} of "
              f"{sum(q['n_eroded'] for q in dg.values())} eroded elements (all diagnosis runs) had both families "
              "below d = 0.9 at erosion; every eroded element had one family fully softened and the other at "
              "d ~ 0.7 (mean d per family in the table). A halo of damaged but never-eroded elements exists "
              "(table), largest at h = 0.2.",
              (f"3. Damage-update frequency: halving dt_sub at h = 0.28 changes G_end/G from {q0['G_end']:.3f} to "
               f"{qd['G_end']:.3f} and the band from {q0['band_mm']:.2f} to {qd['band_mm']:.2f} mm: not the cause. "
               f"The residual drops {q0['resid']:+.3f} -> {qd['resid']:+.3f} with more kinetic energy left "
               f"({q0['K_end']:.3f} -> {qd['K_end']:.3f} of W_ext), so part of the residual is time-step "
               "(numerical) dissipation of the waves the crack emits.") if q0 and qd else "",
              "4. Energy residual vs h: see the line above the diagnosis table: roughly constant (about a quarter "
              "of W_ext) at every h; per unit crack length it is of the order of G itself, i.e. XPBD loses about as "
              "much energy numerically as the damage law dissipates, which Newton (quasi-static) never does.",
              "5. Mechanism: the crack-band formula assumes an eroded band one projected width thick in which every "
              "element dissipates its full share. In XPBD the band thickness in elements varies with h and with "
              "dynamics (undamped: " + ", ".join(f"h = {h:g}: {el(q, h):.1f}" for (h, t), q in sorted(dg.items())
                                                  if t == "dg_c0") +
              "; damped c = 1e5: " + ", ".join(f"h = {h:g}: {el(q, h):.1f}" for h, q in sorted(fix.items())) +
              " elements), and eroded elements carry one fully softened family while the other is at d ~ 0.7, so "
              "part of its share of G is never dissipated (it is booked as eroded energy or lost). G_end follows "
              "the band thickness times this incomplete per-element dissipation; neither is controlled by h in "
              "XPBD. Newton keeps ~1.8-2 elements at h = 0.2-0.6 (band column of the comparison table)."]
        if len(fix) > 1:
            gv = [fix[h]["G_end"] for h in sorted(fix)]
            L.append(f"6. Fix attempt, one damping rate ({next(iter(t for (h, t) in dg if t.startswith('fix')))}) at "
                     "h = " + ", ".join(f"{h:g}: {fix[h]['G_end']:.2f}" for h in sorted(fix)) +
                     f" -> spread {100 * (max(gv) - min(gv)) / np.mean(gv):.0f} %. "
                     + ("Below 10 %: damping restores objectivity." if (max(gv) - min(gv)) / np.mean(gv) < 0.10 else
                        "No physically justified fix found: XPBD objectivity is partial (crack band reduces the "
                        "mesh dependence relative to naive/local, but cb is not objective)."))
    gs = []
    for pth in sorted(glob.glob(str(RES / "e3x_cb_h0.4_s0_G*_fix_c100000.json"))):
        r = json.load(open(pth))
        gs.append((r["G"], metrics(r)["G_end"]))
    if len(gs) > 2:
        g, cons = np.array(gs).T
        b, a = np.polyfit(g, cons, 1)
        L += ["", f"Consumed energy per crack length vs G (cb, h = 0.4, seed 0, damped c = 1e5 1/s): "
              + ", ".join(f"G = {x:g}: {y:.2f} N/mm" for x, y in sorted(gs))
              + f"; linear fit consumed = {a:.2f} + {b:.3f} G N/mm (Newton at h = 0.4: 3.04 + 0.961 G)."]
    cmp_rows, worst = [], 0.0
    for (v, h, sd), (rn, sn) in sorted(N.items()):
        if (v, h, sd) not in X or not np.isfinite(sn.get("G_dmg", np.nan)):
            continue
        sx = X[(v, h, sd)][1]
        rel = sx["G_dmg"] / sn["G_dmg"] - 1
        dl = [(sx[f"lam_tip{x:g}"] - 1) / (sn[f"lam_tip{x:g}"] - 1) - 1 for x in TIP_X]
        if v == "cb":
            worst = max([worst, abs(rel)] + [abs(d) for d in dl if np.isfinite(d)])
        cmp_rows.append(f"| {v} | {h:g} | {sd} | {sx['G_dmg'] / 5:.3f} | {sn['G_dmg'] / 5:.3f} | {100 * rel:+.1f} % | "
                        f"{sx['band_mm']:.2f} / {sn['band_mm']:.2f} | "
                        + " | ".join(f"{sx[f'lam_tip{x:g}']:.3f} / {sn[f'lam_tip{x:g}']:.3f} ({100 * d:+.1f} %)"
                                     for x, d in zip(TIP_X, dl)) + " |")
    L += ["", "## XPBD vs Newton (same mesh and seed)", "",
          "lambda columns: XPBD / Newton stretch when the tip first passes x; the % compares lambda - 1.", "",
          "| variant | h | seed | G_dmg/G XPBD | G_dmg/G Newton | diff | eroded band (mm) XPBD / Newton "
          "| tip 12 | tip 20 | tip 28 |", "|---|---|---|---|---|---|---|---|---|---|", *cmp_rows]
    rate = []
    for pth in sorted(glob.glob(str(RES / "e3x_cb_h*_s0_G5_T2x.json"))):
        r2 = json.load(open(pth))
        s2, s1 = metrics(r2), X[("cb", r2["h"], 0)][1]
        rate.append(f"h = {r2['h']:g}: G_dmg/G {s1['G_dmg'] / 5:.3f} -> {s2['G_dmg'] / 5:.3f}, lambda at tip 20 "
                    f"{s1['lam_tip20']:.4f} -> {s2['lam_tip20']:.4f}")
    cbr = [s for (v, h, sd), (r, s) in X.items() if v == "cb"]
    L += ["", f"Loading-rate check (T_load doubled, cb seed 0): " + "; ".join(rate),
          f"Before any damage, max KE/U over cb runs = {max(s['KU_pre'] for s in cbr):.1e}. "
          f"End of run (dynamic crack included): K/W_ext {min(s['K_end_over_Wext'] for s in cbr):.3f}-"
          f"{max(s['K_end_over_Wext'] for s in cbr):.3f}, energy residual (W_ext - U - K - D - eroded)/W_ext "
          f"{min(s['budget_resid'] for s in cbr):+.3f} to {max(s['budget_resid'] for s in cbr):+.3f} "
          f"(numerical dissipation in the dynamic crack run; just before damage it is "
          f"{min(s['resid_pre'] for s in cbr):+.4f} to {max(s['resid_pre'] for s in cbr):+.4f})."]
    ok_cb = gates.get("cb", np.nan) < 0.10
    ok_base = all(gates.get(v, 0) > 0.30 for v in ("naive", "local"))
    ok_n = worst < 0.10 if cmp_rows else False
    L += ["", "## Gate", "",
          f"- cb G_dmg spread across h <= {H_CRIT} mm: {100 * gates.get('cb', np.nan):.1f} % (< 10 %): "
          f"{'PASS' if ok_cb else 'FAIL'}",
          f"- naive / local spread: {100 * gates.get('naive', np.nan):.1f} % / {100 * gates.get('local', np.nan):.1f} % "
          f"(> 30 %): {'PASS' if ok_base else 'FAIL'}",
          f"- XPBD vs Newton (cb, G_dmg and lambda - 1 at tip 12/20/28), worst {100 * worst:.1f} % (< 10 %): "
          f"{'PASS' if ok_n else 'FAIL'}", "",
          "## Per run", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for q in rows:
        L.append("| " + " | ".join(q if isinstance(q, str) else f"{q:.4g}" for q in q) + " |")
    if write:
        (RES / "e3x_summary.md").write_text("\n".join(L) + "\n")
        print("\n".join(L[:40]))

    fig, ax = plt.subplots(1, 3, figsize=(W2, 3.0), layout="constrained")
    names = {"cb": (C1, "o", "Crack band"), "local": (C3, "^", "Local damage"),      # as in e3_convergence.pdf
             "naive": (C2, "s", "Erosion at onset"), "levine": (INK2, "D", r"Threshold $\propto$ 1/$h$")}
    for j, key in enumerate(("G_dmg", "G_end")):
        for v, (c, mk, name) in names.items():
            g = by_h(X, v, key)
            if g:
                h = np.array(list(g))
                ax[j].errorbar(h, [g[k][0] for k in h], [g[k][1] for k in h], marker=mk, c=c, ms=4, capsize=2,
                               label=f"{name} (XPBD)")
        fx = sorted((h, q) for (h, t), q in dg.items() if t.startswith("fix"))
        if fx:
            ax[j].errorbar([h for h, _ in fx], [q[key] for _, q in fx], marker="o", ls=":", c=C1, ms=4, mfc="white",
                           label="Crack band (XPBD, damped)")
        gn = by_h(N, "cb", key)
        if gn:
            h = np.array(list(gn))
            ax[j].errorbar(h, [gn[k][0] for k in h], [gn[k][1] for k in h], marker="o", c=INK, ms=4, mfc="white",
                           ls="--", capsize=2, label="Crack band (quasi-static)")
        ax[j].errorbar([], [], c=INK2, lw=0.8, ls=":", label="Prescribed $G$")
        ax[j].axhline(1.0, c=INK2, lw=0.8, ls=":")
        ax[j].set(xlabel="Element size $h$ (mm)", xlim=(0.1, 0.65),
                  ylabel="Damage dissipation / $G$" if key == "G_dmg" else r"Energy booked per crack area, $G_\mathrm{c}$ / $G$")
    hl = dict(zip(*ax[0].get_legend_handles_labels()[::-1]))  # label -> handle; column 1 crack band, 2 baselines
    order = [f"Crack band ({q})" for q in ("XPBD", "XPBD, damped", "quasi-static")] + ["Prescribed $G$"] + \
            [f"{names[v][2]} (XPBD)" for v in ("local", "naive", "levine")]
    fig.legend([hl[k] for k in order if k in hl], [k for k in order if k in hl], loc="outside upper left", ncol=2)
    hs = sorted({k[1] for k in X if k[0] == "cb"})
    cols = plt.cm.viridis(np.linspace(0, 0.85, len(hs)))  # ordered by element size
    for h, c, mk in zip(hs, cols, "osD^v"):
        for src, ls, mfc in ((X, "-", c), (N, "--", "white")):  # XPBD solid and filled, quasi-static dashed and open
            if ("cb", h, 0) in src:
                R = src[("cb", h, 0)][0]["rows"]
                ax[2].plot([q["tip"] for q in R], [q["lam"] for q in R], ls, c=c, lw=1.0, marker=mk, ms=3.5, mfc=mfc,
                           markevery=0.18)
    ax[2].set(xlabel="Crack-tip position (mm)", ylabel="Clamp stretch", xlim=(PS.A0 - 1.5, None), ylim=(1.15, 1.31),
              yticks=[1.15, 1.2, 1.25, 1.3])
    fig.legend(handles=[Line2D([], [], c=c, lw=1.0, marker=mk, ms=3.5, label=f"$h$ = {h:g} mm")
                        for h, c, mk in zip(hs, cols, "osD^v")]
               + [Line2D([], [], c=INK2, lw=1.0, marker="o", ms=3.5, label="XPBD"),
                  Line2D([], [], c=INK2, lw=1.0, ls="--", marker="o", ms=3.5, mfc="white", label="Quasi-static")],
               loc="outside upper right", ncol=2)
    panel_labels(ax)
    fig.savefig(FIG / "e3x_convergence.pdf")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        hs = [float(v) for v in sys.argv[2:]] or HS
        jobs = [(("cb", h, s, 5.0),) for h in hs for s in (0, 1, 2)] + \
               [((v, h, 0, 5.0),) for h in hs for v in ("local", "naive", "levine")]
        jobs += [(("cb", h, 0, 5.0), 2 * T_LOAD, "_T2x") for h in (0.6, 0.4) if h in hs]  # rate check
        jobs.sort(key=lambda j: j[0][1])  # finest first: longest runs start early
        with Pool(min(WORKERS, len(jobs))) as p:
            for msg in p.imap_unordered(_run, jobs):
                print(msg, flush=True)
    elif sys.argv[1] == "seeds":  # extra meshes, same settings as run: seeds levine,naive 1,2 [h ...]
        jobs = [((v, h, s, 5.0),) for v in sys.argv[2].split(",") for s in map(int, sys.argv[3].split(","))
                for h in ([float(x) for x in sys.argv[4:]] or HS)]
        jobs = [j for j in jobs if not (OUT / "e3x_{}_h{:g}_s{}_G{:g}.json".format(*j[0])).exists()]  # never overwrite
        jobs.sort(key=lambda j: j[0][1])  # finest first: longest runs start early
        with Pool(max(1, min(WORKERS, len(jobs)))) as p:
            for msg in p.imap_unordered(_run, jobs):
                print(msg, flush=True)
    elif sys.argv[1] == "diag":  # E3x objectivity diagnosis (h = 0.28, 0.2; seed 0)
        jobs = [(("cb", h, 0, 5.0), T_LOAD, tag, kw.get("c_damp", 0.0), kw.get("dt_h", DT_H))
                for h, tag, kw in DIAG]
        with Pool(min(WORKERS, len(jobs))) as p:
            for msg in p.imap_unordered(_run, jobs):
                print(msg, flush=True)
    elif sys.argv[1] == "gsweep":  # consumed energy vs G, cb h = 0.4 seed 0, damped (same rate as fix)
        c = float(sys.argv[2])
        jobs = [(("cb", 0.4, 0, G), T_LOAD * 0.5 / 0.35, f"_fix_c{c:g}", c, DT_H, 1.5) for G in (10.0, 20.0)]
        with Pool(min(WORKERS, len(jobs))) as p:
            for msg in p.imap_unordered(_run, jobs):
                print(msg, flush=True)
    elif sys.argv[1] == "fix":  # cb seed 0 at every h with one damping rate
        c = float(sys.argv[2])
        jobs = [(("cb", h, 0, 5.0), T_LOAD, f"_fix_c{c:g}", c) for h in (0.14, 0.2, 0.28, 0.4)]
        with Pool(min(WORKERS, len(jobs))) as p:
            for msg in p.imap_unordered(_run, jobs):
                print(msg, flush=True)
    elif sys.argv[1] == "iters":  # cb at the verification substep with n sweeps per substep: iters n h seed
        OUT = RES / "e3x_iters"
        n, h, sd = int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
        print(run(("cb", h, sd, 5.0), tag=f"_it{n}", n_iter=n), flush=True)
    elif sys.argv[1] == "plot":  # figure only, from the stored runs
        report(write=False)
    else:
        report()
