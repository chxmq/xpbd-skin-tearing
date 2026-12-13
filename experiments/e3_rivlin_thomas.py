"""E3 Rivlin-Thomas check: energy release rate of the pure-shear tear strip from the clamp stretch.

A crack in the pure-shear strip (height H, clamped along its long edges) that is far from both ends advances into
material in the homogeneous state F = diag(1, lambda) and leaves relaxed material behind it, so the energy released per
unit crack growth is G_RT = H W(lambda) (Rivlin and Thomas 1953), whatever the loading path of the clamps. For the GOH
membrane of sim/material.py (plane stress, incompressible, lambda_3 = 1/lambda, fibres at langer +/- gamma):
    I1 = 1 + lambda^2 + lambda^-2,   I4_i = (a_i.e_x)^2 + lambda^2 (a_i.e_y)^2,
    E_i = kappa I1 + (1 - 3 kappa) I4_i - 1,
    W = mu/2 (I1 - 3) + sum_i mu k1 / (2 k2) (exp(k2 E_i^2) - 1) [E_i > 0].
G_RT depends on the clamp stretch only, not on the damage bookkeeping.

Steady growth: the tip (largest x of the eroded centroids) crosses the window [XA, XB] in which the elastic energy
release rate of the strip is within 5 % of H W (`elastic`). Rows i_a (last with tip <= XA) and i_b (first with
tip >= XB) bound the crossing, da = tip[i_b] - tip[i_a]. Per run:
  lam_ss    clamp stretch over rows i_a+1..i_b weighted by the tip advance of each row (row value for quasi-static
            rows, row midpoint for dynamic rows)
  G_RT      H W(lambda), weighted the same way
  G_flux    d(W_ext - U) / da         energy given up by the strip per unit growth
  G_c_win   d(D + Er) / da            booked by the damage law
  K_win     dK / da                   kinetic energy (dynamic runs)
  R_win     G_flux - G_c_win - K_win  unbooked
  U_wake    G_RT - G_flux             released according to G_RT but still stored (waves behind the tip)
  G_c       (D + Er)_end / (tip_end - A0), the end-of-run booked energy
A crossing completed within one row is flagged single_step; its in-window resistance change is undefined.

Usage:
  python experiments/e3_rivlin_thomas.py report GLOB [GLOB ...] [--window XA XB] [--out PATH]
      per-run table and group means (seeds pooled) -> PATH.json, PATH.csv, PATH.md
      (default PATH results/rivlin_thomas/report)
  python experiments/e3_rivlin_thomas.py elastic RUN_JSON [RUN_JSON ...] [--lam L ...] [--uniform] [--out PATH]
      elastic G(a) / (H W) of the strip, crack cut progressively along the eroded set of each run, and the window
      on which every profile is within 5 % (default PATH results/rivlin_thomas/elastic)
  python experiments/e3_rivlin_thomas.py qs h seed [--dl DL] [--jump DA] [--G G]
      quasi-static crack-band run of e3_pureshear.py with fine stretch increment DL (default 0.002, as there) and an
      optional jump limit: a load step with d lambda > 0 whose tip advance exceeds DA mm is undone and retried at half
      the increment, down to DL / 64, where it is accepted -> results/rivlin_thomas/rt_qs_*.json
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import copy  # noqa: E402
import csv  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import e3_pureshear as PS  # noqa: E402
from sim.damage import Damage, DamageParams  # noqa: E402
from sim.material import GOH_SKIN, fibre_dirs  # noqa: E402
from sim.mesh import trouser  # noqa: E402
from sim.qs import QS  # noqa: E402

RES = ROOT / "results"
OUT = RES / "rivlin_thomas"
H = PS.H0
XA, XB = 11.0, 33.0          # steady-state window (mm): `elastic --uniform` on the 0-deg lattice, h 0.4 (results/rivlin_thomas/elastic_uniform_h0.4_r0.json)
ALT = (PS.A0 + 3, PS.L - 8)  # 11-32 mm, the window of e3_pureshear.summarise
TOL_EL = 0.05


def W_ps(lam, langer=PS.LANGER, p=GOH_SKIN):
    """Strain energy density (MPa) of the pure-shear state F = diag(1, lam), closed form (see module docstring)."""
    lam = np.asarray(lam, float)
    mu, k1, k2, kap, g = p["mu"], p["k1"], p["k2"], p["kappa"], p["gamma"]
    I1 = 1.0 + lam**2 + lam**-2
    W = 0.5 * mu * (I1 - 3.0)
    for th in (langer + g, langer - g):
        E = kap * I1 + (1.0 - 3.0 * kap) * (np.cos(th) ** 2 + lam**2 * np.sin(th) ** 2) - 1.0
        W = W + np.where(E > 0.0, mu * k1 / (2.0 * k2) * np.expm1(k2 * np.maximum(E, 0.0) ** 2), 0.0)
    return W


def G_rt(lam):
    return H * W_ps(lam)


def solver_of(r):
    q = r["rows"][0]
    return "fem" if "steps" in q else "xpbd" if "K" in q else "qs"


def _crossing(tip, xa, xb):
    ia, ib = np.nonzero(tip <= xa)[0], np.nonzero(tip >= xb)[0]
    return (int(ia[-1]), int(ib[0])) if ia.size and ib.size else None


def analyse(r, window=(XA, XB)):
    """Rivlin-Thomas metrics of one run (keys as in the module docstring; energies per unit length, N/mm)."""
    R = r["rows"]
    col = lambda k: np.array([q.get(k, 0.0) for q in R], float)  # noqa: E731
    lam, tip, W, U, K, D, Er = (col(k) for k in ("lam", "tip", "Wext", "U", "K", "D", "Er"))
    solver, G = solver_of(r), float(r["G"])
    out = dict(solver=solver, variant=r["variant"], h=r["h"], seed=r.get("seed"), rot=r.get("rot"), G=G,
               window=list(window), lam_c=float(PS.lam_c(G)))
    dead = col("n_dead") > 0
    if dead.any():
        out["lam_init"] = float(lam[np.argmax(dead)])
        out["G_RT_init"] = float(G_rt(out["lam_init"]))
    grow = tip[-1] - PS.A0
    out["torn"] = bool(grow > 3.0)
    out["G_c"] = float((D[-1] + Er[-1]) / max(grow, 1e-9)) if out["torn"] else None
    out["unb_end"] = float((W[-1] - U[-1] - K[-1] - D[-1] - Er[-1]) / W[-1])   # share of external work
    out["K_end"] = float(K[-1] / W[-1])
    unb = W - U - K - D - Er
    if solver == "qs" and unb[-1] > 0:   # where the unbooked energy is released: rows with tip advance, > 2h
        d_unb, d_tip = np.diff(np.r_[0.0, unb]), np.diff(np.r_[PS.A0, tip])
        out["unb_adv_share"] = float(d_unb[d_tip > 0].sum() / unb[-1])
        out["unb_jump_share"] = float(d_unb[d_tip > 2 * r["h"]].sum() / unb[-1])
    cr = _crossing(tip, *window)
    out["steady"] = cr is not None
    if cr is None:
        return out
    ia, ib = cr
    k = np.arange(ia + 1, ib + 1)
    da_k = tip[k] - tip[k - 1]
    lam_k = lam[k] if solver == "qs" else 0.5 * (lam[k] + lam[k - 1])
    da = float(tip[ib] - tip[ia])
    out.update(a_from=float(tip[ia]), a_to=float(tip[ib]), n_rows=int(ib - ia), single_step=bool(ib == ia + 1))
    out["lam_ss"] = float((lam_k * da_k).sum() / da)
    out["G_RT"] = float((G_rt(lam_k) * da_k).sum() / da)
    out["G_RT_lam_ss"] = float(G_rt(out["lam_ss"]))
    d = lambda v: float((v[ib] - v[ia]) / da)  # noqa: E731
    out["G_flux"] = d(W - U)
    out["G_c_win"] = d(D + Er)
    out["K_win"] = d(K)
    out["R_win"] = out["G_flux"] - out["G_c_win"] - out["K_win"]
    out["U_wake"] = out["G_RT"] - out["G_flux"]
    if not out["single_step"]:
        i_in = int(np.argmax(tip >= window[0]))
        out["lam_in"], out["lam_out"] = float(lam[i_in]), float(lam[ib])
        out["dG_RT_win"] = float(G_rt(lam[ib]) - G_rt(lam[i_in]))
    if solver == "qs":
        held = np.r_[False, lam[1:] == lam[:-1]][k]
        out["adv_held"] = float(da_k[held].sum() / da)                  # growth share at fixed clamps
        if "stag" in R[0]:
            cap = col("stag")[k] >= r.get("stag_cap", PS.STAG_CAP)
            out["adv_capped"] = float(da_k[cap].sum() / da)
    else:
        t = col("t")
        out["speed"] = float(da / (t[ib] - t[ia]) / 1e3)                 # m/s
    return out


def qs_bounds(r):
    """Quasi-static runs: (trapezoid W_ext error bound over rows with crack advance, mean stretch overshoot of the
    steps that start a crack advance), both in N*mm or N/mm, from the stored rows."""
    R = r["rows"]
    lam, tip, F = (np.array([q[k] for q in R]) for k in ("lam", "tip", "F"))
    dl, dtip, dF = np.diff(lam), np.diff(tip), np.diff(F)
    adv = dtip > 0
    trap = float((0.5 * np.abs(dF[adv]) * dl[adv] * H).sum())
    start = adv & (dl > 0)
    ovs = H * (W_ps(lam[1:][start]) - W_ps(lam[:-1][start]))
    return trap, float(ovs.mean()) if ovs.size else 0.0


def group_key(path):
    p = Path(path).resolve()
    try:
        rel = p.relative_to(RES)
    except ValueError:
        rel = Path(p.name)
    stem = re.sub(r"_s\d+(?=_|$)", "", rel.stem)
    return str(rel.parent / stem) if str(rel.parent) != "." else stem


def load_runs(globs):
    paths = sorted({p for g in globs for p in glob.glob(g)})
    out = []
    for p in paths:
        try:
            r = json.load(open(p))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(r, dict) and r.get("rows") and "tip" in r["rows"][0]:
            out.append((p, r))
    return out


NUM = ("G_c", "G_RT", "lam_ss", "G_flux", "G_c_win", "K_win", "R_win", "U_wake", "unb_end", "K_end", "lam_init",
       "G_RT_init", "dG_RT_win", "speed", "adv_held", "G_RT_alt", "lam_ss_alt", "unb_adv_share", "unb_jump_share",
       "trap_bound", "overshoot", "trap_share", "overshoot_G")
POOL = ("unb_end", "K_end", "sh_booked", "sh_K", "sh_unb", "sh_wake", "unb_adv_share", "unb_jump_share", "trap_share",
        "overshoot_G")


def report(globs, window=(XA, XB), out=OUT / "report"):
    runs = load_runs(globs)
    per, groups = [], {}
    for p, r in runs:
        s = analyse(r, window)
        a = analyse(r, ALT)
        s["G_RT_alt"], s["lam_ss_alt"] = a.get("G_RT"), a.get("lam_ss")
        if s["solver"] == "qs":
            s["trap_bound"], s["overshoot"] = qs_bounds(r)
            s["trap_share"], s["overshoot_G"] = s["trap_bound"] / r["rows"][-1]["Wext"], s["overshoot"] / s["G"]
        if s.get("G_RT"):   # window split as shares of G_RT
            for k, v in (("sh_booked", "G_c_win"), ("sh_K", "K_win"), ("sh_unb", "R_win"), ("sh_wake", "U_wake")):
                s[k] = s[v] / s["G_RT"]
        s["file"] = str(Path(p).resolve().relative_to(ROOT)) if Path(p).resolve().is_relative_to(ROOT) else p
        s["group"] = group_key(p)
        per.append(s)
        groups.setdefault(s["group"], []).append(s)
    gsum = {}
    for g, ss in groups.items():
        e = dict(n=len(ss), n_steady=sum(x["steady"] for x in ss), n_single=sum(x.get("single_step", False) for x in ss),
                 solver=ss[0]["solver"], variant=ss[0]["variant"], h=ss[0]["h"], G=ss[0]["G"])
        for k in NUM:
            v = [x[k] for x in ss if x.get(k) is not None]
            if v:
                e[k] = float(np.mean(v)); e[k + "_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        gsum[g] = e
    # spread of the size means over h within a family (group key with the h token removed)
    fam = {}
    for g, e in gsum.items():
        if "G_RT" in e:
            fam.setdefault(re.sub(r"_h[\d.]+", "", g), {})[e["h"]] = e["G_RT"]
    spread = {f: dict(h=sorted(v), spread=float((max(v.values()) - min(v.values())) / np.mean(list(v.values()))))
              for f, v in fam.items() if len(v) > 1}
    # energy shares pooled over all runs of a family (all sizes and seeds)
    pooled = {}
    for s in per:
        pooled.setdefault(re.sub(r"_h[\d.]+", "", s["group"]), []).append(s)
    pooled = {f: dict(n=len(ss), **{k: float(np.mean([x[k] for x in ss if x.get(k) is not None]))
                                    for k in POOL if any(x.get(k) is not None for x in ss)})
              for f, ss in pooled.items()}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(window=list(window), alt_window=list(ALT), runs=per, groups=gsum, spread_G_RT=spread, pooled=pooled),
              open(out.parent / (out.name + ".json"), "w"), indent=1)
    cols = ["file", "solver", "variant", "h", "seed", "rot", "G", "torn", "G_c", "steady", "single_step", "a_from",
            "a_to", "n_rows", "lam_init", "G_RT_init", "lam_ss", "G_RT", "G_RT_lam_ss", "G_flux", "G_c_win", "K_win",
            "R_win", "U_wake", "lam_in", "lam_out", "dG_RT_win", "unb_end", "K_end", "speed", "adv_held",
            "adv_capped", "trap_bound", "overshoot", "unb_adv_share", "unb_jump_share", "G_RT_alt", "lam_ss_alt"]
    with open(out.parent / (out.name + ".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for s in per:
            w.writerow([s.get(c, "") if s.get(c) is not None else "" for c in cols])
    f = lambda e, k, d=2: f"{e[k]:.{d}f}" if k in e else "-"  # noqa: E731
    lines = [f"# Rivlin-Thomas check, window {window[0]:g}-{window[1]:g} mm (alt {ALT[0]:g}-{ALT[1]:g} mm)", "",
             "Group means over seeds. Energies divided by the prescribed G unless stated; shares of G_RT for the "
             "window split; unb_end, K_end: shares of the external work at the end of the run.", "",
             "| group | n | steady | single | G_c/G | G_RT/G | G_RT/G (alt) | G_RT/G_c | lam_ss | G_flux/G_RT | "
             "G_c_win/G_RT | K_win/G_RT | R_win/G_RT | U_wake/G_RT | unb_end | K_end | speed m/s |",
             "|" + "---|" * 17]
    for g in sorted(gsum):
        e = gsum[g]
        G = e["G"]
        r_ = lambda k: (f"{e[k] / G:.2f}" if k in e else "-")  # noqa: E731
        sh = lambda k: (f"{e[k] / e['G_RT']:.2f}" if k in e and "G_RT" in e else "-")  # noqa: E731
        ratio = f"{e['G_RT'] / e['G_c']:.2f}" if "G_RT" in e and "G_c" in e else "-"
        lines.append(f"| {g} | {e['n']} | {e['n_steady']} | {e['n_single']} | {r_('G_c')} | {r_('G_RT')} | "
                     f"{r_('G_RT_alt')} | {ratio} | {f(e, 'lam_ss', 4)} | {sh('G_flux')} | {sh('G_c_win')} | "
                     f"{sh('K_win')} | {sh('R_win')} | {sh('U_wake')} | {f(e, 'unb_end')} | {f(e, 'K_end')} | "
                     f"{f(e, 'speed', 0)} |")
    lines += ["", "Spread of the size means of G_RT ((max - min) / mean):", ""]
    lines += [f"- {k}: {v['spread'] * 100:.1f}% over h = {', '.join(f'{x:g}' for x in v['h'])}"
              for k, v in sorted(spread.items())]
    lines += ["", "Energy shares pooled over all runs of a family (mean over runs). unb_end, K_end: shares of the external "
              "work at the end of the run; booked, K, unbooked, wake: window split as shares of G_RT; adv, jump: shares "
              "of the end-of-run unbooked energy released in rows with tip advance > 0 and > 2h; trap: trapezoid bound "
              "on the W_ext error over rows with advance, share of W_ext; overshoot: mean H dW per load step that starts "
              "an advance, over G.", "",
              "| family | n | unb_end | K_end | booked | K | unbooked | wake | adv | jump | trap | overshoot |",
              "|" + "---|" * 12]
    for k in sorted(pooled):
        e = pooled[k]
        lines.append(f"| {k} | {e['n']} | " + " | ".join(f(e, q, 3) for q in POOL) + " |")
    (out.parent / (out.name + ".md")).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return per, gsum, spread


# ---------------------------------------------------------------- elastic strip-length check
def _mesh(r):
    X, T = trouser(PS.L, PS.H0, PS.A0, h=r["h"], band=1.5, seed=r.get("seed") or 0, lattice=r.get("rot"))
    return X, T


def elastic_profile(r, lams=(1.18, 1.25), step=0.5, span=4.0, uniform=False):
    """-dU/da at fixed clamps of the undamaged strip, the crack cut along the run's eroded set (elements with
    centroid x <= a removed), from a least-squares slope of U against the cut tip over the cuts within span/2 of a
    (truncated at the ends of the cut range), divided by H W(lam). uniform: cut the elements with centroid
    0 < y < h instead of the eroded set (one element row on the 0-deg lattice: a cut of constant width)."""
    X, T = _mesh(r)
    m = len(T)
    qs = QS(X, T, fibre_dirs(PS.LANGER, GOH_SKIN["gamma"], m), GOH_SKIN)
    c = X[T].mean(1)
    dead = np.zeros(m, bool)
    if uniform:
        dead = (c[:, 1] > 0.0) & (c[:, 1] < r["h"]) & (c[:, 0] > PS.A0) & (c[:, 0] < PS.L - 2.0)
    else:
        dead[[int(np.argmin(((c - q) ** 2).sum(1))) for q in np.reshape(r["dead_xy"], (-1, 2))]] = True
    top, bot = X[:, 1] > PS.H0 / 2 - 1e-9, X[:, 1] < -PS.H0 / 2 + 1e-9
    fixed = np.repeat(top | bot, 2)
    sm, sf = np.ones(m), np.ones((m, 2))
    cuts = np.arange(PS.A0, min(c[dead, 0].max(), PS.L - 6.0 + span / 2) + 1e-9, step)
    prof = {}
    for lam in lams:
        x = X.copy()
        alive = ~(dead & (c[:, 0] <= cuts[0]))
        for lm in np.r_[np.arange(1.01, lam, 0.01), lam]:   # clamp ramp to the first cut, as in the runs
            x[:, 1] = X[:, 1] * lm
            x, nit, ok = qs.solve(x, fixed, sm, sf, alive, maxit=200)
        tips, Us = [], []
        for a in cuts:
            alive = ~(dead & (c[:, 0] <= a))
            x, nit, ok = qs.solve(x, fixed, sm, sf, alive, maxit=200)
            cut = dead & ~alive
            tips.append(float(c[cut, 0].max()) if cut.any() else PS.A0)
            Us.append(float(qs.energy_grad(x, sm, sf, alive)[0]) if ok else np.nan)   # not converged: left out
        tips, Us = np.array(tips), np.array(Us)
        g = []
        for a in cuts:
            sel = (np.abs(tips - a) <= span / 2) & np.isfinite(Us)
            g.append(float(-np.polyfit(tips[sel], Us[sel], 1)[0] / G_rt(lam))
                     if sel.sum() >= 3 and np.ptp(tips[sel]) >= span / 4 else None)
        prof[f"{lam:g}"] = dict(a=cuts.tolist(), tip=tips.tolist(), U=[u if np.isfinite(u) else None for u in Us], ratio=g)
    return prof


def window_from(profiles, lo=PS.A0, hi=PS.L - 6.0, tol=TOL_EL):
    """Largest interval of cut positions in [lo, hi] on which every profile ratio is within tol of 1."""
    grid = None
    for pr in profiles:
        for v in pr.values():
            ok = {round(a, 3) for a, g in zip(v["a"], v["ratio"]) if g is not None and abs(g - 1) <= tol}
            grid = ok if grid is None else grid & ok
    pts = sorted(a for a in (grid or ()) if lo <= a <= hi)
    best, cur = (None, None), []
    for a in pts:
        cur = cur + [a] if cur and abs(a - cur[-1] - 0.5) < 1e-6 else [a]
        if best[0] is None or cur[-1] - cur[0] > best[1] - best[0]:
            best = (cur[0], cur[-1])
    return best


# ---------------------------------------------------------------- quasi-static reruns (load-step options)
def run_qs(h, seed, G=5.0, dl_fine=0.002, jump=None, out_dir=OUT):
    """Crack-band ('cb') run of e3_pureshear.run with the fine stretch increment dl_fine and the optional jump limit
    (module docstring); with dl_fine = 0.002 and jump = None it repeats e3_pureshear.run."""
    t_wall, t_cpu = time.perf_counter(), time.process_time()
    L, H0, A0 = PS.L, PS.H0, PS.A0
    X, T = trouser(L, H0, A0, h=h, band=1.5, seed=seed)
    m = len(T)
    A = fibre_dirs(PS.LANGER, GOH_SKIN["gamma"], m)
    qs = QS(X, T, A, GOH_SKIN)
    c = X[T].mean(1)
    zone = (c[:, 0] > A0 - 1.0) & (c[:, 0] < L - 2.0) & (np.abs(c[:, 1]) < PS.BAND)
    pd = DamageParams(E0=PS.E0, c0=PS.C0, Gf=G, instant=False, dd_max=1.0, band=1.0, budget=False)
    dmg = Damage(X, T, A, GOH_SKIN, pd, zone=zone, e0_scale=None)
    top, bot = X[:, 1] > H0 / 2 - 1e-9, X[:, 1] < -H0 / 2 + 1e-9
    fixed = np.zeros((len(X), 2), bool)
    fixed[top | bot] = True
    fixed = fixed.ravel()
    x = X.copy()
    rows, lam, Wext, Fprev = [], 1.0, 0.0, 0.0
    lc = PS.lam_c(G)
    held, n_cut, n_forced = 0, 0, 0
    tip_of = lambda: float(c[~dmg.alive, 0].max()) if (~dmg.alive).any() else A0  # noqa: E731
    while lam < 1.6:
        dl = 0.01 if lam < lc - 0.12 else dl_fine
        if PS.HOLD and rows and rows[-1]["stag"] == PS.STAG_CAP and held < 60:
            dl, held = 0.0, held + 1
        else:
            held = 0
        while True:
            if jump and dl > 0:
                saved = (x.copy(), copy.deepcopy(dmg), lam, tip_of())
            x[:, 1] += dl * H0 * (X[:, 1] / H0) * (~(top | bot))
            lam += dl
            x[top, 1] = X[top, 1] * lam
            x[bot, 1] = X[bot, 1] * lam
            for it in range(PS.STAG_CAP):
                s_m, s_f, alive = dmg.factors()
                x, nit, ok = qs.solve(x, fixed, s_m, s_f, alive)
                d0 = dmg.d_f.copy()
                dmg.update(qs.element_F(x), qs.area)
                if np.abs(dmg.d_f - d0).max() < 1e-3:
                    break
            if jump and dl > 0 and tip_of() - saved[3] > jump:
                if dl > dl_fine / 64 * (1 + 1e-9):
                    x, dmg, lam = saved[0], saved[1], saved[2]
                    dl, n_cut = dl / 2, n_cut + 1
                    continue
                n_forced += 1
            break
        s_m, s_f, alive = dmg.factors()
        f = qs.internal_force(x, s_m, s_f, alive)
        Fy = f[top, 1].sum()
        Wext += 0.5 * (Fy + Fprev) * dl * H0
        Fprev = Fy
        U = qs.energy_grad(x, s_m, s_f, alive)[0]
        dead = ~dmg.alive
        tip = float(c[dead, 0].max()) if dead.any() else A0
        rows.append(dict(lam=lam, F=Fy, Wext=Wext, U=U, D=dmg.dissipated, Er=dmg.eroded, tip=tip,
                         n_dead=int(dead.sum()), stag=it + 1, dl=dl))
        if tip > L - 6.0:
            break
    out = dict(variant="cb", h=h, seed=seed, G=G, m=m, lam_c=lc, rows=rows, stag_cap=PS.STAG_CAP, dl_fine=dl_fine,
               jump=jump, n_cut=n_cut, n_forced=n_forced, dead_xy=c[~dmg.alive].tolist(),
               wall=time.perf_counter() - t_wall, cpu=time.process_time() - t_cpu)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"rt_qs_cb_h{h:g}_s{seed}_G{G:g}_dl{dl_fine:g}" + (f"_j{jump:g}" if jump else "") + ".json"
    json.dump(out, open(out_dir / name, "w"))
    return out_dir / name


def _opt(args, flag, n=1, conv=float):
    if flag not in args:
        return None
    i = args.index(flag)
    v = [conv(a) for a in args[i + 1:i + 1 + n]] if n else []
    del args[i:i + 1 + n]
    return v


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "report":
        win = _opt(args, "--window", 2) or (XA, XB)
        out = _opt(args, "--out", 1, str)
        report(args, tuple(win), Path(out[0]) if out else OUT / "report")
    elif cmd == "elastic":
        out = _opt(args, "--out", 1, str)
        uniform = _opt(args, "--uniform", 0) is not None
        lams = (1.18, 1.25)
        if "--lam" in args:
            i = args.index("--lam")
            j = next((k for k in range(i + 1, len(args)) if args[k].startswith("--") or args[k].endswith(".json")),
                     len(args))
            lams = tuple(float(a) for a in args[i + 1:j])
            del args[i:j]
        profs = {}
        for p in args:
            r = json.load(open(p))
            profs[str(Path(p).resolve().relative_to(ROOT))] = elastic_profile(r, lams, uniform=uniform)
            for lam, v in profs[str(Path(p).resolve().relative_to(ROOT))].items():
                print(p, lam, " ".join(f"{a:g}:{g:.3f}" for a, g in zip(v["a"], v["ratio"]) if g is not None),
                      flush=True)
        win = window_from(profs.values())
        print("window within", TOL_EL, ":", win)
        out = Path(out[0]) if out else OUT / "elastic"
        out.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(lams=lams, tol=TOL_EL, uniform=uniform, window=win, profiles=profs), open(out.parent / (out.name + ".json"), "w"),
                  indent=1)
    elif cmd == "qs":
        if PS.ONSET_E2:  # writes under the names of the ONSET_E3_E6 runs
            sys.exit("e3_rivlin_thomas.py qs runs the ONSET_E3_E6 parameters; unset E3_ONSET")
        dl = (_opt(args, "--dl") or [0.002])[0]
        jump = (_opt(args, "--jump") or [None])[0]
        G = (_opt(args, "--G") or [5.0])[0]
        print(run_qs(float(args[0]), int(args[1]), G=G, dl_fine=dl, jump=jump))
    else:
        raise SystemExit(__doc__)
