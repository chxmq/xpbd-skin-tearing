"""Remedies for the crack band in dynamic XPBD (E3x), with the quasi-static (E3) counterpart of R1.

R1 = per-family erosion with an energy budget (DamageParams.budget), R2 = bounded damage rate (DamageParams.tau_c);
both in sim/damage.py, default off. R2 sets an internal length l = C_WAVE * tau_c, with C_WAVE the longitudinal wave
speed along the load axis y (normal to the crack, across the band) of the undamaged membrane in the far-field
pure-shear state at the critical stretch lam_c(G = 5): sqrt(A_yyyy / rho), A = d2 psi / dF dF (wave_speed(): 310.5 m/s;
C_WAVE is that value rounded). Everything else as e3_xpbd.run / e3_pureshear.run with their defaults (G = 5 N/mm).

Two stages, each fixed before its runs (9 Dec 2026):
- screen (results/e3_remedies/screen/): baseline, R1, R2 and R1 + R2 at l = 0.6, 1.2, 2.4 mm, XPBD at h = 0.4 and
  0.2 mm, seed 0; quasi-static R1 at 0.6 and 0.4 mm. Selection rule: among configurations whose crack passes the
  measuring window at both sizes, those within 5 points of the smallest S = |G_c(0.2) - G_c(0.4)| / mean are tied;
  among them the smallest |ln B| (B = eroded band thickness in element widths at 0.2 mm over that at 0.4 mm; ties
  within 0.1), then one mechanism before two, then the smaller l. Chosen: R1 + R2, l = 1.2 mm (CHOSEN).
- full (results/e3_remedies/): CHOSEN at h = 0.6, 0.4, 0.28, 0.2, 0.14 mm, seeds 0-2; T_load x 2 at 0.6 and 0.4 mm
  (seed 0; R2 makes the toughness rate dependent, so this is reported, not judged); quasi-static R1 at 0.6, 0.4,
  0.2 mm, seeds 0-2. Success criteria, fixed after the screening and before the first full run:
  P1: spread (max - min) / mean of the per-size mean G_c/G below 21.8 % (the 1/h threshold's spread, n = 3) and
      every run tears through the window, none excluded;
  P2: at h = 0.6, 0.4 and 0.2 mm the mean XPBD G_c/G within +-15 % of the mean quasi-static R1 G_c/G.
  Full-study runs that repeat a screening run must be bit-identical to it (checked by `report full`).
- factorial (results/e3_remedies/): R1 alone and R2 alone (l = 1.2 mm) as the full study's XPBD runs (h = 0.6-0.14 mm,
  seeds 0-2), the screening runs at 0.4 and 0.2 mm (seed 0) reused; with the stored E3x crack band (baseline) and CHOSEN
  a 2 x 2 at five sizes x 3 meshes. `report factorial`: G_c/G and G_dmg/G per size, spread, band thickness, crack
  speed, tearing, energy balance over time (seed 0, h = 0.4 and 0.2 mm; figs/e3x_energy_balance.pdf). Reported, not
  judged: no criteria were set for it.
Usage: python experiments/e3_remedies.py jobs screen|full|factorial  (one job per line, longest first)
       python experiments/e3_remedies.py one <stage> xpbd <config> <h> <seed> [T_load factor]
                                         | one <stage> qs <variant> <h> <seed>
       python experiments/e3_remedies.py report screen|full|factorial
Run jobs detached, e.g. jobs full > j.txt; nohup xargs -P 4 -L 1 python3 experiments/e3_remedies.py one < j.txt
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import e3_pureshear as PS, e3_xpbd as X  # noqa: E402

OUT = ROOT / "results" / "e3_remedies"
DIRS = {"screen": OUT / "screen", "full": OUT}
C_WAVE = 3.10e5          # mm/s (wave_speed() = 3.105e5)
L_R2 = (0.6, 1.2, 2.4)   # mm: R2 internal lengths screened (1, 2, 4 x the coarsest element size of the study)
CONFIGS = {"base": {}, "r1": dict(budget=True)}
for _l in L_R2:
    CONFIGS[f"r2l{_l:g}"] = dict(tau_c=_l / C_WAVE)
    CONFIGS[f"r1r2l{_l:g}"] = dict(budget=True, tau_c=_l / C_WAVE)
SCREEN_H, FULL_H = (0.4, 0.2), (0.6, 0.4, 0.28, 0.2, 0.14)
CHOSEN = "r1r2l1.2"      # by the selection rule above, from the screening
FACTORIAL = ("base", "r1", "r2l1.2", CHOSEN)  # 2 x 2: neither, R1, R2, both (report factorial)
P1_MAX, P2_MAX = 0.218, 0.15  # success criteria (see above)


def wave_speed(lam=None, rho=X.RHO, eps=1e-4):
    """Longitudinal wave speed along y (mm/s) in pure shear F = diag(1, lam), from the tangent A_yyyy."""
    from sim.material import GOH_SKIN, energy_parts, fibre_dirs
    lam = PS.lam_c(5.0) if lam is None else lam
    A = fibre_dirs(PS.LANGER, GOH_SKIN["gamma"], 1)
    W = lambda l: sum(float(np.sum(e)) for e in energy_parts(np.array([[[1.0, 0.0], [0.0, l]]]), A, GOH_SKIN)[:2])
    return np.sqrt((W(lam + eps) - 2 * W(lam) + W(lam - eps)) / eps ** 2 / rho)


def jobs(which, cfg=CHOSEN):
    if which == "screen":
        J = [("xpbd", c, h, 0) for c in CONFIGS for h in SCREEN_H] + [("qs", "cbr1", h, 0) for h in (0.6, 0.4)]
    elif which == "factorial":  # each option alone, as the full study's XPBD runs; identical screening runs reused
        J = [("xpbd", c, h, s) for c in FACTORIAL[1:3] for h in FULL_H for s in (0, 1, 2)
             if not (DIRS["screen"] / f"e3x_cb_h{h:g}_s{s}_G5_{c}.json").exists()]
        which = "full"
    else:
        J = [("xpbd", cfg, h, s) for h in FULL_H for s in (0, 1, 2)]
        if CONFIGS[cfg].get("tau_c"):  # R2 makes the toughness rate dependent: loading-rate check, T_load x 2
            J += [("xpbd", cfg, h, 0, 2) for h in (0.6, 0.4)]
        if CONFIGS[cfg].get("budget"):
            J += [("qs", "cbr1", h, s) for h in (0.6, 0.4, 0.2) for s in (0, 1, 2)]
    cost = lambda j: (30.0 if j[0] == "qs" else 1.0) * (j[4] if len(j) > 4 else 1) / j[2] ** 2.5  # rough: QS at 0.2 mm ~ 2 h, XPBD ~ 10 min
    return [(which,) + j for j in sorted(J, key=cost, reverse=True)]


def one(stage, kind, cfg, h, seed, tf=None):
    h, seed = float(h), int(seed)
    X.OUT = PS.OUT = DIRS[stage]
    if kind == "xpbd":
        tag, T = (f"_{cfg}", X.T_LOAD) if tf is None else (f"_{cfg}_T{float(tf):g}x", X.T_LOAD * float(tf))
        print(X.run(("cb", h, seed, 5.0), T_load=T, tag=tag, pd_kw=CONFIGS[cfg]), flush=True)
    else:
        print(PS.run((cfg, h, seed, 5.0)), flush=True)


def window_budget(r, x0=11.0, x1=32.0):
    """Eroded elements with centroid in the measuring window: dissipated share of the started families' budgets
    (sum A D_i / sum A g_i) and the mean of the smaller d at erosion; halo (whole run): share of the damage
    dissipation spent in elements that were never removed."""
    c = np.array(r["dead_xy"]).reshape(-1, 2)
    sel = (c[:, 0] > x0) & (c[:, 0] < x1)
    a, D, g = np.array(r["area_dead"])[sel], np.array(r["Df_dead"])[sel], np.array(r["g_dead"])[sel]
    on = np.isfinite(g)
    D_dead = float((np.array(r["area_dead"])[:, None] * np.array(r["Df_dead"]).reshape(-1, 2)).sum())
    out = dict(halo=1.0 - D_dead / r["rows"][-1]["D"],  # share of the damage dissipation in never-removed elements
               spent=float((a[:, None] * D)[on].sum() / (a[:, None] * g)[on].sum()) if on.any() else np.nan)
    if "d_dead" in r:
        out["d_min_mean"] = float(np.array(r["d_dead"]).reshape(-1, 2)[sel].min(1).mean())
    return out


def xrow(p):
    r = json.load(open(p))
    s = X.metrics(r)
    q = r["rows"][-1]
    return dict(cfg=Path(p).stem.split("G5_")[1], h=r["h"], seed=r["seed"], Gc=s.get("G_end", np.nan) / 5,
                Gdmg=s.get("G_dmg", np.nan) / 5, band_mm=s["band_mm"], band_h=s["band_mm"] / r["h"],
                lam20=s["lam_tip20"], resid=s.get("budget_resid", np.nan), K=s.get("K_end_over_Wext", np.nan),
                tip=q["tip"], lam_end=q["lam"], n_dead=q["n_dead"], off_alive=len(r.get("off_alive_xy", [])),
                wall=r.get("wall", np.nan), cpu=r.get("cpu", np.nan), Er_share=q["Er"] / (q["D"] + q["Er"]),
                **window_budget(r))


def qrow(p):
    from experiments.e3_mechanism import e3_run
    r, m = json.load(open(p)), e3_run(Path(p))
    s = PS.summarise(r) or {}
    q = r["rows"][-1]
    return dict(variant=r["variant"], h=r["h"], seed=r["seed"], Gc=m["Gc_over_G"], Gdmg=s.get("G_dmg", np.nan) / 5,
                band_w=m["band_widths"], lost=m["lost_over_G"], tip=q["tip"], n_dead=q["n_dead"],
                Er_share=q["Er"] / (q["D"] + q["Er"]), off_alive=len(r.get("off_alive_xy", [])),
                wall=r.get("wall", np.nan), cpu=r.get("cpu", np.nan), **(window_budget(r) if "Df_dead" in r else {}))


def fmt(v):
    return v if isinstance(v, str) else "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else \
        f"{v:.4g}" if isinstance(v, float) else str(v)


def table(rows, cols):
    return ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + \
           ["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows]


def repro_check(which):
    """Runs that repeat another run, compared in every row, the eroded set and the run counters: the baseline (default
    options) against the stored E3x run, and (full) the full-study runs that repeat a screening run."""
    d, out = DIRS[which], []
    pairs = [(p, ROOT / "results" / Path(p).name.replace("_base", "")) for p in glob.glob(str(d / "e3x_*_base.json"))]
    if which == "full":
        pairs += [(p, DIRS["screen"] / Path(p).name) for p in glob.glob(str(d / "e3*.json"))
                  if (DIRS["screen"] / Path(p).name).exists()]
    for p, q in sorted(pairs):
        a, b = json.load(open(p)), json.load(open(q))
        keys = [k for k in ("rows", "dead_xy", "d_dead", "damaged_alive_xy", "substeps", "inverted", "oversized", "m")
                if k in b]
        same = [k for k in keys if a[k] == b[k]]
        out.append(f"- {Path(p).relative_to(ROOT)} vs {q.relative_to(ROOT)}: "
                   + ("bit-identical" if same == keys else "DIFFERENT in " + ", ".join(set(keys) - set(same)))
                   + f" ({', '.join(keys)}; {len(b['rows'])} rows)")
    return out


def criteria(xr, qr, cfg=CHOSEN):
    """P1: spread of the per-size mean G_c/G over the five sizes (n = 3 each) < P1_MAX, every run torn through the
    window. P2: at h = 0.6, 0.4, 0.2 the mean XPBD G_c/G within P2_MAX of the mean quasi-static (R1) G_c/G.
    Returns the report lines and the values (also written to report_full.json)."""
    X_ = [r for r in xr if r["cfg"] == cfg]
    g = {h: [r["Gc"] for r in X_ if r["h"] == h] for h in FULL_H}
    gd = {h: [r["Gdmg"] for r in X_ if r["h"] == h] for h in FULL_H}
    bh = {h: np.mean([r["band_h"] for r in X_ if r["h"] == h]) for h in FULL_H if g[h]}
    complete = all(len(v) == 3 for v in g.values())
    tore = all(r["tip"] > 32 and np.isfinite(r["Gdmg"]) for r in X_)
    mu = {h: np.mean(v) for h, v in g.items() if v}
    sp = (max(mu.values()) - min(mu.values())) / np.mean(list(mu.values())) if len(mu) > 1 else np.nan
    mud = {h: np.mean(v) for h, v in gd.items() if v}
    spd = (max(mud.values()) - min(mud.values())) / np.mean(list(mud.values())) if len(mud) > 1 else np.nan
    q = {h: [r["Gc"] for r in qr if r["variant"] == "cbr1" and r["h"] == h] for h in (0.6, 0.4, 0.2)}
    gap = {h: mu[h] / np.mean(q[h]) - 1 for h in q if q[h] and h in mu}
    p1 = bool(complete and tore and sp < P1_MAX)
    p2 = len(gap) == 3 and all(len(q[h]) == 3 for h in q) and all(abs(v) <= P2_MAX for v in gap.values())
    rate = {r["h"]: (s["Gc"], r["Gc"]) for r in xr if r["cfg"] == f"{cfg}_T2x"
            for s in X_ if (s["h"], s["seed"]) == (r["h"], r["seed"])}  # T_load x 2 against the same mesh
    from scipy.stats import linregress, t as tdist
    lh = [(np.log(r["h"]), r["Gc"]) for r in X_]
    if len(lh) > 2:  # G_c/G against ln h, all runs; change from h = 0.6 to 0.14 mm with its 95 % CI
        fit = linregress(*zip(*lh))
        k, hw = np.log(0.14 / 0.6), tdist.ppf(0.975, len(lh) - 2) * fit.stderr
        sl = (k * fit.slope, k * (fit.slope + hw), k * (fit.slope - hw))
        slope = f"; ln h slope: change 0.6 -> 0.14 mm = {sl[0]:+.3f} (95 % CI {sl[1]:+.3f} to {sl[2]:+.3f}), n = {len(lh)}"
    else:
        sl, slope = None, ""
    lines = [f"- configuration {cfg}; runs per size: " + ", ".join(f"{h:g}: {len(v)}" for h, v in g.items())
             + ("" if complete else " (INCOMPLETE)"),
             f"- P1: spread of mean G_c/G = {100 * sp:.1f} % (limit {100 * P1_MAX:.1f} %), every run tore: {tore} -> "
             + ("PASS" if p1 else "FAIL"),
             f"  (below 10 %, the quasi-static E3 bar: {'yes' if sp < 0.10 else 'no'})",
             "- P2: XPBD / quasi-static R1 - 1 = " + ", ".join(f"h = {h:g}: {100 * v:+.1f} %" for h, v in gap.items())
             + f" (limit +-{100 * P2_MAX:.0f} %) -> " + ("PASS" if p2 else "FAIL"),
             f"- secondary: G_dmg/G spread {100 * spd:.1f} %; band thickness (element widths) by h: "
             + ", ".join(f"{h:g}: {v:.2f}" for h, v in bh.items()) + slope,
             "- loading rate (T_load x 2, seed 0; reported, not judged): G_c/G "
             + ", ".join(f"h = {h:g}: {a:.3f} -> {b:.3f} ({100 * (b / a - 1):+.1f} %)" for h, (a, b) in rate.items())]
    vals = dict(cfg=cfg, n=[len(v) for v in g.values()], spread=sp, tore=tore, p1=p1, p2=bool(p2), gap=gap,
                spread_dmg=spd, band_h=bh, slope=sl, rate=rate, qs_r1={h: (np.mean(v), np.std(v, ddof=1))
                                                                         for h, v in q.items() if len(v) > 1})
    return lines, vals


def report(which):
    d = DIRS[which]
    pat = f"e3x_cb_h*_G5_{CHOSEN}*.json" if which == "full" else "e3x_cb_h*_G5_*.json"  # factorial runs: report factorial
    xr = [xrow(p) for p in sorted(glob.glob(str(d / pat)))]
    qr = [qrow(p) for p in sorted(glob.glob(str(d / "e3_ps_*_G5.json")))]
    qref = {(r["h"], r["seed"]): qrow(p) for p in glob.glob(str(ROOT / "results" / "e3_ps_cb_h*_G5.json"))
            for r in [json.load(open(p))]}  # stored quasi-static crack band
    q1 = {(r["h"], r["seed"]): r for r in qr if r["variant"] == "cbr1"}
    for r in xr:
        k = (r["h"], r["seed"])
        r["Gdmg_vs_QS"] = r["Gdmg"] / qref[k]["Gdmg"] - 1 if k in qref else np.nan
        r["Gc_vs_QS"] = r["Gc"] / qref[k]["Gc"] - 1 if k in qref else np.nan
        r["Gc_vs_QSr1"] = r["Gc"] / q1[k]["Gc"] - 1 if k in q1 else np.nan
    L = [f"# E3x / E3 remedy runs ({which}), generated by experiments/e3_remedies.py report", "",
         f"C_WAVE = {C_WAVE:g} mm/s (wave_speed() = {wave_speed():.4g} mm/s); tau_c = l / C_WAVE. "
         "wall, cpu: s per run (wall includes any time the machine was suspended).", "",
         "## XPBD (E3x crack band, G = 5)", ""]
    L += table(xr, ["cfg", "h", "seed", "Gc", "Gdmg", "Gc_vs_QS", "Gc_vs_QSr1", "Gdmg_vs_QS", "band_mm", "band_h",
                    "spent", "d_min_mean", "halo", "Er_share", "off_alive", "lam20", "resid", "K", "tip", "lam_end", "n_dead",
                    "wall", "cpu"])
    L += ["", "## Quasi-static (E3): remedy runs and the stored crack band on the same meshes", ""]
    qall = qr + [qref[k] for k in sorted(qref) if k in {(r["h"], r["seed"]) for r in qr}]
    L += table(qall, ["variant", "h", "seed", "Gc", "Gdmg", "band_w", "lost", "spent", "halo", "Er_share", "off_alive", "tip",
                      "n_dead", "wall", "cpu"])
    by = {}
    for r in xr:
        by.setdefault(r["cfg"], {}).setdefault(r["h"], []).append(r)
    L += ["", "## Per configuration: mean G_c/G by h (n) and spread = (max - min) / mean of the per-size means", ""]
    hs = sorted({r["h"] for r in xr}, reverse=True)
    L += ["| cfg | " + " | ".join(f"h = {h:g}" for h in hs) + " | spread | all tore |", "|---|" + "---|" * (len(hs) + 2)]
    summ = {}
    for cfg, g in by.items():
        mu = {h: np.mean([r["Gc"] for r in v]) for h, v in g.items()}
        sd = {h: np.std([r["Gc"] for r in v], ddof=1) if len(v) > 1 else np.nan for h, v in g.items()}
        sp = (max(mu.values()) - min(mu.values())) / np.mean(list(mu.values())) if len(mu) > 1 else np.nan
        tore = all(r["tip"] > 32 and np.isfinite(r["Gdmg"]) for v in g.values() for r in v)
        summ[cfg] = dict(spread=sp, tore=tore, mu=mu, sd=sd)
        L.append(f"| {cfg} | " + " | ".join(f"{mu[h]:.3f}" + (f" +- {sd[h]:.3f}" if np.isfinite(sd.get(h, np.nan))
                                                                else "") + f" ({len(g[h])})" if h in g else "-"
                                             for h in hs) + f" | {100 * sp:.1f} % | {tore} |")
    res = dict(x=xr, q=qall, summary=summ)
    if which == "full":
        lines, res["criteria"] = criteria(xr, qr)
        L += ["", "## Success criteria (fixed before the full study)", ""] + lines
    L += ["", "## Repeated runs", ""] + repro_check(which)
    md = "\n".join(L) + "\n"
    (d / f"report_{which}.md").write_text(md)
    json.dump(res, open(d / f"report_{which}.json", "w"), indent=1, default=float)
    print(md)


EB_H = (0.4, 0.2)  # energy balance over time: seed 0 of each factorial configuration at these sizes


def fpath(cfg, h, s):
    """Stored run of a factorial cell: the E3x crack band (base), else the full-study run, else the identical screening
    run (same settings and mesh; jobs factorial does not repeat it)."""
    name = f"e3x_cb_h{h:g}_s{s}_G5"
    if cfg == "base":
        return ROOT / "results" / f"{name}.json", "E3x"
    for st in ("full", "screen"):
        if (DIRS[st] / f"{name}_{cfg}.json").exists():
            return DIRS[st] / f"{name}_{cfg}.json", st
    return None, None


def band_widths(r):
    """Eroded band thickness in projected element widths (as band_widths in e3_mechanism.py): sum over eroded elements
    of A_e / w_e, w_e = extent along the load axis y, over the crack growth; centroids matched on the regenerated mesh."""
    from scipy.spatial import cKDTree
    from sim.damage import projected_width
    from sim.mesh import trouser
    Xm, T = trouser(PS.L, PS.H0, PS.A0, h=r["h"], band=1.5, seed=r["seed"])
    P = Xm[T]
    area = 0.5 * np.abs((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1])
                        - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1]))
    dist, idx = cKDTree(P.mean(1)).query(np.array(r["dead_xy"]).reshape(-1, 2))
    if not len(idx) or dist.max() > 1e-6:  # mesh no longer the run's mesh
        return np.nan
    return (area[idx] / projected_width(Xm, T[idx], np.tile([0.0, 1.0], (len(idx), 1)))).sum() / (r["rows"][-1]["tip"] - PS.A0)


def frow(cfg, h, s):
    p, src = fpath(cfg, h, s)
    if p is None:
        return None
    r = json.load(open(p))
    m, R = X.metrics(r), r["rows"]
    t, tip = np.array([q["t"] for q in R]), np.array([q["tip"] for q in R])
    i, j = np.argmax(tip >= 11.0), np.argmax(tip >= 32.0)  # first rows with the tip past the window's ends
    tore = bool(tip[-1] > 32 and np.isfinite(m.get("G_dmg", np.nan)))
    return dict(cfg=cfg, h=r["h"], seed=r["seed"], src=src, Gc=m.get("G_end", np.nan) / r["G"],
                Gdmg=m.get("G_dmg", np.nan) / r["G"], band_w=band_widths(r),
                v=(tip[j] - tip[i]) / (t[j] - t[i]) / 1e3 if tore else np.nan,
                # rows are equally spaced in t: time while advancing = (t[j] - t[i]) x share of rows with growth
                v_run=(tip[j] - tip[i]) / (t[j] - t[i]) / np.mean(np.diff(tip[i:j + 1]) > 0) / 1e3 if tore else np.nan,
                resid=m.get("budget_resid", np.nan), K=m.get("K_end_over_Wext", np.nan), tore=tore)


def spread(mu):
    v = list(mu.values())
    return (max(v) - min(v)) / np.mean(v) if len(v) > 1 else np.nan


def energy_balance(names):
    """W_ext = U + K + D + eroded + D_damp + residual over time, seed 0 at EB_H. D_damp = 0: no velocity damping in these
    runs (c_damp = 0); XPBD's own numerical dissipation is not stored as a term and stays in the residual, with the
    quadrature error of W_ext. One CSV per run in results/e3_remedies/energy/, figure figs/e3x_energy_balance.pdf."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.figstyle import C1, C2, C3, W2, panel_labels
    cols, out, runs = ["t", "lam", "tip", "Wext", "U", "K", "D", "Er"], [], {}
    (OUT / "energy").mkdir(parents=True, exist_ok=True)
    for cfg in FACTORIAL:
        for h in EB_H:
            p, src = fpath(cfg, h, 0)
            r = json.load(open(p))
            assert r.get("c_damp", 0.0) == 0.0
            a = np.array([[q[c] for c in cols] for q in r["rows"]])
            res = a[:, 3] - a[:, 4:].sum(1)
            np.savetxt(OUT / "energy" / f"e3x_energy_{cfg}_h{h:g}_s0.csv", np.c_[a, 0 * res, res],
                       fmt="%.6g", delimiter=",", header=",".join(cols + ["D_damp", "resid"]), comments="")
            runs[(cfg, h)] = a, res
            tip, W = a[:, 2], a[:, 3]
            i, j = np.argmax(tip >= 11.0), np.argmax(tip >= 32.0)
            pre = (a[:, 6] == 0) & (a[:, 1] >= 1.02)  # loaded, before any damage
            out.append(dict(cfg=cfg, h=h, src=src, **{k: a[-1, c] / W[-1] for k, c in (("U", 4), ("K", 5), ("D", 6),
                                                                                        ("Er", 7))},
                            D_damp=0.0, resid=res[-1] / W[-1], resid_pre=res[pre][-1] / W[pre][-1] if pre.any() else np.nan,
                            booked_rate=(a[j, 6] + a[j, 7] - a[i, 6] - a[i, 7]) / (tip[j] - tip[i]) / r["G"],
                            resid_rate=(res[j] - res[i]) / (tip[j] - tip[i]) / r["G"]))
    terms = [(4, C1, "Stored $U$"), (6, C2, "Damage $D$"), (7, C3, "Eroded"), (5, "#f2a600", "Kinetic $K$")]
    fig, ax = plt.subplots(2, 4, figsize=(W2, 3.6), sharex=True, sharey=True, layout="constrained")
    for i, h in enumerate(EB_H):
        for j, cfg in enumerate(FACTORIAL):
            a, res = runs[(cfg, h)]
            k = a[:, 6] > 0  # from the first damage on (before it, U is all of W_ext); x: crack tip, monotone in t
            ax[i, j].stackplot(a[k, 2], *[a[k, c] / a[k, 3] for c, _, _ in terms], res[k] / a[k, 3], lw=0,
                               colors=[c for _, c, _ in terms] + ["#d9d9d9"], labels=[s for *_, s in terms] + ["Residual"])
            ax[i, j].set(ylim=(0, 1), xlim=(PS.A0, 34), title=f"{names[cfg]}, $h$ = {h:g} mm" if i == 0 else f"$h$ = {h:g} mm",
                         xlabel="Crack-tip position (mm)" if i == 1 else "",
                         ylabel="Share of $W_\\mathrm{ext}(t)$" if j == 0 else "")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=6)
    panel_labels(ax.ravel())
    fig.savefig(ROOT / "figs" / "e3x_energy_balance.pdf")
    return out


def factorial():
    """2 x 2 factorial (base, R1, R2 at l = 1.2 mm, both) at FULL_H, seeds 0-2: per run, per size and per configuration,
    and the energy balance over time. Writes results/e3_remedies/report_factorial.md and .json."""
    names = dict(zip(FACTORIAL, ("A: baseline", "B: R1", "C: R2", "D: R1 + R2")))
    rows = [q for c in FACTORIAL for h in FULL_H for s in (0, 1, 2) for q in [frow(c, h, s)] if q]
    cell = {}
    for q in rows:
        cell.setdefault((q["cfg"], q["h"]), []).append(q)
    ms = lambda v: f"{np.mean(v):.3f} +- {np.std(v, ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}"
    L = ["# E3x 2 x 2 factorial of the options, generated by experiments/e3_remedies.py report factorial", "",
         f"A = base (results/e3x_cb_*), B = r1, C = r2l1.2, D = r1r2l1.2 ({CHOSEN}); XPBD crack band, G = 5, settings of "
         "the full study. src: E3x, full (results/e3_remedies/) or screen (the identical screening run). Gc = G_end/G "
         "(damage + eroded energy at the end per unit crack growth); Gdmg = G_dmg/G (damage dissipation per unit crack "
         "growth, tip in 11-32 mm); band_w = eroded band thickness in projected element widths (sum of A_e / w_e over "
         "eroded elements per unit crack growth, w_e = extent along y); v = crack speed between the first rows with the tip "
         f"past 11 and 32 mm, m/s (c = {C_WAVE / 1e3:g} m/s, longitudinal across the band), v_run = the same growth over the "
         "time of the rows in which the tip advanced (v_run > v: the crack arrested in between); resid = (W_ext - U - K - D - "
         "eroded) / W_ext and K = K / W_ext at the end; tore = tip past 32 mm with a measured Gdmg.", "",
         "## Per run", ""] + table(rows, ["cfg", "h", "seed", "src", "Gc", "Gdmg", "band_w", "v", "v_run", "resid", "K", "tore"])
    L += ["", "## Per configuration and size: mean +- SD over the meshes", "",
          "| cfg | h | n | Gc | Gdmg | band_w | v (m/s) | v_run (m/s) | resid | all tore |", "|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {names[c]} | {h:g} | {len(v)} | " + " | ".join(ms([q[k] for q in v]) for k in ("Gc", "Gdmg", "band_w", "v", "v_run", "resid"))
          + f" | {all(q['tore'] for q in v)} |" for (c, h), v in cell.items()]
    rng, summ = np.random.default_rng(0), {}
    for c in FACTORIAL:
        g = {h: [q["Gc"] for q in cell[(c, h)]] for h in FULL_H if (c, h) in cell}
        mu = {h: np.mean(a) for h, a in g.items()}
        boot = [spread({h: np.mean(rng.choice(a, len(a))) for h, a in g.items()}) for _ in range(2000)]  # meshes resampled per size
        summ[c] = dict(n=[len(a) for a in g.values()], spread=spread(mu), ci=np.percentile(boot, [2.5, 97.5]).tolist(),
                       spread_dmg=spread({h: np.mean([q["Gdmg"] for q in cell[(c, h)]]) for h in g}),
                       lo=min(mu.values()), hi=max(mu.values()), mean=float(np.mean(list(mu.values()))), tore=all(q["tore"] for q in rows if q["cfg"] == c),
                       resid=float(np.mean([q["resid"] for q in rows if q["cfg"] == c])))
    L += ["", "## Per configuration (spread = (max - min) / mean of the per-size means, as in report full)", "",
          f"95 % interval: meshes resampled with replacement within each size (2000 draws; n = 3, so coarse). "
          f"Reference: spread of the 1/h-scaled threshold {100 * P1_MAX:.1f} %.", "",
          "| cfg | n per size | Gc spread | 95 % interval | below 1/h threshold | Gdmg spread | Gc range of per-size means "
          "| mean of per-size means | all tore | mean resid |", "|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {names[c]} | {s['n']} | {100 * s['spread']:.1f} % | {100 * s['ci'][0]:.1f}-{100 * s['ci'][1]:.1f} % | "
          f"{'yes' if s['spread'] < P1_MAX else 'no'} | {100 * s['spread_dmg']:.1f} % | {s['lo']:.2f}-{s['hi']:.2f} | "
          f"{s['mean']:.2f} | {s['tore']} | {s['resid']:+.3f} |" for c, s in summ.items()]
    cellf = lambda c: f"{names[c]}: spread {100 * summ[c]['spread']:.1f} %, Gc {summ[c]['lo']:.2f}-{summ[c]['hi']:.2f}"
    d = lambda a, b: 100 * (summ[a]["spread"] - summ[b]["spread"])
    L += ["", "## 2 x 2 (Gc spread across sizes; range of the per-size mean Gc)", "", "| | R2 off | R2 on (l = 1.2 mm) |",
          "|---|---|---|", f"| R1 off | {cellf('base')} | {cellf('r2l1.2')} |", f"| R1 on | {cellf('r1')} | {cellf(CHOSEN)} |",
          "", f"Change of the spread (points): R1 {d('r1', 'base'):+.1f} with R2 off, {d(CHOSEN, 'r2l1.2'):+.1f} with R2 on; "
          f"R2 {d('r2l1.2', 'base'):+.1f} with R1 off, {d(CHOSEN, 'r1'):+.1f} with R1 on."]
    eb = energy_balance(names)
    L += ["", f"## Energy balance, seed 0 at h = {', '.join(f'{h:g}' for h in EB_H)} mm "
          "(figs/e3x_energy_balance.pdf, results/e3_remedies/energy/*.csv)", "",
          "W_ext = U + K + D + eroded + D_damp + residual. D_damp = 0 (no velocity damping, c_damp = 0). XPBD's numerical "
          "dissipation is not stored as a term: it is part of the residual, with the quadrature error of W_ext. Shares of W_ext "
          "at the end; resid_pre: residual share just before the first damage; booked_rate, resid_rate: growth of D + eroded "
          "and of the residual per unit crack growth between the first rows past 11 and 32 mm, in units of G.", ""]
    L += table([dict(q, cfg=names[q["cfg"]]) for q in eb],
               ["cfg", "h", "src", "U", "K", "D", "Er", "D_damp", "resid", "resid_pre", "booked_rate", "resid_rate"])
    md = "\n".join(L) + "\n"
    (OUT / "report_factorial.md").write_text(md)
    json.dump(dict(runs=rows, summary=summ, energy=eb), open(OUT / "report_factorial.json", "w"), indent=1, default=float)
    print(md)


if __name__ == "__main__":
    if PS.ONSET_E2:   # one() writes into results/e3_remedies/ under the names of the ONSET_E3_E6 runs
        sys.exit("e3_remedies.py runs and reports the ONSET_E3_E6 runs; unset E3_ONSET")
    if sys.argv[1] == "jobs":
        for j in jobs(*sys.argv[2:4]):
            print(*j)
    elif sys.argv[1] == "one":
        one(*sys.argv[2:8])
    elif sys.argv[2:3] == ["factorial"]:
        factorial()
    else:
        report(sys.argv[2] if len(sys.argv) > 2 else "screen")
