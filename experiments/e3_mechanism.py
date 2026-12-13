"""Mechanism behind the E3/E6 energy numbers, measured from the stored result files (no solver runs).

Writes results/e3_mechanism.json and results/e3_mechanism.md from whatever result files exist.
Usage: python3 experiments/e3_mechanism.py

Definitions (all energies per unit thickness; Delta a = x of the furthest eroded centroid - notch tip):
- Gc_over_G: (damage dissipation + eroded energy) at the end / Delta a / G  (e3_pureshear.summarise G_end).
- band_widths: eroded band thickness in projected element widths,
      sum over eroded elements of A_e / w_e, divided by Delta a,
  with A_e the reference area and w_e = max_j Y_j - min_j Y_j the element's extent along the load axis y
  (the crack-band width h_e when the largest principal stretch is along the load, as in this
  test). It is the value Gc_over_G would take if every eroded element consumed exactly its crack-band
  share G / h_e per unit volume; 1 means a band one projected width thick. Eroded elements are matched
  by centroid on the mesh regenerated with the run's h and seed.
- lost_over_G: (W_ext - U) / Delta a / G, all energy the strip lost; remainder_over_G = lost - Gc.
- n_cap: load steps whose staggered loop ended at the cap (the run's own stag_cap, default 80); growth_frac_cap: share of Delta a grown in
  those steps; n_grips_moved_at_cap: steps where the grips advanced although the previous step ended at
  the cap (0 in a converged run); n_held: steps with the clamps held.
- delivered (single element): one right triangle of leg h, F = diag(1, lambda) with lambda raised in
  steps of 2e-4 until sim.damage erodes it (both families, eps_er as in DamageParams). delivered =
  (dissipated + eroded) * h / A / G. analytic_tail = sum_i s0_i Es_i exp(-(chi_i - E_on_i) / Es_i) * h / G,
  the part of the exponential cut off by erosion; delivered ~ 1 - analytic_tail (the difference is the
  matrix energy in the eroded term and the step size). Valid for the crack-band model with band factor 1.
- band_x_delivered: band_widths times delivered(G, h); what band thickness and erosion alone predict for
  Gc_over_G. The rest is damage in elements that were never eroded, and onset overshoot.
- cap_study: the per-run quantities above for results/cap_study/ (E3_STAG_CAP runs), next to the cap-80 runs they repeat.
"""
import os, sys, json
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import linregress, t as tdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import e2_calibration as E2, e3_pureshear as PS, e4_deflection as E4, e5_adaptive as E5
from sim.material import GOH_SKIN, fibre_dirs
from sim.mesh import DOGBONE, _signed_area, dogbone, sent, trouser
from sim.damage import Damage, DamageParams, projected_width, psi_f_of_E
from sim.rivara import edge_lengths_material

RES = ROOT / "results"
CAP = getattr(PS, "STAG_CAP", 80)
T975 = lambda dof: float(tdist.ppf(0.975, dof))


def load(p):
    try:
        return json.load(open(p))
    except (json.JSONDecodeError, OSError):  # a file that another job is still writing
        return None


def cell(v):
    """n, mean, sample SD and 95% CI of the mean (SD and CI only when n > 1)."""
    v = np.asarray(v, float); out = dict(n=len(v), mean=v.mean())
    if len(v) > 1:
        sd = v.std(ddof=1); hw = T975(len(v) - 1) * sd / np.sqrt(len(v))
        out.update(sd=sd, ci95=[out["mean"] - hw, out["mean"] + hw])
    return out


def line(x, y):
    """Least-squares line with SE and 95% CI of slope and intercept; None with fewer than 3 points."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0:
        return None
    r, tq = linregress(x, y), T975(len(x) - 2)
    return dict(n=len(x), slope=r.slope, slope_se=r.stderr, slope_ci95=[r.slope - tq * r.stderr, r.slope + tq * r.stderr],
                intercept=r.intercept, intercept_se=r.intercept_stderr,
                intercept_ci95=[r.intercept - tq * r.intercept_stderr, r.intercept + tq * r.intercept_stderr])


def welch(a, b):
    """mean(a) - mean(b) with its Welch 95% CI, also in % of mean(b); None unless both have n > 1."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if min(len(a), len(b)) < 2:
        return None
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    dof = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    d, hw, k = a.mean() - b.mean(), T975(dof) * np.sqrt(va + vb), 100 / b.mean()
    return dict(n=[len(a), len(b)], diff=d, ci95=[d - hw, d + hw], diff_pct=k * d, ci95_pct=[k * (d - hw), k * (d + hw)], dof=dof)


def by(rows, key, val):
    g = {}
    for r in rows:
        if r.get(val) is not None:
            g.setdefault(r[key], []).append(r[val])
    return [dict({key: k}, **cell(v)) for k, v in sorted(g.items(), key=lambda kv: (isinstance(kv[0], str), kv[0]))]


# ---------------------------------------------------------------- 1. E3 per run
@lru_cache(None)
def ps_mesh(h, seed):
    X, T = trouser(PS.L, PS.H0, PS.A0, h=h, band=1.5, seed=seed)  # as e3_pureshear.run
    return X, T, cKDTree(X[T].mean(1)), np.abs(_signed_area(X, T))


def e3_run(p):
    r = load(p)
    if not r or not r.get("rows"):
        return None
    R, G, q = r["rows"], r["G"], r["rows"][-1]
    out = dict(run=p.stem[6:], variant=r["variant"], h=r["h"], seed=r["seed"], G=G, oversized=r["oversized"], n_steps=len(R),
               stag_cap=r.get("stag_cap", CAP))
    ext = q["tip"] - PS.A0
    if ext <= 0:
        return out
    s = PS.summarise(r)  # None when the tip crosses 11-32 mm within one load step; G_end needs no window
    gc = (s["G_end"] if s else (q["D"] + q["Er"]) / ext) / G
    lost = (q["Wext"] - q["U"]) / ext / G
    tip, lam = np.array([x["tip"] for x in R]), np.array([x["lam"] for x in R])
    cap, grow, moved = np.array([x["stag"] for x in R]) >= out["stag_cap"], np.diff(np.r_[PS.A0, tip]), np.diff(np.r_[1.0, lam]) > 1e-12
    X, T, tree, area = ps_mesh(r["h"], r["seed"])
    dist, idx = tree.query(np.array(r["dead_xy"]).reshape(-1, 2))
    band = None
    if len(idx) and dist.max() < 1e-6:
        band = (area[idx] / projected_width(X, T[idx], np.tile([0.0, 1.0], (len(idx), 1)))).sum() / ext
    return dict(out, ext=ext, Gc_over_G=gc, band_widths=band, lost_over_G=lost, remainder_over_G=lost - gc, n_cap=int(cap.sum()),
                growth_frac_cap=grow[cap].sum() / grow.sum(), n_grips_moved_at_cap=int((moved[1:] & cap[:-1]).sum()),
                n_held=int((~moved).sum()))


# ---------------------------------------------------------------- 2. single-element delivered fraction
def delivered(G, h, dlam=2e-4):
    X, T, area = np.array([[0.0, 0.0], [h, 0.0], [0.0, h]]), np.array([[0, 1, 2]]), np.array([0.5 * h * h])
    d = Damage(X, T, fibre_dirs(PS.LANGER, GOH_SKIN["gamma"], 1), GOH_SKIN, DamageParams(E0=PS.E0, c0=PS.C0, Gf=G))
    lam = 1.0
    while d.alive[0] and lam < 4.0:
        lam += dlam; d.update(np.array([[[1.0, 0.0], [0.0, lam]]]), area)
    k = h / area[0] / G  # energy per unit crack area of one projected width, in units of G
    tail = (d.s_on[0] * d.Es[0] * np.exp(-(d.chi[0] - d.E_on[0]) / d.Es[0])).sum() * h / G
    return dict(G=G, h=h, delivered=(d.dissipated + d.eroded) * k, damage=d.dissipated * k, eroded=d.eroded * k, analytic_tail=tail,
                one_minus_tail=1 - tail, stretch_at_erosion=lam, Es=d.Es[0, 0], oversized=bool(d.oversized.any()), eroded_flag=not d.alive[0])


# ---------------------------------------------------------------- 3. cell statistics
def cb_stats(runs):
    cb = [r for r in runs if r["variant"] == "cb" and "Gc_over_G" in r]
    g5 = [r for r in cb if r["G"] == 5]
    out = dict(Gc_by_h=by(g5, "h", "Gc_over_G"), lost_by_h=by(g5, "h", "lost_over_G"), band_by_h=by(g5, "h", "band_widths"))
    reg = line([np.log(r["h"]) for r in g5], [r["Gc_over_G"] for r in g5])
    if reg:  # change of Gc/G from h = 0.6 to 0.2 mm
        k, m = np.log(0.2 / 0.6), np.mean([r["Gc_over_G"] for r in g5])
        ci = sorted(k * c for c in reg["slope_ci95"])
        reg.update(change_06_to_02=k * reg["slope"], change_ci95=ci, change_pct_of_mean=100 * k * reg["slope"] / m,
                   change_ci95_pct_of_mean=[100 * c / m for c in ci])
    sweep = [dict(r, consumed=r["Gc_over_G"] * r["G"]) for r in cb if r["h"] == 0.4]
    ok = [r for r in sweep if r["oversized"] == 0]
    return dict(out, Gc_vs_ln_h=reg, sweep_by_G=by(sweep, "G", "consumed"), sweep_ratio_by_G=by(sweep, "G", "Gc_over_G"),
                sweep_fit=line([r["G"] for r in ok], [r["consumed"] for r in ok]))


# ---------------------------------------------------------------- 4-6. E2, E4, E5
def e2():
    X, T = dogbone(E2.H_FULL, 2.0, 0)  # as e2_calibration._full
    c, g0 = X[T].mean(1)[:, 0], DOGBONE["grip"] + DOGBONE["taper"]
    w = projected_width(X, T, np.tile([1.0, 0.0], (len(T), 1)))[(c > g0) & (c < g0 + DOGBONE["gauge"])]
    out = []
    for p in sorted(RES.glob("e2_full_*.json")):
        r = load(p)
        if r and "onset_f" in r and np.isfinite(r["E0"]):
            hc = r["G"] / (2 * psi_f_of_E(r["E0"], GOH_SKIN))
            out.append(dict(run=p.stem[8:], G=r["G"], onsets=r["onset_f"] + r["onset_m"], oversized=r["oversized_f"] + r["oversized_m"],
                            h_crit=hc, gauge_width_median=np.median(w), gauge_share_above_h_crit=(w > hc).mean()))
    return out


def e4():
    runs = []
    for p in sorted(RES.glob("e4_*.json")):
        r = load(p)
        if r and "rows" in r and r["rows"]:
            q = r["rows"][-1]; span = q["ytip"] - E4.TIP_Y
            runs.append(dict(run=p.stem, angle="iso" if r["iso"] else r["phi"], seed=r["seed"],
                             D_per_len_over_G=q["D"] / span / E4.G if span > 0 else None))
    return dict(runs=runs, by_angle=by(runs, "angle", "D_per_len_over_G"))


def tost(a, b, rel=0.05):
    """welch(a, b) plus equivalence within +-rel * mean(b): two one-sided Welch t-tests at 5% and the 90% CI."""
    w = welch(a, b)
    if w is None:
        return None
    d, dof, mb = w["diff"], w["dof"], np.mean(b)
    se, m = (w["ci95"][1] - d) / T975(dof), rel * mb
    hw = float(tdist.ppf(0.95, dof)) * se
    p_low, p_high = float(tdist.sf((d + m) / se, dof)), float(tdist.cdf((d - m) / se, dof))
    eq = max(p_low, p_high) < 0.05
    assert eq == (-m < d - hw and d + hw < m)   # TOST at 5% <=> 90% CI inside the margin
    return dict(w, margin=m, margin_pct=100 * rel, ci90=[d - hw, d + hw], ci90_pct=[100 * (d - hw) / mb, 100 * (d + hw) / mb],
                p_low=p_low, p_high=p_high, p_tost=max(p_low, p_high), equivalent=eq)


def e5():
    runs = []
    for p in sorted(RES.glob("e5_*.json")):
        r = load(p)
        if r and "rows" in r and r["rows"]:
            R = r["rows"]; i = int(np.argmax([q["F"] for q in R])); span = R[-1]["ytip"] - E5.TIP_Y
            runs.append(dict(run=p.stem, tag=r["tag"], seed=r.get("seed", 0), peak=R[i]["F"], m_final=R[-1]["m"], wall=r["wall"],
                             t_peak=R[i]["t"], D_per_len_over_G=R[-1]["D"] / span / E5.G if span > 0 else None,
                             Dpost_per_len_over_G=(R[-1]["D"] - R[i]["D"]) / span / E5.G if span > 0 else None,
                             m_peak=R[i]["m"], cpu=r.get("cpu")))
    pk = lambda tag, k="peak": [r[k] for r in runs if r["tag"] == tag and r[k] is not None]
    mesh = []
    for seed in sorted({r["seed"] for r in runs if r["tag"] == "uniform0.4"}):
        X, T = sent(E5.L, E5.W, E5.A0, h=0.4, band=E5.L, seed=seed, tip_radius=E5.RTIP)  # as e5_adaptive.run
        Lm = edge_lengths_material(X, T).max(1)
        mesh.append(dict(seed=seed, m=len(T), longest_edge_median=np.median(Lm), longest_edge_max=Lm.max(),
                         share_above_h_target=(Lm > E5.H_TARGET).mean()))
    return dict(runs=runs, peak_by_tag=by(runs, "tag", "peak"), D_by_tag=by(runs, "tag", "D_per_len_over_G"),
                Dpost_by_tag=by(runs, "tag", "Dpost_per_len_over_G"),
                adapt09_minus_uniform04=welch(pk("adapt_r0.9"), pk("uniform0.4")), uniform04_mesh=mesh,
                adapt09_minus_uniform04_tost=tost(pk("adapt_r0.9"), pk("uniform0.4")),
                adapt09_minus_uniform04_D=welch(pk("adapt_r0.9", "D_per_len_over_G"), pk("uniform0.4", "D_per_len_over_G")),
                adapt09_minus_uniform04_Dpost=welch(pk("adapt_r0.9", "Dpost_per_len_over_G"), pk("uniform0.4", "Dpost_per_len_over_G")))


# ---------------------------------------------------------------- output
def clean(o):
    """Plain JSON types; non-finite numbers become None."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [clean(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def table(title, rows, cols):
    def f(v):
        if isinstance(v, float):
            return f"{v:.3f}" if v == 0 or abs(v) >= 1e-3 else f"{v:.1e}"
        return "-" if v is None else "[" + ", ".join(f(x) for x in v) + "]" if isinstance(v, list) else str(v)
    if not rows:  # a cell with no result files yet
        return []
    return ["", f"### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + \
           ["| " + " | ".join(f(r.get(c)) for c in cols) + " |" for r in rows]


def main():
    if PS.ONSET_E2:   # delivered() uses PS.E0/PS.C0; the stored summaries belong to the ONSET_E3_E6 runs
        sys.exit("e3_mechanism.py summarises the ONSET_E3_E6 runs; unset E3_ONSET")
    files = sorted(RES.glob("e3_ps_*_G*.json"))
    plain = [r for r in (e3_run(p) for p in files) if r]
    single = [delivered(G, h) for G, h in sorted({(r["G"], r["h"]) for r in plain})]
    frac = {(s["G"], s["h"]): s["delivered"] for s in single}
    for r in plain:  # band thickness times per-element delivery: what the two effects alone predict (band factor 1 only)
        if r.get("band_widths") is not None and r["variant"] in ("cb", "local"):
            r["band_x_delivered"] = r["band_widths"] * frac[(r["G"], r["h"])]
    capr = [r for r in (e3_run(p) for p in sorted((RES / "cap_study").glob("e3_ps_*.json"))) if r]
    key = lambda r: (r["variant"], r["h"], r["seed"], r["G"])
    capr = sorted(capr + [r for r in plain if key(r) in {key(c) for c in capr}], key=lambda r: key(r) + (r["stag_cap"],))
    out = clean(dict(stag_cap=CAP, e3_runs=plain, cap_study=capr, single_element=single, cells=cb_stats(plain), e2=e2(), e4=e4(), e5=e5()))
    json.dump(out, open(RES / "e3_mechanism.json", "w"), indent=1)

    run_cols = ["run", "Gc_over_G", "band_widths", "band_x_delivered", "lost_over_G", "remainder_over_G", "n_cap", "growth_frac_cap",
                "n_grips_moved_at_cap", "n_held", "oversized"]
    cell_cols = ["n", "mean", "sd", "ci95"]
    c = out["cells"]
    L = ["# E3 mechanism (generated by experiments/e3_mechanism.py; definitions in its docstring)", "",
         f"{len(plain)} E3 runs; staggered-loop cap {CAP}. Energies per crack area are in units of G."]
    L += table("E3 per run", out["e3_runs"], run_cols)
    L += table("Iteration-cap study (results/cap_study/ and the cap-80 runs they repeat)", out["cap_study"],
               ["run", "stag_cap", "Gc_over_G", "band_widths", "n_cap", "growth_frac_cap", "n_grips_moved_at_cap", "n_held", "n_steps"])
    L += table("Single element: delivered fraction with erosion", out["single_element"],
               ["G", "h", "delivered", "damage", "eroded", "analytic_tail", "one_minus_tail", "stretch_at_erosion", "Es", "oversized"])
    L += table("Crack band, G = 5: G_c/G by element size", c["Gc_by_h"], ["h"] + cell_cols)
    L += table("Crack band, G = 5: (W - U)/Delta a/G by element size", c["lost_by_h"], ["h"] + cell_cols)
    L += table("Crack band, G = 5: eroded band thickness (projected widths)", c["band_by_h"], ["h"] + cell_cols)
    L += table("G_c/G against ln h, all crack-band runs at G = 5", [c["Gc_vs_ln_h"]] if c["Gc_vs_ln_h"] else [],
               ["n", "slope", "slope_ci95", "change_06_to_02", "change_ci95", "change_pct_of_mean", "change_ci95_pct_of_mean"])
    L += table("G sweep, crack band, h = 0.4: consumed energy per crack area (N/mm)", c["sweep_by_G"], ["G"] + cell_cols)
    L += table("G sweep: line through all non-oversized runs, consumed = intercept + slope G",
               [c["sweep_fit"]] if c["sweep_fit"] else [], ["n", "slope", "slope_se", "slope_ci95", "intercept", "intercept_se", "intercept_ci95"])
    L += table("E2: onsets and oversized onsets", out["e2"], ["run", "G", "onsets", "oversized", "h_crit", "gauge_width_median", "gauge_share_above_h_crit"])
    L += table("E4: damage dissipation per projected crack length / G, by angle", out["e4"]["by_angle"], ["angle"] + cell_cols)
    L += table("E4 per run", out["e4"]["runs"], ["run", "angle", "seed", "D_per_len_over_G"])
    L += table("E5 per run", out["e5"]["runs"], ["run", "peak", "m_peak", "m_final", "wall", "cpu", "t_peak", "D_per_len_over_G", "Dpost_per_len_over_G"])
    L += table("E5: peak force by configuration (N/mm)", out["e5"]["peak_by_tag"], ["tag"] + cell_cols)
    L += table("E5: damage dissipation per projected crack length / G", out["e5"]["D_by_tag"], ["tag"] + cell_cols)
    L += table("E5: post-peak damage dissipation per projected crack length / G", out["e5"]["Dpost_by_tag"], ["tag"] + cell_cols)
    w = out["e5"]["adapt09_minus_uniform04"]
    L += table("E5: adaptive r_ref 0.9 minus uniform 0.4, peak force, Welch 95% CI", [w] if w else [], ["n", "diff", "ci95", "diff_pct", "ci95_pct", "dof"])
    w = out["e5"]["adapt09_minus_uniform04_tost"]
    L += table("E5: same difference, equivalence within +-5% of the uniform mean (two one-sided Welch t-tests, 90% CI)", [w] if w else [],
               ["n", "margin", "ci90", "ci90_pct", "p_low", "p_high", "p_tost", "equivalent"])
    for k, lab in (("D", "damage dissipation per projected crack length / G"), ("Dpost", "post-peak damage dissipation per projected crack length / G")):
        w = out["e5"][f"adapt09_minus_uniform04_{k}"]
        L += table(f"E5: adaptive r_ref 0.9 minus uniform 0.4, {lab}, Welch 95% CI", [w] if w else [], ["n", "diff", "ci95", "diff_pct", "ci95_pct", "dof"])
    L += table("E5: uniform 0.4 mm mesh, longest material edge (target 0.4 mm)", out["e5"]["uniform04_mesh"],
               ["seed", "m", "longest_edge_median", "longest_edge_max", "share_above_h_target"])
    (RES / "e3_mechanism.md").write_text("\n".join(L) + "\n")
    print(f"{len(plain)} E3 runs -> results/e3_mechanism.json, results/e3_mechanism.md")


if __name__ == "__main__":
    main()
