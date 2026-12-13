"""Dimensionless map of the quasi-static crack-band runs: G_c/G, band thickness and delivered share against
eta = h_e / h_crit, h_crit = G / (2 Y0), Y0 = psi_f(E0) with E0 from sim.damage.ONSET_E3_E6 (the element size above
which the crack-band softening modulus would be negative, i.e. the onset energy of one family already exceeds G / 2h).

Runs: results/e3_ps_cb_*.json (G = 5 at h = 0.6, 0.4, 0.2; G = 2, 10, 20 at h = 0.4; seeds 0-2) and
results/cap_study/ (staggered-loop cap 160 and 320). No solver runs for the map.
- eta_nom = h / h_crit with h the nominal mesh size.
- h_e: the run does not store the per-element crack-band width (the extent along the largest principal stretch at
  onset). Proxy: extent along the load axis y of every eroded element, on the mesh regenerated from (h, seed) and matched
  by centroid (as experiments/e3_mechanism.py); eta_med = median(h_e) / h_crit, share_above = share of eroded elements
  with h_e > h_crit.
- Gc_over_G, band_widths (eroded band thickness in projected widths) and band_mm (eroded area per unit crack growth):
  experiments/e3_mechanism.e3_run.
- delivered: single right-triangle element of leg h_e stretched along y until it erodes (e3_mechanism.delivered),
  (dissipated + eroded energy) x h_e / area / G; at the run's h (delivered_nom) and at its median h_e (delivered_med).
  It depends on eta only (Es = Y0 (1/eta - 1)/s0); the curve over eta is stored for G = 5.
Process zone (optional, `pz`): reruns of a few runs with the solver, unchanged, recording after every damage update
the furthest centroid x of elements with any onset (x_on), with a family at d >= 0.5 (x_d50) and of eroded elements
(x_er, the tip). l_on = x_on - x_er and l_d50 = x_d50 - x_er, medians over updates with the tip in 11-32 mm, in units of
the strip height H = 5 mm. The rerun's load-step rows must equal the stored run's (checked). The Irwin-type estimate
l_ch = E G / sigma_c^2 is also listed, with sigma_c = nominal stress P_yy of the homogeneous pure-shear state at onset
and E its initial, secant and tangent modulus there.
Writes results/e3_eta_map.json, results/e3_eta_map_pz/*.json (pz) and figs/e3_eta_map.pdf.
Usage: python experiments/e3_eta_map.py [pz]     (pz: E3_PROCS processes, default 2)
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json  # noqa: E402
import tempfile  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import e3_mechanism as M  # noqa: E402
import e3_pureshear as PS  # noqa: E402
from sim.damage import Damage, ONSET_E3_E6, projected_width, psi_f_of_E  # noqa: E402
from sim.material import GOH_SKIN, energy_parts, fibre_dirs  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figs"
PZ = RES / "e3_eta_map_pz"
Y0 = psi_f_of_E(ONSET_E3_E6["E0"], GOH_SKIN)
H_CRIT = lambda G: G / (2 * Y0)  # noqa: E731
PZ_JOBS = [(0.6, s, 5.0) for s in (0, 1, 2)] + [(0.4, 0, G) for G in (2.0, 5.0, 10.0, 20.0)]
GROW = (11.0, 32.0)  # tip window of steady growth (as e3_pureshear.summarise)


def eroded(r):
    """Extent along y and reference area of the run's eroded elements (mesh regenerated from h and seed, matched by
    centroid)."""
    X, T, tree, area = M.ps_mesh(r["h"], r["seed"])
    dist, idx = tree.query(np.array(r["dead_xy"]).reshape(-1, 2))
    assert dist.max() < 1e-6, "eroded centroids do not match the regenerated mesh"
    return projected_width(X, T[idx], np.tile([0.0, 1.0], (len(idx), 1))), area[idx]


def run_row(p):
    r, q = M.load(p), M.e3_run(p)
    (he, ae), hc = eroded(r), H_CRIT(r["G"])
    hm = float(np.median(he))
    q.update(h_crit=hc, eta_nom=r["h"] / hc, he_median=hm, eta_med=hm / hc, share_above=float((he > hc).mean()),
             band_mm=float(ae.sum()) / q["ext"], delivered_nom=M.delivered(r["G"], r["h"])["delivered"],
             delivered_med=M.delivered(r["G"], hm)["delivered"])
    q["band_x_delivered_med"] = q["band_widths"] * q["delivered_med"]
    return q


# ---------------------------------------------------------------- process zone
class Traced(Damage):
    """sim.damage.Damage that records the onset, d >= 0.5 and erosion fronts after every update."""
    trace = []

    def update(self, F, area, dt=0.0):
        n = super().update(F, area, dt)
        cx = self.X[self.T].mean(1)[:, 0]
        front = lambda sel: float(cx[sel].max()) if sel.any() else np.nan  # noqa: E731
        Traced.trace.append((front(self.on_f.any(1)), front((self.d_f >= 0.5).any(1)), front(~self.alive)))
        return n


def pz_job(job):
    h, seed, G = job
    Traced.trace = []
    PS.Damage = Traced
    with tempfile.TemporaryDirectory() as tmp:  # PS.run writes its result file; keep the stored one untouched
        PS.OUT = Path(tmp)
        PS.run(("cb", h, seed, G))
        new = json.load(open(Path(tmp) / f"e3_ps_cb_h{h:g}_s{seed}_G{G:g}.json"))
    ref = M.load(RES / f"e3_ps_cb_h{h:g}_s{seed}_G{G:g}.json")
    same = new["rows"] == ref["rows"]
    tr = np.array(Traced.trace)
    x_on, x_d50, x_er = tr.T
    grow = (x_er > GROW[0]) & (x_er < GROW[1])
    out = dict(h=h, seed=seed, G=G, rows_equal_stored=same, n_updates=len(tr), zone_end=PS.L - 2.0,
               l_on_median=float(np.median((x_on - x_er)[grow])), l_on_p90=float(np.percentile((x_on - x_er)[grow], 90)),
               l_d50_median=float(np.nanmedian((x_d50 - x_er)[grow])),
               on_at_zone_end=float(np.mean(x_on[grow] >= PS.L - 2.0 - 1.5 * h)), trace=tr.tolist())
    out.update(l_on_over_H=out["l_on_median"] / PS.H0, l_d50_over_H=out["l_d50_median"] / PS.H0)
    PZ.mkdir(parents=True, exist_ok=True)
    json.dump(M.clean(out), open(PZ / f"cb_h{h:g}_s{seed}_G{G:g}.json", "w"))
    return f"h={h} s={seed} G={G}: rows equal {same}, l_on {out['l_on_median']:.2f} mm, l_d50 {out['l_d50_median']:.2f} mm"


def irwin():
    """sigma_c and moduli of the homogeneous pure-shear state (lambda_x = 1) at the first onset."""
    A = fibre_dirs(PS.LANGER, GOH_SKIN["gamma"], 1)

    def st(lam):
        _, _, dm, df, _, E = energy_parts(np.array([[[1.0, 0.0], [0.0, lam]]]), A, GOH_SKIN)
        return E[0].max(), lam ** 2 + lam ** -2 - 2.0, dm[0, 1, 1] + df[0, :, 1, 1].sum()  # E_i, I1 - 3, P_yy

    l_r = brentq(lambda v: st(v)[0] - ONSET_E3_E6["E0"], 1.0001, 3.0)
    l_i = brentq(lambda v: st(v)[1] - ONSET_E3_E6["c0"], 1.0001, 3.0)
    lo = min(l_r, l_i); s = st(lo)[2]
    mod = dict(initial=(st(1 + 1e-6)[2] - st(1.0)[2]) / 1e-6, secant=s / (lo - 1),
               tangent=(st(lo + 1e-6)[2] - st(lo - 1e-6)[2]) / 2e-6)
    rows = [dict(G=G, **{f"l_{k}": E * G / s ** 2 for k, E in mod.items()}, **{f"l_{k}_over_H": E * G / s ** 2 / PS.H0 for k, E in mod.items()})
            for G in (2.0, 5.0, 10.0, 20.0)]
    return dict(lam_onset_rupture=l_r, lam_onset_interfibre=l_i, sigma_c=s, moduli=mod, rows=rows)


# ---------------------------------------------------------------- map
def main():
    files = sorted(RES.glob("e3_ps_cb_*_G*.json")) + sorted((RES / "cap_study").glob("e3_ps_cb_*.json"))
    runs = [run_row(p) for p in files]
    for q in runs:
        q["set"] = "cap" if q["stag_cap"] != 80 else ("G5" if q["G"] == 5 else "Gsweep")
    curve = [dict(M.delivered(5.0, h), eta=h / H_CRIT(5.0)) for h in np.round(np.linspace(0.04, 0.8, 20), 4)]
    by_cell = {}
    for q in runs:
        if q["set"] != "cap":
            by_cell.setdefault((q["G"], q["h"]), []).append(q)
    cells = [dict(G=G, h=h, eta_nom=v[0]["eta_nom"], **{f"{k}_{s}": f(np.array([q[k] for q in v]))
                                                        for k in ("eta_med", "Gc_over_G", "band_widths", "band_mm", "delivered_med", "share_above")
                                                        for s, f in (("mean", np.mean), ("sd", lambda a: a.std(ddof=1)))})
             for (G, h), v in sorted(by_cell.items())]
    pz = [json.load(open(p)) for p in sorted(PZ.glob("cb_*.json"))]
    for z in pz:
        z.pop("trace", None)
    out = M.clean(dict(Y0=Y0, h_crit={str(G): H_CRIT(G) for G in (2, 5, 10, 20)}, H=PS.H0, runs=runs, cells=cells,
                       delivered_curve_G5=curve, process_zone_traced=pz, process_zone_irwin=irwin()))
    json.dump(out, open(RES / "e3_eta_map.json", "w"), indent=1)
    figure(out)
    for c in cells:
        print(f"G={c['G']:g} h={c['h']:g} eta_nom={c['eta_nom']:.3f} eta_med={c['eta_med_mean']:.3f} Gc/G={c['Gc_over_G_mean']:.3f}"
              f"+-{c['Gc_over_G_sd']:.3f} band={c['band_widths_mean']:.2f} w ({c['band_mm_mean']:.3f} mm) "
              f"delivered={c['delivered_med_mean']:.3f} share>h_crit={c['share_above_mean']:.2f}")
    print(f"{len(runs)} runs -> results/e3_eta_map.json, figs/e3_eta_map.pdf; {len(pz)} traced process-zone runs")


def figure(out):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter
    from figstyle import C1, C2, C3, INK2, W2, panel_labels
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3), layout="constrained")
    sty = {"G5": dict(c=C1, m="o", lab="G = 5 N/mm, h = 0.6, 0.4, 0.2 mm"),
           "Gsweep": dict(c=C2, m="s", lab="h = 0.4 mm, G = 2, 10, 20 N/mm"),
           "cap": dict(c=C3, m="^", lab="cap 160 / 320 (G = 5)")}
    for k, (key, yl) in enumerate((("Gc_over_G", r"$G_\mathrm{c}/G$"), ("band_widths", "eroded band (projected widths)"),
                                   ("delivered_med", "delivered share"))):
        ax = axs[k]
        if key == "delivered_med":
            cv = out["delivered_curve_G5"]
            ax.plot([q["eta"] for q in cv], [q["delivered"] for q in cv], color=INK2, lw=1.0, label="single element")
        for s, d in sty.items():
            rr = [q for q in out["runs"] if q["set"] == s]
            ax.scatter([q["eta_med"] for q in rr], [q[key] for q in rr], s=14, marker=d["m"],
                       facecolors="none" if s == "cap" else d["c"], edgecolors=d["c"], lw=0.8, label=d["lab"], zorder=3)
        for q in out["runs"]:  # label the G of the sweep points once (seed 0)
            if q["set"] == "Gsweep" and q["seed"] == 0 and k == 0:
                ax.annotate(f"G = {q['G']:g}", (q["eta_med"], q[key]), xytext=(-34, -10) if q["G"] == 2 else (4, 2),
                            textcoords="offset points", fontsize=7, color=INK2)
        ax.axvline(1.0, color=INK2, lw=0.6, ls=":")
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.2, 0.5, 1.0, 2.0])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(r"$\eta = h_e/h_\mathrm{crit}$")
        ax.set_ylabel(yl)
    axs[2].legend(loc="upper left", handletextpad=0.3)
    panel_labels(axs)
    fig.savefig(FIG / "e3_eta_map.pdf")


if __name__ == "__main__":
    if PS.ONSET_E2:   # the map, its figure and the pz reruns belong to the ONSET_E3_E6 runs, under the same names
        sys.exit("e3_eta_map.py maps the ONSET_E3_E6 runs; unset E3_ONSET")
    if sys.argv[1:2] == ["pz"]:
        with Pool(int(os.environ.get("E3_PROCS", "2"))) as pool:
            for msg in pool.imap_unordered(pz_job, sorted(PZ_JOBS, key=lambda j: j[0])):
                print(msg, flush=True)
    else:
        main()
