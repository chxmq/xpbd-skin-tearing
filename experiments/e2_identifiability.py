"""E2: identifiability of the onset parameters (E0, c0) on the calibration surrogate (goh model, Middle back).

The calibration objective of e2_calibration.py (sum over the 0 and 90 deg specimens of the squared standardised
errors of UTS and failure stretch, standard error = SD / sqrt(N)) is evaluated on a grid of (E0, c0), profiled in
each parameter, and the approximate 95% regions are carried to the held-out 45 deg UTS and failure stretch.

Surrogate only: the cached elastic dog-bone paths results/e2_elastic_goh_{0,45,90}.csv cut at the first onset
crossing, exactly as e2.onset does (asserted). No full damage simulation is run and nothing is refitted.
Regions: the objective is read as a chi-square, so a 95% region is obj - min <= the 0.95 quantile with 1 degree of
freedom (profile of one parameter, or one prediction) or 2 (joint region of E0 and c0). That holds only for
independent Gaussian errors with known standard errors and a model that can fit the data; the minimum objective
(about 20 on 4 - 2 = 2 residual degrees of freedom) says it does not, so the regions are also given with the
thresholds scaled by min / 2 (standard errors inflated until the fit is nominal).

Grid: E0 in [0.40, 1.55], c0 in [0.40, 1.44], step 0.001. E0 = 1.55 is above the largest fibre strain on any of the
three paths, so that row is E0 = inf (model M). Above c0 = 1.44 the 0 deg path has no onset for E0 > 0.89.
Writes results/e2_identifiability.json, results/e2_identifiability_grid.csv (every 5th grid line),
figs/e2_identifiability.pdf.  Usage: python experiments/e2_identifiability.py   (one process, a few seconds)
"""
import sys, json, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2_calibration as e2  # before numpy: it pins BLAS to one thread
import numpy as np
from scipy.stats import chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from figstyle import W2, C1, C2, INK, INK2, panel_labels

t0 = time.time()
OUT, CSV, FIG = e2.RES / "e2_identifiability.json", e2.RES / "e2_identifiability_grid.csv", e2.ROOT / "figs/e2_identifiability.pdf"
CAL = json.load(open(e2.RES / "e2_calibration.json"))["goh_Middle"]["fits"]
T3 = e2.table3()
DATA = {a: T3[(a, "Middle")] for a in (0, 90)}
CUR = {a: e2.load_elastic("goh", a) for a in e2.ANGLES}
E0S = np.round(np.arange(0.40, 1.55 + 1e-9, 0.001), 6)
C0S = np.round(np.arange(0.40, 1.44 + 1e-9, 0.001), 6)
Q1, Q2 = chi2.ppf(0.95, 1), chi2.ppf(0.95, 2)
CI45 = {q: e2.ci95(T3[(45, "Middle")][m], T3[(45, "Middle")][s], 9) for q, m, s in
        (("UTS", "UTS_MPa", "UTS_sd"), ("fail_stretch", "fail_stretch", "fail_stretch_sd"))}


def cross(cur, key, thr):
    """e2.onset for one criterion, vectorised over thr: gauge stretch at the first crossing (nan: none)."""
    y, lam = cur[key], cur["lam"]
    k = np.searchsorted(y, thr, side="left")  # first k with y[k] >= thr (y is a running maximum)
    j = np.clip(k, 1, len(y) - 1)
    out = lam[j - 1] + (thr - y[j - 1]) / np.maximum(y[j] - y[j - 1], 1e-15) * (lam[j] - lam[j - 1])
    return np.where(k >= len(y), np.nan, np.where(k == 0, lam[0], out))


def onset(a, E0, c0):
    """(stretch, P) at onset on the angle-a path for every (E0, c0) pair (broadcast)."""
    lam = np.fmin(cross(CUR[a], "E", np.asarray(E0, float)), cross(CUR[a], "I", np.asarray(c0, float)))
    return lam, np.interp(lam, CUR[a]["lam"], CUR[a]["P"])


def objective(E0, c0):
    s = 0.0
    for a, d in DATA.items():
        lam, P = onset(a, E0, c0)
        s = s + ((P - d["UTS_MPa"]) / (d["UTS_sd"] / np.sqrt(d["N"]))) ** 2 \
              + ((lam - d["fail_stretch"]) / (d["fail_stretch_sd"] / np.sqrt(d["N"]))) ** 2
    return np.where(np.isfinite(s), s, np.inf)


def interval(x, d, thr):
    """Bounds of {x: d <= thr}, linearly interpolated, with flags for 'runs to the grid edge' and 'one piece'."""
    i = np.flatnonzero(d <= thr)
    lo, hi = i[0], i[-1]
    xl = x[lo] if lo == 0 else float(np.interp(thr, [d[lo], d[lo - 1]], [x[lo], x[lo - 1]]))
    xh = x[hi] if hi == len(x) - 1 else float(np.interp(thr, [d[hi], d[hi + 1]], [x[hi], x[hi + 1]]))
    return dict(lo=float(xl), hi=float(xh), lo_at_edge=bool(lo == 0), hi_at_edge=bool(hi == len(x) - 1),
                one_piece=bool(np.all(np.diff(i) == 1)))


# ---- grid; checks against the calibration code and the stored fits
E, C = np.meshgrid(E0S, C0S, indexing="ij")
OBJ = objective(E, C)
L45, P45 = onset(45, E, C)
assert np.isfinite(OBJ).all() and np.isfinite(P45).all()  # every grid point has an onset at 0, 45 and 90 deg
assert max(CUR[a]["E"][-1] for a in e2.ANGLES) < E0S[-1] and CUR[0]["I"][-1] > C0S[-1]
rng = np.random.default_rng(0)
for i, j in zip(rng.integers(0, len(E0S), 300), rng.integers(0, len(C0S), 300)):
    assert np.isclose(OBJ[i, j], e2.objective((E0S[i], C0S[j]), CUR, DATA), rtol=1e-10)
    assert np.allclose((L45[i, j], P45[i, j]), e2.onset(CUR[45], E0S[i], C0S[j]), rtol=1e-12)
for n in ("FM", "M"):
    f = CAL[n]
    assert np.isclose(objective(f["E0"], f["c0"]), f["obj"], rtol=1e-9)
    assert np.isclose(onset(45, f["E0"], f["c0"])[1], f["surr_45"]["P"], rtol=1e-9)
assert np.allclose(OBJ[-1], objective(np.inf, C0S), rtol=0)  # top row = model M

omin = min(float(OBJ.min()), CAL["FM"]["obj"])
D = OBJ - omin
s2 = omin / (4 - 2)  # residual variance factor: 4 targets, 2 parameters
prof_E, prof_c = D.min(axis=1), D.min(axis=0)
DM = D[-1] - D[-1].min()  # model M on its own (one parameter)
e0_flat = float(E0S[np.argmax(prof_E <= prof_E.min() + 1e-9)])  # smallest grid E0 at which the profile is at the minimum


def spread(mask):
    """45 deg predictions over a region of the grid, against the measured 95% CI of the mean."""
    edges = mask[0].any() or mask[:, 0].any() or mask[:, -1].any()  # E0 = 0.40, c0 = 0.40 or 1.44 (top row is inf)
    r = dict(cells=int(mask.sum()), touches_grid_edge=bool(edges),
             c0=[float(C[mask].min()), float(C[mask].max())], E0_min=float(E[mask].min()),
             E0_unbounded=bool(mask[-1].any()))
    for q, v in (("UTS", P45), ("fail_stretch", L45)):
        lo, hi = float(v[mask].min()), float(v[mask].max())
        cl, ch = CI45[q]
        r[q] = dict(range=[lo, hi], ci95_measured=[float(cl), float(ch)],
                    overlap=[max(lo, cl), min(hi, ch)] if max(lo, cl) <= min(hi, ch) else None)
    return r


regions = {"profile_1dof": D <= Q1, "joint_2dof": D <= Q2, "profile_1dof_scaled": D <= Q1 * s2,
           "joint_2dof_scaled": D <= Q2 * s2}
mM = np.zeros_like(D, bool)
mM[-1] = DM <= Q1
res = dict(
    source="surrogate: cached elastic paths cut at first onset; no full damage simulation; nothing refitted",
    grid=dict(E0=[E0S[0], E0S[-1]], c0=[C0S[0], C0S[-1]], step=0.001, top_row="E0 = inf (model M)",
              max_fibre_strain={a: float(CUR[a]["E"][-1]) for a in e2.ANGLES},
              max_I1m3={a: float(CUR[a]["I"][-1]) for a in e2.ANGLES},
              min_delta_on_edges=dict(E0_low=float(D[0].min()), c0_low=float(D[:, 0].min()), c0_high=float(D[:, -1].min()))),
    minimum=dict(obj=omin, grid_min=float(OBJ.min()), at_grid=[float(E[np.unravel_index(OBJ.argmin(), OBJ.shape)]),
                 float(C[np.unravel_index(OBJ.argmin(), OBJ.shape)])], stored_FM=CAL["FM"], stored_M_obj=CAL["M"]["obj"],
                 residual_dof=2, p_value=float(chi2.sf(omin, 2)), scale_s2=s2),
    thresholds=dict(dof1=Q1, dof2=Q2, dof1_scaled=Q1 * s2, dof2_scaled=Q2 * s2),
    E0_flat_from=e0_flat,
    intervals=dict(E0=interval(E0S, prof_E, Q1), c0=interval(C0S, prof_c, Q1), c0_M=interval(C0S, DM, Q1),
                   E0_scaled=interval(E0S, prof_E, Q1 * s2), c0_scaled=interval(C0S, prof_c, Q1 * s2),
                   c0_M_scaled=interval(C0S, DM, Q1 * s2)),
    predictions_45={k: spread(m) for k, m in regions.items()} | {"M_profile_1dof": spread(mM)},
    at_fits={n: dict(UTS=float(onset(45, CAL[n]["E0"], CAL[n]["c0"])[1]),
                     fail_stretch=float(onset(45, CAL[n]["E0"], CAL[n]["c0"])[0])) for n in ("FM", "M")},
    profiles=dict(E0=E0S.tolist(), dE0=prof_E.tolist(), c0=C0S.tolist(), dc0=prof_c.tolist(), dc0_M=DM.tolist()))
assert res["intervals"]["E0"]["hi_at_edge"] and abs(e0_flat - CAL["FM"]["E0"]) < 0.03  # flat in E0 up to inf

# ---- grid file (every 5th line: step 0.005) and figure
sub = (slice(None, None, 5), slice(None, None, 5))
np.savetxt(CSV, np.c_[E[sub].ravel(), C[sub].ravel(), OBJ[sub].ravel(), D[sub].ravel(), P45[sub].ravel(), L45[sub].ravel()],
           delimiter=",", fmt=["%.3f", "%.3f", "%.4f", "%.4f", "%.3f", "%.4f"],
           header="E0,c0,obj,delta_obj,UTS45_MPa,fail_stretch45", comments="")  # E0 = 1.55 is E0 = inf (model M)

blue = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
fig, ax = plt.subplots(1, 4, figsize=(W2, 2.1), layout="constrained")
pc = ax[0].pcolormesh(E0S[::2], C0S[::2], np.log10(1 + D[::2, ::2].T), cmap=blue, shading="nearest", rasterized=True)
ax[0].contour(E0S, C0S, D.T, [Q1, Q2], colors=[INK, INK2], linewidths=0.8, linestyles=["-", "--"])
ax[0].plot(CAL["FM"]["E0"], CAL["FM"]["c0"], "o", ms=3, color=C2)
ax[0].set(xlabel="$E_0$ (right edge = $\\infty$, model M)", ylabel="$c_0$")
fig.colorbar(pc, ax=ax[0], label="log$_{10}$(1 + Δobj)", shrink=0.9)
ax[1].plot(E0S, prof_E, color=C1, label="FM")
ax[1].set(xlabel="$E_0$", ylabel="profile Δobj", ylim=(0, 45), xlim=(0.5, 1.55))
ax[2].plot(C0S, prof_c, color=C1, label="FM")
ax[2].plot(C0S, DM, color=C2, ls="--", label="M")
ax[2].set(xlabel="$c_0$", ylim=(0, 45), xlim=(0.55, 0.9))
ax[2].legend(loc="upper center")
for a in ax[1:3]:
    for q, ls in ((Q1, "-"), (Q1 * s2, ":")):
        a.axhline(q, color=INK2, lw=0.6, ls=ls)
ax[1].text(1.53, Q1 + 1, "95%", ha="right", color=INK2)
ax[1].text(1.53, Q1 * s2 + 1, "95%, scaled", ha="right", color=INK2)
m = regions["joint_2dof"]
ax[3].add_patch(plt.Rectangle((CI45["fail_stretch"][0], CI45["UTS"][0]), np.ptp(CI45["fail_stretch"]), np.ptp(CI45["UTS"]),
                              fc="none", ec=INK2, lw=0.8, ls="--", label="measured 95% CI"))
ax[3].plot(L45[regions["joint_2dof_scaled"]], P45[regions["joint_2dof_scaled"]], ".", ms=1, color="#84b9f3", rasterized=True,
           label="Δ ≤ %.1f (scaled)" % (Q2 * s2))
ax[3].plot(L45[m], P45[m], ".", ms=1.5, color=C1, rasterized=True, label="Δ ≤ %.2f" % Q2)
ax[3].plot(T3[(45, "Middle")]["fail_stretch"], T3[(45, "Middle")]["UTS_MPa"], "s", ms=3, color=INK, label="measured mean")
ax[3].set(xlabel="45° failure stretch", ylabel="45° UTS (MPa)")
for x in ax[3].legend(loc="upper left", handlelength=1).legend_handles:
    if getattr(x, "get_marker", lambda: None)() == ".":
        x.set_markersize(5)  # legend copies only; the plotted points keep their size
panel_labels(ax)
FIG.parent.mkdir(exist_ok=True)
fig.savefig(FIG)
res["wall_s"] = time.time() - t0
OUT.write_text(json.dumps(res, indent=1, default=float))
print(json.dumps({k: v for k, v in res.items() if k not in ("profiles",)}, indent=1, default=float))
