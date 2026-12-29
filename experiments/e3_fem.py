"""E3f: the E3x pure-shear tear test with explicit dynamic finite elements (sim/fem_explicit.py).

Only the solver differs from E3x (experiments/e3_xpbd.py): same meshes (sim.mesh.trouser, same seeds), damage model
and zone (e3_xpbd.setup), clamps, cosine-eased pull to 1.35 over 0.02 s with the grip targets at the E3x row times
(every 100 E3x substeps, linear in between), stop rule and metrics (e3_xpbd.metrics). Central difference with lumped
masses, dt = SF_RUN x the element-bound critical step (below), no damping, damage frozen during every time step and
updated after it from the end-of-step positions.

Verification (fixed 2 % tolerance, as E1):
  uni   E1 strip (20 x 6 mm, sliding grips), cosine pull to 1.5 over 0.05 s at Langer 0 / 90, h = 0.5 / 0.25:
        nominal stress vs the closed-form uniaxial GOH response (lambda >= 1.1).
  wave  pulse in the laterally constrained strip pre-stretched to 1.1 (e1_extra.job_wave set-up), every E3x h,
        pulse lengths 2 and 5 mm: speed vs sqrt(C / rho).
  xpbd  E3x specimen at h = 0.4, seed 0, damage switched off: reaction, U and K per row vs XPBD verification mode.
  stab  homogeneous uniaxial state (strip, stretch 1.3): global critical step 2 / omega_max (dense eigenproblem) vs the
        element bound; perturbation growth at 0.98 and 1.02 x the global critical step.
Usage: python experiments/e3_fem.py verify [uni wave xpbd stab] | screen h sf | jobs [sf] | one variant h seed [sf]
       | report
jobs [sf] prints the run list as "variant h seed sf" lines for `one`; runs at an sf other than SF_RUN are written to
results/e3_fem/sf<sf>/.
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import glob  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.linalg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import e1_extra as E1X  # noqa: E402
from experiments import e1_verification as E1  # noqa: E402
from experiments import e3_pureshear as PS  # noqa: E402
from experiments import e3_xpbd as X3  # noqa: E402
from sim import fem_explicit as fem  # noqa: E402
from sim import mesh, xpbd  # noqa: E402
from sim.damage import DamageParams  # noqa: E402
from sim.damage_nb import DamageNB, step_coupled  # noqa: E402
from sim.material import GOH_SKIN as P, analytic_uniaxial, fibre_dirs  # noqa: E402

OUT = ROOT / "results" / ("e3_onset_fm/fem" if PS.ONSET_E2 else "e3_fem")   # E3_ONSET=e2: own folder
TOL = 0.02
# Fracture runs use dt = SF_RUN x the element-bound critical step: at SF = 0.8 (stability alone) the toughness is not
# converged in dt (seed 0, h = 0.4 mm: G_c/G 1.33, 1.17, 1.12, 1.08, 1.07 at SF = 0.8, 0.4, 0.2, 0.1, 0.05).
SF_RUN = 0.1
HS = [0.6, 0.4, 0.28, 0.2, 0.14]


def _dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))


def no_damage(st):
    """A DamageNB that never starts (E0 = c0 = inf): factors stay 1."""
    return DamageNB(st.X, st.T, st.A, P, DamageParams())


# ------------------------------------------------------------------ fracture runs
def run(variant, h, seed, G=5.0, damage=True, tag="", out_dir=None, sf=SF_RUN, T_load=None, lam_end=None, trace=False,
        ckpt=None, ckpt_every=1800.0):
    """One E3f run (same loop as e3_xpbd.run with the XPBD call replaced). damage=False: zone emptied (no damage).
    T_load, lam_end: loading time and final stretch (None = those of E3x); trace: as in e3_xpbd.run.
    ckpt: checkpoint file (None = off). The run resumes from it if it exists and rewrites it every ckpt_every s of wall
    time, after a row, so a run resumed from it is identical to an uninterrupted one (wall and cpu are summed)."""
    T_load = X3.T_LOAD if T_load is None else T_load
    lam_end = X3.LAM_END if lam_end is None else lam_end
    t0, cpu = time.time(), time.process_time()
    st, dmg, top, bot, c = X3.setup(variant, h, seed, G)
    if not damage:
        dmg.zone[:] = False
    fem.prepare(st, X3.RHO, P, dmg)
    dt_x = X3.DT_H * h                     # E3x substep; rows every SEG of them, as E3x
    n_tot = int(round(T_load / dt_x))
    lam_of = lambda k: 1 + (lam_end - 1) * 0.5 * (1 - np.cos(np.pi * min(k, n_tot) / n_tot))  # noqa: E731
    free = ~st.fixed
    react = lambda: [xpbd.reaction_force(st, P, *dmg.factors(), nodes)[1] for nodes in (top, bot)]  # noqa: E731
    rows, k, Wext, R0, lam0 = [], 0, 0.0, [0.0, 0.0], 1.0
    wall0 = cpu0 = 0.0  # wall and cpu of earlier sessions of a resumed run
    if ckpt is not None and Path(ckpt).exists():
        st, dmg, rows, k, Wext, R0, lam0, wall0, cpu0 = pickle.loads(Path(ckpt).read_bytes())
    saved = time.time()
    while k < n_tot:
        if ckpt is not None and time.time() - saved > ckpt_every:
            tmp = Path(ckpt).with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps((st, dmg, rows, k, Wext, R0, lam0, wall0 + time.time() - t0,
                                          cpu0 + time.process_time() - cpu)))
            tmp.replace(ckpt)
            saved = time.time()
        k += X3.SEG
        lam = lam_of(k)
        tg = st.x.copy()
        tg[top | bot, 1] = st.X[top | bot, 1] * lam
        fem.advance(st, dmg, X3.SEG * dt_x, tg, sf=sf)
        R = react()
        dy = 0.5 * PS.H0 * (lam - lam0)
        Wext += 0.5 * (R[0] + R0[0]) * dy - 0.5 * (R[1] + R0[1]) * dy
        R0, lam0 = R, lam
        s_m, s_f, alive = dmg.factors()
        U = xpbd.energies(st, P, s_m, s_f, alive)[0]
        K = 0.5 * float((st.mass[:, None] * st.v ** 2 * free).sum())
        dead = ~alive
        tip = float(c[dead, 0].max()) if dead.any() else PS.A0
        rows.append(dict(lam=lam, t=k * dt_x, F=R[0], Wext=Wext, U=U, K=K, D=dmg.dissipated, Er=dmg.eroded,
                         tip=tip, n_dead=int(dead.sum()), steps=st.steps, **(X3.fronts(dmg, c) if trace else {})))
        if tip > PS.L - 6.0:
            break
    out = dict(variant=variant, h=h, seed=seed, G=G, m=len(st.T), lam_c=PS.lam_c(G), rows=rows,
               oversized=int(dmg.oversized.sum()), sf=sf, steps=st.steps, dt_min=st.dt_min, dt_max=st.dt_max,
               dt_mean=st.t / st.steps, dt_ratio_max=st.dt_ratio_max, inverted=st.n_inverted,
               cpu=cpu0 + time.process_time() - cpu, wall=wall0 + time.time() - t0,
               dead_xy=c[~dmg.alive].tolist(), d_dead=dmg.d_f[~dmg.alive].tolist(),
               damaged_alive_xy=c[dmg.alive & (dmg.d_f.max(1) > 0.1)].tolist(),
               area_dead=st.area[~dmg.alive].tolist(), Df_dead=dmg.D_f[~dmg.alive].tolist(),
               g_dead=(dmg.Y0 + dmg.s_on * dmg.Es)[~dmg.alive].tolist(), **(X3.traced(dmg) if trace else {}))
    if T_load != X3.T_LOAD or lam_end != X3.LAM_END:
        out.update(T_load=T_load, lam_end=lam_end)
    _dump((out_dir or OUT) / f"e3f_{variant}_h{h:g}_s{seed}_G{G:g}{tag}.json", out)
    return out


def out_path(variant, h, seed, sf=SF_RUN):
    """Result file of `one variant h seed sf`: SF_RUN runs in results/e3_fem/, others in results/e3_fem/sf<sf>/."""
    return (OUT if sf == SF_RUN else OUT / f"sf{sf:g}") / f"e3f_{variant}_h{h:g}_s{seed}_G5.json"


def jobs(sf=SF_RUN):
    """Full run list, finest mesh first, as "variant h seed sf" lines."""
    return [f"{v} {h:g} {s} {sf:g}" for h in sorted(HS) for v in ("cb", "levine") for s in (0, 1, 2)]


# ------------------------------------------------------------------ verification
def v_uni(h, ang):
    """E1a set-up with the explicit solver; grip targets every 50 x (4e-7 s/mm x h) on the cosine path, as E1."""
    st, left, right = E1.strip(h, ang)
    dmg = no_damage(st)
    fem.prepare(st, E1.RHO, P, dmg)
    ones = dmg.factors()
    T_load, dt_x, seg = E1.T_LOAD, 4e-7 * h, 50
    grid = E1.LAM_GRID
    lam_of = lambda t: 1 + (grid[-1] - 1) * 0.5 * (1 - np.cos(np.pi * min(t, T_load) / T_load))  # noqa: E731
    n_rec = np.round(T_load * np.arccos(1 - 2 * (grid - 1) / (grid[-1] - 1)) / np.pi / dt_x).astype(int)
    out, k, Wext, R0, l0, cpu = [], 0, 0.0, 0.0, 1.0, time.process_time()
    for n_end in n_rec:
        while k < n_end:
            n = min(seg, n_end - k)
            k += n
            tg = st.x.copy()
            tg[right, 0] = E1.L * lam_of(k * dt_x)
            fem.advance(st, dmg, n * dt_x, tg, update=False)
            R = xpbd.reaction_force(st, P, *ones, right)[0]
            lam = lam_of(k * dt_x)
            Wext += 0.5 * (R + R0) * E1.L * (lam - l0)
            R0, l0 = R, lam
        U, K = fem.energies(st, dmg)
        out.append([lam_of(k * dt_x), R0 / E1.W, U, K, Wext])
    a = np.array(out)
    ref = np.array([analytic_uniaxial(q, P, E1.FIBRE[ang])[2] for q in a[:, 0]])
    err = a[:, 1] / ref - 1
    sel = a[:, 0] >= 1.1 - 1e-9
    return dict(h=h, ang=ang, m=len(st.T), lam=a[:, 0], P=a[:, 1], ref=ref, err=err,
                max_err=float(np.abs(err[sel]).max()), KU_max=float((a[sel, 3] / a[sel, 2]).max()),
                resid_end=float((a[-1, 4] - a[-1, 2] - a[-1, 3]) / a[-1, 4]), steps=st.steps,
                dt_mean=st.t / st.steps, dt_ratio_max=st.dt_ratio_max, inverted=st.n_inverted,
                cpu=time.process_time() - cpu)


def v_wave(ang, h, ell):
    """e1_extra.job_wave with the explicit solver: dt = SF x the element bound at the pre-stretched state."""
    X, T = mesh.rectangle(E1X.WL, E1X.WW, h, 0)
    left, right, bot, top = E1X.rectangle_sets(X, E1X.WL, E1X.WW)
    fixed = np.zeros((len(X), 2), bool)
    fixed[left | right, 0] = True
    fixed[bot | top, 1] = True
    A = fibre_dirs(np.deg2rad(ang), P["gamma"], len(T))
    c, C = E1X.wave_speed(A[0])
    tau, amp = ell / c, E1X.EPS_P * ell / np.pi
    sta = [np.flatnonzero(np.abs(X[:, 0] - xs) <= 0.5 * h) for xs in E1X.X_ST]
    X0 = X * [E1X.LAM0, 1.0]
    sig, dt = [], None
    for a in (amp, 0.0):
        st = xpbd.make_state(X, T, A, E1X.RHO, fixed)
        st.x[:] = X0
        dmg = no_damage(st)
        fem.prepare(st, E1X.RHO, P, dmg)
        dt = fem.SF * st.dt_crit_now if dt is None else dt
        n = int(np.ceil((E1X.X_ST[1] + 2 * ell) / c / dt))
        s = np.empty((n, 2))
        for k in range(n):
            t = (k + 1) * dt
            tg = X0.copy()
            tg[left, 0] += a * np.sin(np.pi * min(t, tau) / tau) ** 2
            fem.advance(st, dmg, dt, tg, update=False, dt_fixed=dt)
            s[k] = [st.x[i, 0].mean() for i in sta]
        sig.append(s)
    d = sig[0] - sig[1]
    xbar = [float(X[i, 0].mean()) for i in sta]
    c_meas = (xbar[1] - xbar[0]) / E1X.delay(d[:, 0], d[:, 1], dt)
    return dict(ang=ang, h=h, ell=ell, c_theory=c, c_meas=c_meas, err=c_meas / c - 1, dt=dt,
                courant=dt * c / h, n=n, inverted=st.n_inverted, dt_ratio_max=st.dt_ratio_max)


def v_xpbd(h=0.4, seed=0):
    """E3x specimen, damage off: explicit FEM vs XPBD verification mode, row by row."""
    r_f = run("cb", h, seed, damage=False, tag="_nodamage", sf=fem.SF)
    st, dmg, top, bot, c = X3.setup("cb", h, seed, 5.0)
    dmg.zone[:] = False
    dt = X3.DT_H * h
    n_tot = int(round(X3.T_LOAD / dt))
    rows, k, cpu = [], 0, time.process_time()
    while k < n_tot:
        k += X3.SEG
        lam = 1 + (X3.LAM_END - 1) * 0.5 * (1 - np.cos(np.pi * min(k, n_tot) / n_tot))
        tg = st.x.copy()
        tg[top | bot, 1] = st.X[top | bot, 1] * lam
        step_coupled(st, dmg, X3.SEG * dt, X3.SEG, tg)
        s = dmg.factors()
        U = xpbd.energies(st, P, *s)[0]
        K = 0.5 * float((st.mass[:, None] * st.v ** 2 * ~st.fixed).sum())
        rows.append([lam, xpbd.reaction_force(st, P, *s, top)[1], U, K])
    x = np.array(rows)
    f = np.array([[q["lam"], q["F"], q["U"], q["K"], q["Wext"]] for q in r_f["rows"]])
    assert np.allclose(x[:, 0], f[:, 0])
    sel = x[:, 0] >= 1.05
    dF, dU = f[sel, 1] / x[sel, 1] - 1, f[sel, 2] / x[sel, 2] - 1
    return dict(h=h, seed=seed, lam=x[:, 0], F_xpbd=x[:, 1], F_fem=f[:, 1], U_xpbd=x[:, 2], U_fem=f[:, 2],
                K_xpbd=x[:, 3], K_fem=f[:, 3], max_dF=float(np.abs(dF).max()), max_dU=float(np.abs(dU).max()),
                dF_end=float(dF[-1]), KU_fem=float((f[sel, 3] / f[sel, 2]).max()),
                KU_xpbd=float((x[sel, 3] / x[sel, 2]).max()),
                resid_fem=float((f[-1, 4] - f[-1, 2] - f[-1, 3]) / f[-1, 4]), cpu_xpbd=time.process_time() - cpu,
                cpu_fem=r_f["cpu"], steps_fem=r_f["steps"], substeps_xpbd=st.substeps)


def global_K(st, s_m, s_f, alive, bound=False):
    """Assembled tangent stiffness (2n x 2n, dense) from the analytic element tangents."""
    n = len(st.x)
    K = np.zeros((2 * n, 2 * n))
    F_all = xpbd.element_F(st)
    for e in np.flatnonzero(alive):
        H = fem.tangent(F_all[e], st.A[e], s_m[e], s_f[e, 0], s_f[e, 1], P["mu"], P["k1"], P["k2"], P["kappa"], bound)
        G = np.vstack([-st.Dm_inv[e, 0] - st.Dm_inv[e, 1], st.Dm_inv[e, 0], st.Dm_inv[e, 1]])  # grad N_a (3,2)
        B = np.zeros((4, 6))  # dF_ij / du_(a,i), F flattened 2i + j
        for a_ in range(3):
            for i in range(2):
                B[2 * i:2 * i + 2, 2 * a_ + i] = G[a_]
        dofs = np.ravel([[2 * v, 2 * v + 1] for v in st.T[e]])
        K[np.ix_(dofs, dofs)] += st.area[e] * B.T @ H @ B
    return K


def v_stab(h=0.5, ang=0, lam=1.3, n_steps=3000):
    st, left, right = E1.strip(h, ang)
    l2 = analytic_uniaxial(lam, P, E1.FIBRE[ang])[0]
    st.x[:] = st.X * [lam, l2]  # exact homogeneous uniaxial state (sliding grips)
    dmg = no_damage(st)
    fem.prepare(st, E1.RHO, P, dmg)
    free = ~st.fixed.ravel()
    s = dmg.factors()
    K = global_K(st, *s)[np.ix_(free, free)]
    M = np.repeat(st.mass, 2)[free]
    w2 = scipy.linalg.eigh(K, np.diag(M), eigvals_only=True, subset_by_index=[len(M) - 1, len(M) - 1])[0]
    dt_glob = 2.0 / np.sqrt(w2)
    resid = float(np.abs(st.acc * st.mass[:, None]).max() / np.abs(xpbd.reaction_force(st, P, *s, right)[0]))
    x_eq, bound = st.x.copy(), st.dt_crit_now
    growth = {}
    rng = np.random.default_rng(0)
    pert = 1e-9 * rng.standard_normal(st.x.shape) * ~st.fixed
    for fac in (0.98, 1.02, fem.SF * bound / dt_glob):
        st.x[:] = x_eq + pert
        st.v[:] = 0.0
        fem.prepare(st, E1.RHO, P, dmg)
        dt = fac * dt_glob
        fem.advance(st, dmg, n_steps * dt, None, update=False, dt_fixed=dt)
        g = np.abs(st.x - x_eq).max() / np.abs(pert).max()
        growth[f"{fac:.4f}"] = float(g) if np.isfinite(g) else np.inf  # overflow: unstable
    return dict(h=h, ang=ang, lam=lam, dt_glob=dt_glob, dt_elem_bound=bound,
                bound_over_glob=bound / dt_glob, dt_used_over_glob=fem.SF * bound / dt_glob,
                eq_resid=resid, growth=growth, n_steps=n_steps)


def verify(parts):
    res = {}
    if "uni" in parts:
        res["uni"] = [v_uni(h, ang) for h in (0.5, 0.25) for ang in (0, 90)]
        for r in res["uni"]:
            print(f"uni h={r['h']} ang={r['ang']}: max err {100 * r['max_err']:.3f} %, KE/U {r['KU_max']:.1e}, "
                  f"resid {r['resid_end']:+.4f}, dt/h {r['dt_mean'] / r['h']:.3g}, cpu {r['cpu']:.0f}s", flush=True)
        _dump(OUT / "verify_uni.json", res["uni"])
    if "wave" in parts:
        res["wave"] = [v_wave(ang, h, ell) for ang in (0, 90) for ell in E1X.ELL for h in HS]
        for r in res["wave"]:
            print(f"wave ang={r['ang']} ell={r['ell']} h={r['h']}: err {100 * r['err']:+.2f} %, courant "
                  f"{r['courant']:.2f}", flush=True)
        _dump(OUT / "verify_wave.json", res["wave"])
    if "xpbd" in parts:
        res["xpbd"] = v_xpbd()
        r = res["xpbd"]
        print(f"xpbd h={r['h']}: max dF {100 * r['max_dF']:.3f} %, max dU {100 * r['max_dU']:.3f} %, "
              f"resid fem {r['resid_fem']:+.4f}, cpu fem {r['cpu_fem']:.0f}s xpbd {r['cpu_xpbd']:.0f}s", flush=True)
        _dump(OUT / "verify_xpbd.json", r)
    if "stab" in parts:
        res["stab"] = [v_stab(0.5, ang) for ang in (0, 90)]
        for r in res["stab"]:
            print(f"stab ang={r['ang']}: dt_glob {r['dt_glob']:.3e}, element bound / global {r['bound_over_glob']:.3f}, "
                  f"used / global {r['dt_used_over_glob']:.3f}, growth {r['growth']}", flush=True)
        _dump(OUT / "verify_stab.json", res["stab"])


# ------------------------------------------------------------------ report
def crack_speed(r, x0=11.0, x1=32.0):
    """Mean tip speed (m/s) while the tip is in (x0, x1): first and last row in the window."""
    R = [q for q in r["rows"] if x0 < q["tip"] < x1]
    if len(R) < 2 or R[-1]["t"] == R[0]["t"]:
        return np.nan
    return (R[-1]["tip"] - R[0]["tip"]) / (R[-1]["t"] - R[0]["t"]) / 1e3


def burst_speed(r, x0=11.0, x1=32.0):
    """Tip speed (m/s) while it moves: advance over the rows in which the tip moved / their duration (tip 11-32 mm)."""
    R = r["rows"]
    adv = dt = 0.0
    for a, b in zip(R[:-1], R[1:]):
        if x0 < b["tip"] < x1 and b["tip"] > a["tip"]:
            adv, dt = adv + b["tip"] - a["tip"], dt + b["t"] - a["t"]
    return adv / dt / 1e3 if dt > 0 else np.nan


def collect(pattern):
    out = {}
    for p in sorted(glob.glob(pattern)):
        r = json.load(open(p))
        s = X3.metrics(r)
        s["speed"] = crack_speed(r)
        s["burst"] = burst_speed(r)
        s["torn"] = "G_end" in s
        q = r["rows"][-1]
        s["G_end_any"] = (q["D"] + q["Er"]) / max(q["tip"] - PS.A0, 1e-9)   # also for runs that skip the window
        out[(r["variant"], r["h"], r["seed"])] = (r, s)
    return out


def table(src, v, key, scale=1.0):
    g = {}
    for (vv, h, sd), (r, s) in src.items():
        if vv == v and s["torn"] and np.isfinite(s.get(key, np.nan)):
            g.setdefault(h, []).append(s[key] * scale)
    return {h: (float(np.mean(a)), float(np.std(a, ddof=1)) if len(a) > 1 else 0.0, len(a)) for h, a in sorted(g.items())}


def spread(g):
    mu = [m for m, _, _ in g.values()]
    return (max(mu) - min(mu)) / np.mean(mu) if len(mu) > 1 else np.nan


def slope_ci(src, v):
    """Least-squares slope of G_c/G against ln h over all torn runs, with its 95 % CI."""
    from scipy import stats
    pts = [(np.log(h), s["G_end"] / 5) for (vv, h, sd), (r, s) in src.items() if vv == v and s["torn"]]
    if len(pts) < 3:
        return np.nan, np.nan, np.nan
    x, y = np.array(pts).T
    fit = stats.linregress(x, y)
    t = stats.t.ppf(0.975, len(x) - 2)
    return fit.slope, fit.slope - t * fit.stderr, fit.slope + t * fit.stderr


def size_class(S):
    """Spread S over the element sizes: small below 21.8 % (spread of the 1/h threshold in XPBD), large from 40 %."""
    if not np.isfinite(S):
        return "open"
    return "small" if S < 0.218 else "large" if S >= 0.40 else "medium"


def report():
    srcs = [("FEM", collect(str(OUT / "e3f_*_G5.json"))), ("FEM SF 0.4", collect(str(OUT / "sf0.4" / "e3f_*_G5.json"))),
            ("XPBD", collect(str(X3.RES / "e3x_*_G5.json")))]
    srcs = [(n, src) for n, src in srcs if src]
    hs = sorted({k[1] for _, src in srcs for k in src if k[0] in ("cb", "levine")})
    L = ["# E3f: the E3x tear test with explicit dynamic FEM", "",
         f"FEM = explicit FEM at dt = {SF_RUN:g} x the element-bound critical step; FEM SF 0.4 = same at 0.4; "
         "XPBD = the stored E3x runs (verification mode). Spread = (max - min) / mean of the "
         "per-size means; runs whose tip never reaches the window (no G_end) are excluded and listed below.", ""]
    metrics = [("G_end", "G_c/G = G_end/G", 1 / 5), ("G_dmg", "G_dmg/G", 1 / 5), ("band_mm", "eroded band (mm)", 1.0),
               ("speed", "mean crack speed incl. arrests, tip 11-32 mm (m/s)", 1.0),
               ("burst", "crack speed while the tip moves, tip 11-32 mm (m/s)", 1.0),
               ("budget_resid", "energy residual (W_ext - U - K - D - eroded)/W_ext at the end", 1.0),
               ("K_end_over_Wext", "K/W_ext at the end", 1.0), ("lam_run", "stretch when the tip passes 11 mm", 1.0)]
    summ = {}
    for key, title, sc in metrics:
        L += [f"## {title}: mean +- SD (n)", "", "| solver | variant | " + " | ".join(f"h = {h:g}" for h in hs)
              + " | spread |", "|---|---|" + "---|" * (len(hs) + 1)]
        for name, src in srcs:
            for v in ("cb", "levine"):
                g = table(src, v, key, sc)
                if not g:
                    continue
                summ[(name, v, key)] = dict(per_h={f"{h:g}": g[h] for h in g}, spread=spread(g))
                sp = "-" if key in ("budget_resid", "K_end_over_Wext") else f"{100 * spread(g):.1f} %"  # spread of ~0: no meaning
                L.append(f"| {name} | {v} | " + " | ".join(f"{g[h][0]:.3f} +- {g[h][1]:.3f} ({g[h][2]})" if h in g
                                                          else "-" for h in hs) + f" | {sp} |")
        L.append("")
    L += ["## Band thickness in element widths (band_mm / h), mean", "", "| solver | variant | "
          + " | ".join(f"h = {h:g}" for h in hs) + " |", "|---|---|" + "---|" * len(hs)]
    for name, src in srcs:
        for v in ("cb", "levine"):
            g = table(src, v, "band_mm")
            if g:
                L.append(f"| {name} | {v} | " + " | ".join(f"{g[h][0] / h:.2f}" if h in g else "-" for h in hs) + " |")
    qs = {}
    for pth in glob.glob(str(X3.RES / "e3_ps_cb_h*_s*_G5.json")):
        r = json.load(open(pth))
        q = PS.summarise(r)
        if q:
            qs.setdefault(r["h"], []).append(q["G_end"] / 5)
    L += ["", "## Slope of G_c/G against ln h (all torn runs), 95 % CI; gap to the quasi-static crack band", ""]
    for name, src in srcs:
        for v in ("cb", "levine"):
            b, lo, hi = slope_ci(src, v)
            if np.isfinite(b):
                L.append(f"- {name} {v}: {b:+.3f} (95 % CI {lo:+.3f} to {hi:+.3f})")
    for name, src in srcs:
        g = table(src, "cb", "G_end", 1 / 5)
        L.append(f"- {name} cb vs quasi-static cb (mean G_c/G): " + ", ".join(
            f"h = {h:g}: {g[h][0]:.3f} vs {np.mean(qs[h]):.3f} ({100 * (g[h][0] / np.mean(qs[h]) - 1):+.1f} %)"
            for h in sorted(qs) if h in g))
    out = {}
    L += ["", "## Spread over the element sizes", ""]
    for name, src in srcs:
        S = summ.get((name, "cb", "G_end"), {}).get("spread", np.nan)
        every = {}
        for (v, h, _), (_, s) in src.items():
            if v == "cb":
                every.setdefault(h, []).append(s["G_end_any"])
        SA = spread({h: (np.mean(a), 0.0, len(a)) for h, a in every.items()})
        size = size_class(S) if size_class(S) == size_class(SA) else "open"   # the excluded runs must not decide it
        out[name] = dict(S=S, size=size, below_10=bool(S < 0.10))
        L.append(f"- {name}: crack-band spread S = {100 * S:.1f} %" + (f" ({size})" if name != "XPBD" else ""))
    L += ["", "## Per FEM run", "", "| block | variant | h | seed | m | torn | G_c/G | G_dmg/G | band (mm) | speed | burst "
          "| resid | K/W_ext | steps | dt mean / h (s/mm) | max dt/dt_crit | inverted | cpu (s) | wall (s) | host |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, src in srcs:
        if name == "XPBD":
            continue
        for (v, h, sd), (r, s) in sorted(src.items()):
            L.append(f"| {name} | {v} | {h:g} | {sd} | {r['m']} | {'yes' if s['torn'] else 'NO'} | "
                     f"{s.get('G_end', np.nan) / 5:.3f} | {s.get('G_dmg', np.nan) / 5:.3f} | {s['band_mm']:.2f} | "
                     f"{s['speed']:.1f} | {s['burst']:.1f} | {s.get('budget_resid', np.nan):+.4f} | "
                     f"{s.get('K_end_over_Wext', np.nan):.3f} | {r['steps']} | {r['dt_mean'] / h:.3g} | "
                     f"{r['dt_ratio_max']:.3f} | {r['inverted']} | {r['cpu']:.0f} | {r['wall']:.0f} | "
                     f"{r.get('host', {}).get('machine', 'local')} |")
    xm = {k: srcs[-1][1][k][0]["m"] for k in srcs[-1][1]}
    mism = [k for _, src in srcs[:-1] for k in src if k in xm and src[k][0]["m"] != xm[k]]
    L += ["", f"Mesh check: element counts equal to the E3x run with the same (variant, h, seed): "
          f"{'all' if not mism else 'MISMATCH ' + str(mism)}."]
    _dump(OUT / "summary.json", dict(blocks={"|".join(k): v for k, v in summ.items()}, spread=out))
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "verify":
        verify(sys.argv[2:] or ["uni", "wave", "xpbd", "stab"])
    elif cmd == "one":  # one variant h seed [sf], a line of jobs
        v, h, s = sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
        sf = float(sys.argv[5]) if len(sys.argv) > 5 else SF_RUN
        path = out_path(v, h, s, sf)
        if path.exists():
            print(f"skip {v} h={h:g} s={s} sf={sf:g}")
        else:
            r = run(v, h, s, out_dir=path.parent, sf=sf)
            print(f"{v} h={h:g} s={s} sf={sf:g}: m={r['m']} steps={r['steps']} tip={r['rows'][-1]['tip']:.1f} "
                  f"lam={r['rows'][-1]['lam']:.3f} cpu={r['cpu']:.0f}s wall={r['wall']:.0f}s", flush=True)
    elif cmd == "screen":  # screen h sf: crack band, seed 0 -> results/e3_fem/screen/e3f_cb_h<h>_s0_G5_sf<sf>.json
        h, sf = float(sys.argv[2]), float(sys.argv[3])
        r = run("cb", h, 0, 5.0, True, f"_sf{sf:g}", OUT / "screen", sf)
        s = X3.metrics(r)
        print(f"h={h:g} sf={sf:g}: G_end/G {s.get('G_end', np.nan) / 5:.3f} G_dmg/G {s.get('G_dmg', np.nan) / 5:.3f} "
              f"band {s['band_mm']:.2f} speed {crack_speed(r):.1f} resid {s.get('budget_resid', np.nan):+.4f} "
              f"steps {r['steps']} max dt/dtc {r['dt_ratio_max']:.3f} cpu {r['cpu']:.0f}", flush=True)
    elif cmd == "jobs":  # jobs [sf]
        print("\n".join(jobs(float(sys.argv[2]) if len(sys.argv) > 2 else SF_RUN)))
    elif cmd == "report":
        report()
    else:
        print(__doc__)
