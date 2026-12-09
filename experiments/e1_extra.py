"""E1, more cases: XPBD verification beyond homogeneous uniaxial tension (verification mode).

Physical GOH_SKIN, rho = 1.1e-9 t/mm^3, no mass scaling, no damping, scalar solver. Every case runs at
dt_sub = 2e-7 s/mm x h and at twice that (substep convergence check), Langer 0 and 90 deg.
  box   homogeneous pure shear F = diag(lam, 1) and equibiaxial F = diag(lam, lam) in a 20 x 6 mm box with sliding
        edges (x prescribed on the ends, y on the long edges); end and edge reactions vs the closed form.
  cyc   E1 strip (sliding grips, uniaxial): load to 1.5, unload to 1, reload to 1.5.
  het   U-notched strip of E5 below damage onset: XPBD vs the Newton solver (sim/qs.py) on the same mesh.
  dmg   frozen damage d = 0.5 in fibre family 0, pure shear, every boundary node prescribed; average stress from
        the boundary reactions (sum R_i X_i / area) vs the closed form with that fibre term halved.
  wave  longitudinal pulse in a laterally constrained strip pre-stretched to 1.1; speed vs sqrt(C / rho).
Closed form: nominal stress of the plane-stress membrane at F = diag(l1, l2), written out by hand (independent of
sim/material.energy_parts; tests/test_e1_extra.py checks both against each other and against analytic_uniaxial).
Each job writes results/e1x/<job>.json (existing files are skipped). Tolerance: 2 % for every metric.
Usage: python experiments/e1_extra.py run [box cyc het dmg wave] | report      (E1X_PROCS processes, default 2)
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import e5_adaptive as E5  # noqa: E402  (notched-strip geometry, onset parameters)
from experiments.e1_verification import L, W, ref_curve, strip  # noqa: E402
from sim import mesh, xpbd  # noqa: E402
from sim.material import GOH_SKIN as P, energy_parts, fibre_dirs  # noqa: E402
from sim.qs import QS  # noqa: E402

OUT = ROOT / "results" / "e1x"
RHO, H, TOL = 1.1e-9, 0.5, 0.02
DT_H = (2e-7, 4e-7)                 # s/mm: verification substep / h, and twice it
T_LOAD = 0.05                       # s per loading leg (as E1)
LAM_MAX = {"ps": 1.5, "eb": 1.3, "dmg": 1.5}
D_FIX = 0.5                         # frozen damage of fibre family 0 (case dmg)
U_END, U_STEP, T_HET = 4.0, 0.25, 0.03   # notched strip: clamp displacement (mm), Newton increment, load time (s)
WL, WW, LAM0, EPS_P = 30.0, 2.0, 1.1, 1e-3   # wave strip (mm), pre-stretch, pulse strain amplitude
X_ST, ELL = (5.0, 15.0), (2.0, 5.0)        # stations (mm), pulse lengths c tau (mm)
HS_WAVE = (0.6, 0.4, 0.28, 0.2, 0.14)     # element sizes of E3x


def closed_form(l1, l2, A, s_f=(1.0, 1.0), p=P):
    """Nominal stress (2x2) at F = diag(l1, l2); A (2,2) fibre unit vectors, s_f = 1 - d per family.
    psi = mu/2 (I1 - 3) + sum_i s_i mu k1/(2 k2) (exp(k2 E_i^2) - 1) [E_i > 0], I1 = l1^2 + l2^2 + 1/(l1 l2)^2."""
    mu, k1, k2, kap = p["mu"], p["k1"], p["k2"], p["kappa"]
    I1 = l1**2 + l2**2 + 1.0 / (l1 * l2) ** 2
    dI1 = np.diag([2 * l1 - 2 / (l1**3 * l2**2), 2 * l2 - 2 / (l1**2 * l2**3)])
    out = 0.5 * mu * dI1
    for (c, s), sf in zip(A, s_f):
        E = kap * I1 + (1 - 3 * kap) * ((l1 * c) ** 2 + (l2 * s) ** 2) - 1
        if E > 0:
            dI4 = 2 * np.array([[l1 * c * c, l1 * c * s], [l2 * s * c, l2 * s * s]])  # d(a.C a)/dF = 2 (F a) a
            out = out + sf * mu * k1 * E * np.exp(k2 * E**2) * (kap * dI1 + (1 - 3 * kap) * dI4)
    return out


def wave_speed(A, lam0=LAM0):
    """sqrt(C / rho), C = dP11/dl1 at (lam0, 1): laterally constrained membrane, reference frame."""
    C = (closed_form(lam0 + 1e-6, 1.0, A)[0, 0] - closed_form(lam0 - 1e-6, 1.0, A)[0, 0]) / 2e-6
    return float(np.sqrt(C / RHO)), float(C)


def delay(a, b, dt):
    """Time shift of signal b behind signal a (s): cross-correlation peak, parabolic sub-sample fit."""
    cc = np.correlate(b, a, "full")
    k = int(np.argmax(cc))
    y0, y1, y2 = cc[k - 1], cc[k], cc[k + 1]
    return (k - (len(a) - 1) + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)) * dt


def drive(st, s_m, s_f, target, legs, dt, measure, seg=50):
    """Quasi-static path. Each leg (a, b, T_leg, grid) eases the load parameter q from a to b as
    a + (b - a)(1 - cos(pi t / T_leg)) / 2 (zero grip velocity at both ends); fixed DOFs follow target(q) (n,2),
    updated every seg substeps (as e1_verification.pull). Records [leg, q, U, K, *measure(st)] at the grid values."""
    alive = np.ones(len(st.T), bool)
    rows = []
    for j, (a, b, T_leg, grid) in enumerate(legs):
        q_of = lambda t: a + (b - a) * 0.5 * (1 - np.cos(np.pi * min(t, T_leg) / T_leg))  # noqa: E731
        n_rec = np.round(T_leg * np.arccos(1 - 2 * (np.asarray(grid) - a) / (b - a)) / np.pi / dt).astype(int)
        k = 0
        for n_end in n_rec:
            while k < n_end:
                n = min(seg, n_end - k)
                k += n
                xpbd.step(st, P, s_m, s_f, alive, n * dt, n, target(q_of(k * dt)))
            U, K = xpbd.energies(st, P, s_m, s_f, alive)
            rows.append([j, q_of(k * dt), U, K, *measure(st)])
    return np.array(rows)


def grid(a, b):
    return np.round(np.linspace(a, b, 51)[1:], 10)


def rectangle_sets(X, Lx, Wy):
    return (X[:, 0] < 1e-9, X[:, 0] > Lx - 1e-9, X[:, 1] < -Wy / 2 + 1e-9, X[:, 1] > Wy / 2 - 1e-9)


def max_rel(err, sel):
    return float(np.abs(np.asarray(err)[sel]).max())


# ------------------------------------------------------------------ jobs
def job_box(ang, mode, dt_h):
    """mode ps / eb: sliding-edge box; dmg: every boundary node prescribed, family 0 at d = D_FIX."""
    X, T = mesh.rectangle(L, W, H, 0)
    left, right, bot, top = rectangle_sets(X, L, W)
    fixed = np.zeros((len(X), 2), bool)
    if mode == "dmg":
        fixed[left | right | bot | top] = True
    else:
        fixed[left | right, 0] = True
        fixed[bot | top, 1] = True
    A = fibre_dirs(np.deg2rad(ang), P["gamma"], len(T))
    st = xpbd.make_state(X, T, A, RHO, fixed)
    m = len(T)
    s_m, s_f = np.ones(m), np.ones((m, 2))
    sf = (1.0 - D_FIX, 1.0) if mode == "dmg" else (1.0, 1.0)
    s_f[:, 0] = sf[0]
    ly = (lambda q: q) if mode == "eb" else (lambda q: 1.0)  # noqa: E731
    bnd, area = left | right | bot | top, st.area.sum()

    def measure(st):
        R = xpbd._elastic(st, P, s_m, s_f, np.ones(m, bool))[1]  # dU/dx per node = support reaction
        if mode == "dmg":
            return list((R[bnd].T @ X[bnd]).ravel() / area)      # [P11, P12, P21, P22]
        return [R[right, 0].sum() / W, R[top, 1].sum() / L]

    rows = drive(st, s_m, s_f, lambda q: X * [q, ly(q)], [(1.0, LAM_MAX[mode], T_LOAD, grid(1.0, LAM_MAX[mode]))],
                 dt_h * H, measure)
    lam = rows[:, 1]
    ref = np.array([closed_form(q, ly(q), A[0], sf) for q in lam])
    names = ["P11", "P12", "P21", "P22"] if mode == "dmg" else ["P11", "P22"]
    ref = ref.reshape(len(lam), 4)[:, [0, 1, 2, 3] if mode == "dmg" else [0, 3]]
    err = rows[:, 4:] / ref - 1
    sel = lam >= 1.1 - 1e-9
    out = dict(lam=lam, xpbd=rows[:, 4:], ref=ref, err=err, names=names, KU=rows[:, 3] / rows[:, 2],
               max_err={n: max_rel(err[:, i], sel) for i, n in enumerate(names)},
               max_KU=float((rows[sel, 3] / rows[sel, 2]).max()), m=m, inverted=st.n_inverted)
    if mode == "dmg":  # how far the undamaged closed form is from the damaged one (is the test discriminating)
        und = np.array([closed_form(q, 1.0, A[0]) for q in lam]).reshape(len(lam), 4)
        out["undamaged_P11_over_damaged"] = float((und[sel, 0] / ref[sel, 0]).min())
    return out


def job_cyc(ang, dt_h):
    st, left, right = strip(H, ang)
    m, X = len(st.T), st.X
    s_m, s_f = np.ones(m), np.ones((m, 2))
    legs = [(1.0, 1.5, T_LOAD, grid(1.0, 1.5)), (1.5, 1.0, T_LOAD, grid(1.5, 1.0)), (1.0, 1.5, T_LOAD, grid(1.0, 1.5))]
    measure = lambda st: [xpbd.reaction_force(st, P, s_m, s_f, np.ones(m, bool), right)[0] / W,  # noqa: E731
                          np.abs(st.x - X).max()]
    rows = drive(st, s_m, s_f, lambda q: X * [q, 1.0], legs, dt_h * H, measure)
    leg, lam, Pn = rows[:, 0].astype(int), rows[:, 1], rows[:, 4]
    ref = ref_curve(ang, lam)
    err = np.where(lam >= 1.1 - 1e-9, Pn / ref - 1, np.nan)
    key = np.round(lam, 4)  # recorded stretch is within ~2e-6 of the 0.01 grid
    e = [dict(zip(key[leg == j], err[leg == j])) for j in range(3)]
    common = [k for k in e[0] if k >= 1.1 - 1e-9 and k in e[1] and k in e[2]]
    # loop work per reference volume (MPa): load curve from (1, 0); unload curve from the end of loading
    lo, un = leg == 0, leg == 1
    W_load = np.trapezoid(np.r_[0.0, Pn[lo]], np.r_[1.0, lam[lo]])
    W_unload = -np.trapezoid(np.r_[Pn[lo][-1], Pn[un]], np.r_[lam[lo][-1], lam[un]])
    end_unload = np.flatnonzero(un)[-1]
    return dict(leg=leg, lam=lam, P=Pn, ref=ref, err=err, KU=rows[:, 3] / rows[:, 2],
                max_err_leg=[float(np.nanmax(np.abs(err[leg == j]))) for j in range(3)],
                path_unload=max(abs(e[1][k] - e[0][k]) for k in common),
                path_reload=max(abs(e[2][k] - e[0][k]) for k in common),
                loop=float(abs(W_load - W_unload) / W_load), W_load=float(W_load), W_unload=float(W_unload),
                lam_end_unload=float(lam[end_unload]), resid_disp=float(rows[end_unload, 5] / (0.5 * L)),
                resid_P=float(abs(Pn[end_unload]) / Pn[lo].max()), m=m, inverted=st.n_inverted)


def notched(ang):
    X, T = mesh.sent(E5.L, E5.W, E5.A0, h=H, band=E5.L, seed=0, tip_radius=E5.RTIP)
    A = fibre_dirs(np.deg2rad(ang), P["gamma"], len(T))
    return X, T, A, X[:, 0] < 2.0, X[:, 0] > E5.L - 2.0


def fibre_strain(F, A):
    _, _, _, _, J, E = energy_parts(F, A, P)
    I1 = np.einsum("mij,mij->m", F, F) + 1 / J**2
    return E, np.maximum(E.max(1) / E5.E0, (I1 - 3) / E5.C0)  # second: damage-onset indicator (E5)


def job_het(ang, dt_h):
    X, T, A, left, right = notched(ang)
    clamp, m = left | right, len(T)
    s_m, s_f, alive = np.ones(m), np.ones((m, 2)), np.ones(m, bool)
    u_grid = np.round(np.arange(1, round(U_END / U_STEP) + 1) * U_STEP, 10)
    qs, x, u0, ref = QS(X, T, A, P), X.copy(), 0.0, []
    for u in u_grid:  # Newton, incremental, linear predictor (as e5_adaptive.run)
        free = ~clamp
        x[free, 0] += (u - u0) * (X[free, 0] - 2.0) / (E5.L - 4.0)
        u0 = u
        x[right, 0] = X[right, 0] + u
        x, it, ok = qs.solve(x, np.repeat(clamp, 2), s_m, s_f, alive)
        ref.append((x.copy(), qs.internal_force(x, s_m, s_f, alive)[right, 0].sum(), ok))
    st = xpbd.make_state(X, T, A, RHO, clamp)
    snaps = []

    def measure(st):
        snaps.append(st.x.copy())
        return [xpbd.reaction_force(st, P, s_m, s_f, alive, right)[0]]

    rows = drive(st, s_m, s_f, lambda u: X + np.where(right[:, None], [u, 0.0], 0.0),
                 [(0.0, U_END, T_HET, u_grid)], dt_h * H, measure)
    dR, dx_max, dx_rms, dE, r_max, ok = [], [], [], [], [], []
    for (xq, Rq, okq), xx, R in zip(ref, snaps, rows[:, 4]):
        Eq, rq = fibre_strain(qs.element_F(xq), A)
        Ex, _ = fibre_strain(qs.element_F(xx), A)
        d = np.linalg.norm(xx - xq, axis=1)
        dR.append(R / Rq - 1)
        dx_max.append(d.max() / np.linalg.norm(xq - X, axis=1).max())
        dx_rms.append(np.sqrt((d**2).mean()) / np.linalg.norm(xq - X, axis=1).max())
        dE.append(np.abs(Ex - Eq).max() / Eq.max())
        r_max.append(rq.max())
        ok.append(bool(okq))
    sel = (u_grid >= 1.0 - 1e-9) & np.array(ok)
    return dict(u=u_grid, R_xpbd=rows[:, 4], R_newton=[r[1] for r in ref], newton_ok=ok, dR=dR, dx_max=dx_max,
                dx_rms=dx_rms, dE=dE, onset_indicator_max=r_max, KU=rows[:, 3] / rows[:, 2],
                max_dR=max_rel(dR, sel), max_dx=max_rel(dx_max, sel), max_dE=max_rel(dE, sel),
                n_compared=int(sel.sum()), m=m, inverted=st.n_inverted)


def job_wave(ang, h, dt_h, ell):
    X, T = mesh.rectangle(WL, WW, h, 0)
    left, right, bot, top = rectangle_sets(X, WL, WW)
    fixed = np.zeros((len(X), 2), bool)
    fixed[left | right, 0] = True
    fixed[bot | top, 1] = True
    A = fibre_dirs(np.deg2rad(ang), P["gamma"], len(T))
    m = len(T)
    s_m, s_f, alive = np.ones(m), np.ones((m, 2)), np.ones(m, bool)
    c, C = wave_speed(A[0])
    tau, amp, dt = ell / c, EPS_P * ell / np.pi, dt_h * h       # strain amplitude = amp pi / (c tau)
    n = int(np.ceil((X_ST[1] + 2 * ell) / c / dt))              # reflection reaches station 2 at (2 WL - 15) / c
    sta = [np.flatnonzero(np.abs(X[:, 0] - xs) <= 0.5 * h) for xs in X_ST]
    X0 = X * [LAM0, 1.0]
    sig = []
    for a in (amp, 0.0):  # pulse run and no-pulse run (removes the solver's drift from the exact state)
        st = xpbd.make_state(X, T, A, RHO, fixed)
        st.x[:] = X0
        s = np.empty((n, 2))
        for k in range(n):
            t = (k + 1) * dt
            tg = X0.copy()
            tg[left, 0] += a * np.sin(np.pi * min(t, tau) / tau) ** 2
            xpbd.step(st, P, s_m, s_f, alive, dt, 1, tg)
            s[k] = [st.x[i, 0].mean() for i in sta]
        sig.append(s)
    d = sig[0] - sig[1]
    xbar = [float(X[i, 0].mean()) for i in sta]
    c_meas = (xbar[1] - xbar[0]) / delay(d[:, 0], d[:, 1], dt)
    return dict(c_theory=c, C_tangent=C, c_meas=c_meas, err=c_meas / c - 1, ell_over_h=ell / h, n_sub=n, m=m,
                peak=[float(np.abs(d[:, j]).max()) for j in range(2)], amp=amp, xbar=xbar, inverted=st.n_inverted)


# ------------------------------------------------------------------ runner
def jobs(parts):
    out = []
    for dt_h in DT_H:
        for ang in (0, 90):
            if "box" in parts:
                out += [("box", ang, mode, dt_h) for mode in ("ps", "eb")]
            if "dmg" in parts:
                out.append(("box", ang, "dmg", dt_h))
            if "cyc" in parts:
                out.append(("cyc", ang, dt_h))
            if "het" in parts:
                out.append(("het", ang, dt_h))
            if "wave" in parts:
                out += [("wave", ang, h, dt_h, ell) for h in HS_WAVE for ell in ELL]
    return out


def name(job):
    return "_".join(f"{v:g}" if isinstance(v, float) else str(v) for v in job)


def cost(job):  # rough substeps x elements, for longest-first ordering
    k, dt_h = job[0], job[-1] if job[0] != "wave" else job[3]
    base = {"box": 1.0, "cyc": 3.0, "het": 2.2, "wave": 0.01}[k]
    return base / dt_h


def run_one(job):
    f = OUT / f"{name(job)}.json"
    if f.exists():
        return f"skip {f.name}"
    t_wall, t_cpu = time.perf_counter(), time.process_time()
    fn = {"box": job_box, "cyc": job_cyc, "het": job_het, "wave": job_wave}[job[0]]
    out = fn(*job[1:])
    out.update(job=list(job), wall_s=time.perf_counter() - t_wall, cpu_s=time.process_time() - t_cpu)
    f.write_text(json.dumps(out, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    return f"{f.name}: cpu {out['cpu_s']:.0f} s"


def run(parts):
    OUT.mkdir(parents=True, exist_ok=True)
    js = sorted(jobs(parts), key=cost, reverse=True)
    with Pool(int(os.environ.get("E1X_PROCS", "2"))) as pool:
        for msg in pool.imap_unordered(run_one, js):
            print(msg, flush=True)


# ------------------------------------------------------------------ report
def load(job):
    f = OUT / f"{name(job)}.json"
    return json.loads(f.read_text()) if f.exists() else None


def verdict(x):
    return "pass" if x <= TOL else "**FAIL**"


def report():
    v, c = DT_H
    L_ = ["# E1, more cases (generated by experiments/e1_extra.py report)", "",
          f"Verification dt_sub = {v:g} s/mm x h; check run at {c:g} s/mm x h. Tolerance {100 * TOL:g} % on every "
          "metric, verdict at the verification dt_sub.", "",
          "| case | Langer | metric | error (dt_sub) | error (2 dt_sub) | tolerance | verdict |",
          "|---|---|---|---|---|---|---|"]
    times = []

    def row(case, ang, metric, a, b):
        L_.append(f"| {case} | {ang} | {metric} | {100 * a:.3f} % | {100 * b:.3f} % | {100 * TOL:g} % | {verdict(a)} |")

    for mode, case in (("ps", "1a pure shear"), ("eb", "1b equibiaxial"), ("dmg", "4 damaged (d = 0.5, family 0)")):
        for ang in (0, 90):
            r = [load(("box", ang, mode, d)) for d in DT_H]
            if None in r:
                continue
            for n in r[0]["names"]:
                row(case, ang, f"max rel. error {n}, stretch 1.1-{LAM_MAX[mode]}", r[0]["max_err"][n], r[1]["max_err"][n])
            times += [(f"{case}, {ang} deg, {d:g}", x) for d, x in zip(DT_H, r)]
    for ang in (0, 90):
        r = [load(("cyc", ang, d)) for d in DT_H]
        if None in r:
            continue
        for j, lg in enumerate(("load", "unload", "reload")):
            row("2 cycle", ang, f"{lg} leg vs closed form", r[0]["max_err_leg"][j], r[1]["max_err_leg"][j])
        row("2 cycle", ang, "path: max abs(e_unload - e_load)", r[0]["path_unload"], r[1]["path_unload"])
        row("2 cycle", ang, "path: max abs(e_reload - e_load)", r[0]["path_reload"], r[1]["path_reload"])
        row("2 cycle", ang, "loop work abs(W_load - W_unload) / W_load", r[0]["loop"], r[1]["loop"])
        row("2 cycle", ang, "residual displacement at stretch 1 / peak grip displacement", r[0]["resid_disp"],
            r[1]["resid_disp"])
        times += [(f"2 cycle, {ang} deg, {d:g}", x) for d, x in zip(DT_H, r)]
    for ang in (0, 90):
        r = [load(("het", ang, d)) for d in DT_H]
        if None in r:
            continue
        row("3 notched vs Newton", ang, "reaction", r[0]["max_dR"], r[1]["max_dR"])
        row("3 notched vs Newton", ang, "max nodal position difference / clamp displacement", r[0]["max_dx"],
            r[1]["max_dx"])
        row("3 notched vs Newton", ang, "fibre strain field, max abs diff / max", r[0]["max_dE"], r[1]["max_dE"])
        times += [(f"3 notched, {ang} deg, {d:g}", x) for d, x in zip(DT_H, r)]
    wl = ["", "## Waves: measured speed / sqrt(C / rho) - 1", "",
          "| Langer | c theory (m/s) | pulse c tau (mm) | h (mm) | c tau / h | error (dt_sub) | error (2 dt_sub) "
          "| verdict |", "|---|---|---|---|---|---|---|---|"]
    for ang in (0, 90):
        for ell in ELL:
            for h in HS_WAVE:
                r = [load(("wave", ang, h, d, ell)) for d in DT_H]
                if None in r:
                    continue
                wl.append(f"| {ang} | {r[0]['c_theory'] / 1e3:.1f} | {ell:g} | {h:g} | {ell / h:.1f} "
                          f"| {100 * r[0]['err']:+.2f} % | {100 * r[1]['err']:+.2f} % | {verdict(abs(r[0]['err']))} |")
                times += [(f"5 wave, {ang} deg, h {h:g}, c tau {ell:g}, {d:g}", x) for d, x in zip(DT_H, r)]
    extra = ["", "## Details", ""]
    for ang in (0, 90):
        r = load(("box", ang, "dmg", DT_H[0]))
        if r:
            extra.append(f"- dmg {ang} deg: undamaged closed-form P11 / damaged closed-form P11 >= "
                         f"{r['undamaged_P11_over_damaged']:.3f} over stretch 1.1-1.5 (the test separates the two).")
        r = load(("cyc", ang, DT_H[0]))
        if r:
            extra.append(f"- cycle {ang} deg: W_load {r['W_load']:.4f} MPa, W_unload {r['W_unload']:.4f} MPa; residual "
                         f"stress at stretch {r['lam_end_unload']:.4f} = {100 * r['resid_P']:.3f} % of peak; max KE/U "
                         f"(stretch >= 1.1) {np.nanmax(np.where(np.array(r['lam']) >= 1.1, r['KU'], np.nan)):.1e}.")
        r = load(("het", ang, DT_H[0]))
        if r:
            extra.append(f"- notched {ang} deg: Newton converged at {sum(r['newton_ok'])}/{len(r['u'])} increments "
                         f"({r['n_compared']} compared, u >= 1 mm); max Newton onset indicator over all elements (clamp corners included, not only the E5 damage zone) {max(r['onset_indicator_max']):.3f}; "
                         f"reaction at 4 mm XPBD {r['R_xpbd'][-1]:.3f}, Newton {r['R_newton'][-1]:.3f} N/mm; KE/U at "
                         f"4 mm {r['KU'][-1]:.1e}; RMS nodal difference / u at 4 mm {100 * r['dx_rms'][-1]:.3f} %; "
                         f"{r['m']} elements.")
    for mode in ("ps", "eb", "dmg"):
        for ang in (0, 90):
            r = load(("box", ang, mode, DT_H[0]))
            if r:
                extra.append(f"- {mode} {ang} deg: max KE/U (stretch >= 1.1) {r['max_KU']:.1e}; skipped (inverted) "
                             f"updates {r['inverted']}.")
    tl = ["", "## Run times (single thread, CPU s)", "", "| run | dt_sub / h (s/mm) | CPU (s) | wall (s) |", "|---|---|---|---|"]
    for lab, r in times:
        lab, d = lab.rsplit(", ", 1)
        tl.append(f"| {lab} | {d} | {r['cpu_s']:.0f} | {r['wall_s']:.0f} |")
    tot = sum(r["cpu_s"] for _, r in times)
    tl += ["", f"Total CPU {tot:.0f} s ({tot / 60:.1f} min) over {len(times)} runs."]
    (OUT / "summary.md").write_text("\n".join(L_ + wl + extra + tl) + "\n")
    print("\n".join(L_ + wl + extra + tl))


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        run(sys.argv[2:] or ["box", "cyc", "het", "dmg", "wave"])
    elif sys.argv[1:2] == ["report"]:
        report()
    else:
        print(__doc__)
