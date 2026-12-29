"""E3i: the E3x pure-shear tear test and the E1 interactive pull with implicit dynamic finite elements
(sim/fem_implicit.py: backward Euler "be", trapezoidal rule "trap").

Tear runs: only the solver and the time step differ from E3x / E3f (experiments/e3_xpbd.py, e3_fem.py): same meshes,
damage model and zone (e3_xpbd.setup), clamps, cosine-eased pull to 1.35 over 0.02 s with the grip targets on the E3x
row schedule (cosine at every 100 E3x substeps, linear in between), stop rule and metrics (e3_xpbd.metrics). The time
step is dt = 1 / (60 N) for N steps per 60 Hz frame (or a given dt), constant over the run; damage is frozen during a
step and updated after it. A row is written at the end of the first step at or after each E3x row time (at every step
when dt exceeds the row interval, 4e-5 s/mm x h). Wext is each scheme's discrete external work (sim/fem_implicit.py:
end-point rule for backward Euler, trapezoid for the trapezoidal rule, summed over steps); Wext_row is the trapezoid
rule over rows used by E3x and E3f. e3_xpbd.metrics reads Wext. A run whose tip jumps over the measuring window
(no row with the tip in 11-32 mm) has no G_c under the E3x rule; its G_end from the end values is listed separately.

E1 interactive pull: e1_verification set-up (strip 20 x 6 mm, h = 0.5, sliding grips, Langer 0 / 90, physical
stiffness, no mass scaling), cosine pull to 1.5 over 2 s, grip target updated once per 60 Hz frame (linear within the
frame), N = 10, 50, 200, 1000, 5000 steps per frame; error = right-grip nominal stress vs the closed form (lambda >= 1.1).

Verification:
  xpbd  E3x specimen, h = 0.4, seed 0, damage off: reaction and U per row vs XPBD verification mode and explicit FEM
        (results/e3_fem/verify_xpbd.json), lambda >= 1.05, at each verification time step.
  wave  pulse in the laterally constrained strip pre-stretched to 1.1 (e1_extra.job_wave set-up), h = 0.4, pulse
        c tau = 5 mm, Courant numbers c dt / h = 0.25-4: speed vs sqrt(C / rho), and the pulse energy U + K - U0 after
        the pulse is in (closed system: constant in the exact solution).
Usage: python experiments/e3_implicit.py verify [xpbd <scheme> N ...] [wave] | tear scheme variant h seed N [tol] [sub]
       | e1i scheme ang N | jobs e1i|sweep|size_<scheme>_<N>|verify_<scheme> | one <job line> | report
scheme: be or trap. Except for e1i, N may be written as dt<seconds> for a time step that is not a whole number of steps
per frame. Job lines (one): 'tear scheme variant h seed N tol sub [refine]', 'e1i scheme ang N [refine]', 'vx scheme N';
refine > 0 halves steps whose Newton solve fails (sim/fem_implicit.py), refined E1 runs are written to e1i_ref<refine>/.
E3_ONSET=e2 (see e3_pureshear.py): tear runs only, with the loading of the stored results/e3_onset_fm/ runs
(G' = 5 psi_f(E0') / psi_f(E0), which keeps h_crit; pull to 1.5 over 0.02 x 0.5 / 0.35 s), written below
results/e3_onset_fm/implicit/.
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import glob  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import e1_extra as E1X  # noqa: E402
from experiments import e1_verification as E1  # noqa: E402
from experiments import e3_fem as E3F  # noqa: E402
from experiments import e3_pureshear as PS  # noqa: E402
from experiments import e3_xpbd as X3  # noqa: E402
from sim import fem_implicit as fi  # noqa: E402
from sim import mesh, xpbd  # noqa: E402
from sim.damage import ONSET_E3_E6, psi_f_of_E  # noqa: E402
from sim.material import GOH_SKIN as P, fibre_dirs  # noqa: E402

OUT = ROOT / "results" / "e3_implicit"
G_RUN, T_RUN, LAM_RUN = 5.0, X3.T_LOAD, X3.LAM_END      # tear-run fracture energy and loading
if PS.ONSET_E2:  # never next to the stored runs, whose names would be the same at G = 5
    OUT = ROOT / "results" / "e3_onset_fm" / "implicit"
    G_RUN = 5.0 * psi_f_of_E(PS.E0, P) / psi_f_of_E(ONSET_E3_E6["E0"], P)
    T_RUN, LAM_RUN = X3.T_LOAD * 0.5 / 0.35, 1.5
FRAME = 1.0 / 60.0
TOL = 0.02
N_INT = [10, 50, 200, 1000, 5000]          # interactive budgets of E1 (steps per 60 Hz frame)


def _dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))


def dt_of(n):
    """'5000' -> 1/(60 x 5000) s; 'dt1.6e-07' -> 1.6e-7 s."""
    n = str(n)
    return float(n[2:]) if n.startswith("dt") else FRAME / float(n)


def label(dt):
    return f"N{FRAME / dt:.6g}"


def schedule(h, T_load=None, lam_end=None):
    """E3x grip schedule: row times (s) and clamp stretches, last row at or after the end of loading."""
    T_load, lam_end = T_load or X3.T_LOAD, lam_end or X3.LAM_END
    dt_x = X3.DT_H * h
    n_tot = int(round(T_load / dt_x))
    k = np.arange(0, n_tot + X3.SEG, X3.SEG)
    k = k[: np.searchsorted(k, n_tot) + 1]
    lam = 1 + (lam_end - 1) * 0.5 * (1 - np.cos(np.pi * np.minimum(k, n_tot) / n_tot))
    return k * dt_x, lam


# ------------------------------------------------------------------ tear runs
def run(variant, h, seed, scheme, dt, G=None, damage=True, tol=fi.TOL, out_dir=None, tag="", refine=0):
    G = G_RUN if G is None else G
    t0, cpu = time.time(), time.process_time()
    st, dmg, top, bot, c = X3.setup(variant, h, seed, G)
    if not damage:
        dmg.zone[:] = False
    sol = fi.Implicit(st, P, dmg, scheme, tol, refine=refine)
    t_row, lam_row = schedule(h, T_RUN, LAM_RUN)
    dtr = t_row[1]
    n_steps = int(np.ceil(t_row[-1] / dt - 1e-9))
    free = ~st.fixed
    react = lambda: [xpbd.reaction_force(st, P, *dmg.factors(), nodes)[1] for nodes in (top, bot)]  # noqa: E731
    rows, Wrow, R0, lam0, newton0 = [], 0.0, [0.0, 0.0], 1.0, 0
    for n in range(n_steps):
        t = min((n + 1) * dt, t_row[-1])
        lam = float(np.interp(t, t_row, lam_row))
        tg = st.x.copy()
        tg[top | bot, 1] = st.X[top | bot, 1] * lam
        sol.step(dmg, t - n * dt if n == n_steps - 1 else dt, tg)
        if int(t / dtr + 1e-9) == int(n * dt / dtr + 1e-9) and n < n_steps - 1:
            continue  # no row time crossed in this step
        R = react()
        dy = 0.5 * PS.H0 * (lam - lam0)
        Wrow += 0.5 * (R[0] + R0[0]) * dy - 0.5 * (R[1] + R0[1]) * dy
        R0, lam0 = R, lam
        s_m, s_f, alive = dmg.factors()
        U = xpbd.energies(st, P, s_m, s_f, alive)[0]
        K = 0.5 * float((st.mass[:, None] * st.v ** 2 * free).sum())
        dead = ~alive
        tip = float(c[dead, 0].max()) if dead.any() else PS.A0
        rows.append(dict(lam=lam, t=t, F=R[0], Wext=st.Wd, Wext_row=Wrow, U=U, K=K, D=dmg.dissipated,
                         Er=dmg.eroded, tip=tip, n_dead=int(dead.sum()), steps=st.steps, newton=st.newton - newton0,
                         fail=st.n_fail))
        if tip > PS.L - 6.0:
            break
    out = dict(variant=variant, h=h, seed=seed, G=G, scheme=scheme, dt=dt, N_frame=FRAME / dt, tol=tol,
               m=len(st.T), lam_c=PS.lam_c(G), rows=rows, oversized=int(dmg.oversized.sum()), steps=st.steps,
               t_end=st.t, newton=st.newton, newton_max=st.newton_max, n_fail=st.n_fail,
               res_fail_max=st.res_fail_max, n_rejected=st.n_rejected, n_projected=st.n_projected,
               inverted=st.n_inverted, fail_log=st.fail_log, cpu=time.process_time() - cpu, wall=time.time() - t0,
               dead_xy=c[~dmg.alive].tolist(), d_dead=dmg.d_f[~dmg.alive].tolist(),
               area_dead=st.area[~dmg.alive].tolist())
    if refine:
        out.update(refine=refine, n_refined=st.n_refined, refine_log=st.refine_log)
    if PS.ONSET_E2:
        out.update(E0=PS.E0, c0=PS.C0, T_load=T_RUN, lam_end=LAM_RUN)
    name = f"e3i_{scheme}_{variant}_h{h:g}_s{seed}_G{G:g}_{label(dt)}{tag}.json"
    _dump((out_dir or OUT) / name, out)
    return out


def summarise(r):
    """e3_xpbd.metrics plus window flag, end-value G_end, peak force, cost and energy shares."""
    s = X3.metrics(r)
    R = r["rows"]
    s["windowed"] = "G_end" in s
    s["G_end_any"] = (R[-1]["D"] + R[-1]["Er"]) / max(R[-1]["tip"] - PS.A0, 1e-9)
    s["torn"] = R[-1]["tip"] > 32.0
    s["F_peak"] = max(q["F"] for q in R)
    s["lam_at_peak"] = max(R, key=lambda q: q["F"])["lam"]
    q = R[-1]
    s["resid_row"] = (q["Wext_row"] - q["U"] - q["K"] - q["D"] - q["Er"]) / q["Wext_row"]
    s["diverged"] = bool(not np.isfinite([q["U"], q["K"], q["Wext"], q["D"], q["Er"]]).all() or q["Wext"] < 0
                         or q["K"] > q["Wext"] or s.get("budget_resid", 0.0) < -1.0)
    frames = r["t_end"] / FRAME
    s.update(newton_per_step=r["newton"] / r["steps"], newton_per_frame=r["newton"] / frames,
             wall_per_frame=r["wall"] / frames, speed=E3F.crack_speed(r), burst=E3F.burst_speed(r))
    return s


# ------------------------------------------------------------------ E1 interactive pull
def pull(ang, n_frame, scheme, h=0.5, T_load=E1.T_INTERACTIVE, tol=fi.TOL, refine=0):
    """E1.pull with the implicit stepper: grip target updated once per frame and at each recorded
    stretch (linear in between)."""
    t0, cpu = time.time(), time.process_time()
    st, left, right = E1.strip(h, ang)
    m = len(st.T)
    dmg = E3F.no_damage(st)
    sol = fi.Implicit(st, P, dmg, scheme, tol, refine=refine)
    ones = dmg.factors()
    dt = FRAME / n_frame
    grid = E1.LAM_GRID
    lam_of = lambda t: 1 + (grid[-1] - 1) * 0.5 * (1 - np.cos(np.pi * min(t, T_load) / T_load))  # noqa: E731
    n_rec = np.round(T_load * np.arccos(1 - 2 * (grid - 1) / (grid[-1] - 1)) / np.pi / dt).astype(int)
    out = {k: [] for k in ("lam", "P_right", "KU", "newton", "fail")}
    k = 0
    for n_end in n_rec:
        while k < n_end:
            n = min(n_frame, n_end - k)
            x0, x1 = st.x.copy(), st.x.copy()
            x1[right, 0] = E1.L * lam_of((k + n) * dt)
            for j in range(n):
                sol.step(dmg, dt, x0 + (x1 - x0) * (j + 1) / n, update=False)
            k += n
        U, K = fi.energies(st, dmg, sol)
        for key, val in (("lam", lam_of(k * dt)), ("P_right", xpbd.reaction_force(st, P, *ones, right)[0] / E1.W),
                         ("KU", K / U), ("newton", st.newton), ("fail", st.n_fail)):
            out[key].append(val)
    run_ = {key: np.array(v) for key, v in out.items()}
    e, at, emax = E1.rel_err(run_, ang)
    sel = run_["lam"] >= 1.1 - 1e-9
    if not np.isfinite(e[sel]).all():
        emax = np.inf
    frames = st.t / FRAME
    res = dict(scheme=scheme, ang=ang, h=h, m=m, N_frame=n_frame, dt=dt, T_load=T_load, tol=tol, lam=run_["lam"],
               err=e, err_at={f"{q:g}": float(v) for q, v in at.items()}, max_abs_err=float(emax),
               KU_max=float(run_["KU"][sel].max()), steps=st.steps, newton=st.newton, newton_max=st.newton_max,
               n_fail=st.n_fail, res_fail_max=st.res_fail_max, n_rejected=st.n_rejected,
               n_projected=st.n_projected, inverted=st.n_inverted, newton_per_frame=st.newton / frames,
               fail_log=[(t, lam_of(t), r_, i_) for t, r_, i_ in st.fail_log],
               cpu=time.process_time() - cpu, wall=time.time() - t0)
    res["wall_per_frame"] = res["wall"] / frames
    if refine:
        res.update(refine=refine, n_refined=st.n_refined, refine_log=[(t, lam_of(t), r_, c_)
                                                                      for t, r_, c_ in st.refine_log])
    _dump(OUT / e1i_dir(refine) / f"e1i_{scheme}_a{ang}_N{n_frame}.json", res)
    return res


def e1i_dir(refine=0):
    return "e1i" if not refine else f"e1i_ref{refine}"


# ------------------------------------------------------------------ verification
def v_xpbd(scheme, n, h=0.4, seed=0):
    """Damage off: reaction and U vs XPBD verification mode and explicit FEM (stored rows), lambda >= 1.05."""
    dt = dt_of(n)
    r = run("cb", h, seed, scheme, dt, damage=False, out_dir=OUT / "verify", tag="_nodamage")
    ref = json.loads((E3F.OUT / "verify_xpbd.json").read_text())
    lam = np.array([q["lam"] for q in r["rows"]])
    F, U = np.array([q["F"] for q in r["rows"]]), np.array([q["U"] for q in r["rows"]])
    t = np.array([q["t"] for q in r["rows"]])
    t_ref = schedule(h)[0][1:len(ref["lam"]) + 1]
    sel = lam >= 1.05
    out = dict(scheme=scheme, N_frame=FRAME / dt, dt=dt, h=h, seed=seed)
    for name in ("xpbd", "fem"):
        Fr, Ur = (np.interp(t[sel], t_ref, np.asarray(ref[f"{k}_{name}"])) for k in ("F", "U"))
        out[f"max_dF_{name}"] = float(np.abs(F[sel] / Fr - 1).max())
        out[f"max_dU_{name}"] = float(np.abs(U[sel] / Ur - 1).max())
    q = r["rows"][-1]
    out.update(resid=(q["Wext"] - q["U"] - q["K"]) / q["Wext"], KU=float(max(p["K"] / p["U"] for p in r["rows"]
                                                                                if p["lam"] >= 1.05)),
               steps=r["steps"], newton=r["newton"], n_fail=r["n_fail"], wall=r["wall"],
               passed=bool(max(out["max_dF_xpbd"], out["max_dU_xpbd"], out["max_dF_fem"], out["max_dU_fem"]) < TOL))
    _dump(OUT / "verify" / f"xpbd_{scheme}_{label(dt)}.json", out)
    return out


def v_wave(scheme, courant, h=0.4, ang=0, ell=5.0, tol=fi.TOL):
    """Pulse through the pre-stretched, laterally constrained strip; after the pulse is in, the system is closed."""
    X, T = mesh.rectangle(E1X.WL, E1X.WW, h, 0)
    left, right, bot, top = E1X.rectangle_sets(X, E1X.WL, E1X.WW)
    fixed = np.zeros((len(X), 2), bool)
    fixed[left | right, 0] = True
    fixed[bot | top, 1] = True
    A = fibre_dirs(np.deg2rad(ang), P["gamma"], len(T))
    c, _ = E1X.wave_speed(A[0])
    tau, amp, dt = ell / c, E1X.EPS_P * ell / np.pi, courant * h / c
    sta = [np.flatnonzero(np.abs(X[:, 0] - xs) <= 0.5 * h) for xs in E1X.X_ST]
    X0 = X * [E1X.LAM0, 1.0]
    st = xpbd.make_state(X, T, A, E1X.RHO, fixed)
    st.x[:] = X0
    dmg = E3F.no_damage(st)
    sol = fi.Implicit(st, P, dmg, scheme, tol)
    U0 = fi.energies(st, dmg, sol)[0]
    n = int(np.ceil((E1X.X_ST[1] + 2 * ell) / c / dt))
    s, E = np.empty((n, 2)), np.empty(n)
    for k in range(n):
        t = (k + 1) * dt
        tg = X0.copy()
        tg[left, 0] += amp * np.sin(np.pi * min(t, tau) / tau) ** 2
        sol.step(dmg, dt, tg, update=False)
        s[k] = [st.x[i, 0].mean() - X0[i, 0].mean() for i in sta]
        E[k] = sum(fi.energies(st, dmg, sol)) - U0
    k_in = int(np.ceil(tau / dt))  # first step with the boundary back at rest
    xbar = [float(X[i, 0].mean()) for i in sta]
    c_meas = (xbar[1] - xbar[0]) / E1X.delay(s[:, 0], s[:, 1], dt)
    out = dict(scheme=scheme, courant=courant, h=h, ang=ang, ell=ell, dt=dt, n=n, c_theory=c, c_meas=c_meas,
               err=c_meas / c - 1, E_in=float(E[k_in - 1]), E_end=float(E[-1]),
               energy_change=float(E[-1] / E[k_in - 1] - 1), peak=[float(np.abs(s[:, j]).max()) for j in range(2)],
               amp=amp, newton=st.newton, n_fail=st.n_fail)
    return out


def verify(parts):
    if "wave" in parts:
        res = [v_wave(s, cr) for s in fi.SCHEMES for cr in (0.25, 0.5, 1.0, 2.0, 4.0)]
        for r in res:
            print(f"wave {r['scheme']} courant {r['courant']:g}: speed err {100 * r['err']:+.2f} %, pulse energy change "
                  f"{100 * r['energy_change']:+.3f} %, peak at stations {r['peak'][0]:.3g} / {r['peak'][1]:.3g} mm "
                  f"(amp {r['amp']:.3g}), fails {r['n_fail']}", flush=True)
        _dump(OUT / "verify" / "wave.json", res)
    if "xpbd" in parts:
        scheme = parts[parts.index("xpbd") + 1]
        for n in parts[parts.index("xpbd") + 2:]:
            if n == "wave":
                break
            r = v_xpbd(scheme, n)
            print(f"xpbd {scheme} N {r['N_frame']:.6g}: max dF xpbd {100 * r['max_dF_xpbd']:.3f} % fem "
                  f"{100 * r['max_dF_fem']:.3f} %, dU {100 * r['max_dU_xpbd']:.3f} / {100 * r['max_dU_fem']:.3f} %, "
                  f"resid {r['resid']:+.4f}, KE/U {r['KU']:.1e}, fails {r['n_fail']}, wall {r['wall']:.0f}s", flush=True)


# ------------------------------------------------------------------ job lists
def jobs(block):
    """Run lists for a batch runner, one per line: 'tear scheme variant h seed N tol sub' or 'e1i scheme ang N'."""
    if block == "e1i":
        return [f"e1i {s} {a} {n}" for n in N_INT[::-1] for s in fi.SCHEMES for a in (0, 90)]
    if block == "sweep":
        ns = ["dt4.444e-08", "dt1.6e-07", "25000", "5000", "1000", "200", "50", "10"]
        return [f"tear {s} cb 0.4 0 {n} {fi.TOL:g} sweep" for n in ns for s in fi.SCHEMES]
    if block.startswith("size_"):  # size_<scheme>_<N>
        _, s, n = block.split("_")
        return [f"tear {s} cb {h:g} {sd} {n} {fi.TOL:g} size_{s}_{n}" for h in sorted(X3.HS) for sd in (0, 1, 2)]
    if block.startswith("verify_"):  # verify_<scheme>: undamaged E3x at the sweep's verification steps
        s = block.split("_")[1]
        return [f"vx {s} {n}" for n in ("dt1.6e-07", "25000", "5000", "1000", "200")]
    raise ValueError(block)


def one(line):
    """Execute one job line (see jobs); returns the path written."""
    w = line.split()
    if w[0] == "tear":
        _, s, v, h, sd, n, tol, sub = w[:8]
        dt = dt_of(n)
        r = run(v, float(h), int(sd), s, dt, tol=float(tol), out_dir=OUT / sub, refine=int(w[8]) if len(w) > 8 else 0)
        return OUT / sub / f"e3i_{s}_{v}_h{float(h):g}_s{sd}_G{G_RUN:g}_{label(dt)}.json", r
    if w[0] == "e1i":
        ref = int(w[4]) if len(w) > 4 else 0
        r = pull(int(w[2]), int(w[3]), w[1], refine=ref)
        return OUT / e1i_dir(ref) / f"e1i_{w[1]}_a{w[2]}_N{w[3]}.json", r
    if w[0] == "vx":
        r = v_xpbd(w[1], w[2])
        return OUT / "verify" / f"xpbd_{w[1]}_{label(dt_of(w[2]))}.json", r
    raise ValueError(line)


# ------------------------------------------------------------------ report
def _load(pattern):
    return [json.loads(Path(q).read_text()) for q in sorted(glob.glob(str(pattern)))]


def _fmt(v, f=".3f"):
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, f)


def report():
    L = ["# E3i: implicit dynamic FEM", ""]
    res = {}
    wave = OUT / "verify" / "wave.json"
    if wave.exists():
        L += ["## Verification: free pulse (h = 0.4, Langer 0, c tau = 5 mm)", "",
              "| scheme | c dt / h | speed error | pulse energy change after input | Newton failures |", "|---|---|---|---|---|"]
        for r in json.loads(wave.read_text()):
            L.append(f"| {r['scheme']} | {r['courant']:g} | {100 * r['err']:+.2f} % | {100 * r['energy_change']:+.3f} % | "
                     f"{r['n_fail']} |")
        L.append("")
    vx = _load(OUT / "verify" / "xpbd_*.json")
    if vx:
        L += ["## Verification: E3x specimen without damage (h = 0.4, seed 0), lambda >= 1.05, vs XPBD verification mode "
              "and explicit FEM (SF 0.8)", "",
              "| scheme | steps per frame | dt (s) | max dF XPBD | max dU XPBD | max dF FEM | max dU FEM | residual | max K/U "
              "| Newton failures | within 2 % |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(vx, key=lambda q: (q["scheme"], q["dt"])):
            if not r["KU"] < 1.0:  # energy created
                L.append(f"| {r['scheme']} | {r['N_frame']:.6g} | {r['dt']:.3g} | diverged | | | | | {r['KU']:.1e} | "
                         f"{r['n_fail']} | NO |")
                continue
            L.append(f"| {r['scheme']} | {r['N_frame']:.6g} | {r['dt']:.3g} | {100 * r['max_dF_xpbd']:.3f} % | "
                     f"{100 * r['max_dU_xpbd']:.3f} % | {100 * r['max_dF_fem']:.3f} % | {100 * r['max_dU_fem']:.3f} % | "
                     f"{r['resid']:+.4f} | {r['KU']:.1e} | {r['n_fail']} | {'yes' if r['passed'] else 'NO'} |")
        L.append("")
    e1 = _load(OUT / "e1i" / "e1i_*.json")
    if e1:
        L += ["## E1 interactive pull (h = 0.5, 2 s, physical stiffness, no mass scaling)", "",
              "| scheme | Langer | steps per frame | max error (lambda >= 1.1) | 2 % met | max K/U | Newton it. per frame "
              "| failures (max rel. residual, largest stretch) | wall per frame (ms) |", "|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(e1, key=lambda q: (q["scheme"], q["ang"], q["N_frame"])):
            fl = r.get("fail_log", [])
            lam_f = max((q[1] for q in fl), default=np.nan)
            div = not np.isfinite(r["max_abs_err"]) or r["KU_max"] > 1.0  # energy created
            L.append(f"| {r['scheme']} | {r['ang']} | {r['N_frame']} | "
                     f"{'diverged' if div else format(100 * r['max_abs_err'], '.3f') + ' %'} | "
                     f"{'yes' if r['max_abs_err'] < TOL else 'NO'} | {r['KU_max']:.1e} | {r['newton_per_frame']:.1f} | "
                     f"{r['n_fail']} ({r['res_fail_max']:.1e}, {_fmt(lam_f, '.4f')}) | {1e3 * r['wall_per_frame']:.0f} |")
            res.setdefault("e1i", []).append({k: r[k] for k in ("scheme", "ang", "N_frame", "max_abs_err", "KU_max",
                                                                "newton_per_frame", "n_fail", "wall_per_frame")})
        L.append("")
    sw = _load(OUT / "sweep" / "e3i_*.json")
    ref = {}
    for name, pth in (("XPBD", X3.RES / "e3x_cb_h0.4_s0_G5.json"), ("FEM SF 0.1", E3F.OUT / "e3f_cb_h0.4_s0_G5.json"),
                      ("FEM SF 0.4", E3F.OUT / "sf0.4" / "e3f_cb_h0.4_s0_G5.json")):
        if pth.exists():
            r = json.loads(pth.read_text())
            q = X3.metrics(r)
            ref[name] = dict(G=q["G_end"] / 5, resid=q["budget_resid"], K=q["K_end_over_Wext"], band=q["band_mm"],
                             F=max(p["F"] for p in r["rows"]), speed=E3F.crack_speed(r))
    qs_p = X3.RES / "e3_ps_cb_h0.4_s0_G5.json"
    if qs_p.exists():
        r = json.loads(qs_p.read_text())
        ref["quasi-static"] = dict(G=PS.summarise(r)["G_end"] / 5, F=max(p["F"] for p in r["rows"]))
    if sw:
        L += ["## Time-step sweep: E3x tear, crack band, h = 0.4, seed 0", "",
              "Unbooked = (W_ext - U - K - D - eroded) / W_ext with each scheme's discrete W_ext (rows: trapezoid over "
              "rows, the E3x metric). G_c/G under the E3x window rule; 'end' = from the end values (also for runs whose tip "
              "skips the window).", "",
              "| scheme | steps per frame | dt (s) | torn | G_c/G | G_c/G end | G_dmg/G | band (mm) | peak F (N/mm) | "
              "speed (m/s) | unbooked | unbooked (rows) | K/W_ext | Newton it. per step / per frame | failures (max rel. "
              "residual) | rejected | wall per frame (s) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(sw, key=lambda q: (q["scheme"], -q["dt"])):
            q = summarise(r)
            if q["diverged"]:
                L.append(f"| {r['scheme']} | {r['N_frame']:.6g} | {r['dt']:.3g} | **diverged** | - | - | - | - | "
                         f"{q['F_peak']:.3g} | - | - | - | - | {q['newton_per_step']:.2f} / {q['newton_per_frame']:.0f} | "
                         f"{r['n_fail']} ({r['res_fail_max']:.1e}) | {r['n_rejected']} | {q['wall_per_frame']:.2f} |")
                res.setdefault("sweep", []).append(dict(scheme=r["scheme"], N_frame=r["N_frame"], dt=r["dt"],
                                                        diverged=True, n_fail=r["n_fail"]))
                continue
            L.append(f"| {r['scheme']} | {r['N_frame']:.6g} | {r['dt']:.3g} | {'yes' if q['torn'] else 'NO'} | "
                     f"{_fmt(q.get('G_end', np.nan) / 5)} | {_fmt(q['G_end_any'] / 5)} | {_fmt(q.get('G_dmg', np.nan) / 5)} | "
                     f"{q['band_mm']:.2f} | {q['F_peak']:.1f} | {_fmt(q['speed'], '.1f')} | "
                     f"{_fmt(q.get('budget_resid', np.nan), '+.4f')} | {_fmt(q['resid_row'], '+.4f')} | "
                     f"{_fmt(q.get('K_end_over_Wext', np.nan))} | {q['newton_per_step']:.2f} / {q['newton_per_frame']:.0f} | "
                     f"{r['n_fail']} ({r['res_fail_max']:.1e}) | {r['n_rejected']} | {q['wall_per_frame']:.2f} |")
            res.setdefault("sweep", []).append(dict(scheme=r["scheme"], N_frame=r["N_frame"], dt=r["dt"],
                                                    G=q.get("G_end", np.nan) / 5, G_any=q["G_end_any"] / 5,
                                                    resid=q.get("budget_resid", np.nan), resid_row=q["resid_row"],
                                                    K=q.get("K_end_over_Wext", np.nan), F_peak=q["F_peak"],
                                                    torn=q["torn"], n_fail=r["n_fail"], diverged=False,
                                                    newton_per_frame=q["newton_per_frame"],
                                                    wall_per_frame=q["wall_per_frame"]))
        L += ["", "Same mesh and seed: " + "; ".join(
            f"{k}: G_c/G {v['G']:.3f}" + (f", unbooked {v['resid']:+.3f}, K/W_ext {v['K']:.3f}, band {v['band']:.2f} mm, "
                                         f"speed {v['speed']:.1f} m/s" if "resid" in v else "") + f", peak F {v['F']:.1f}"
            for k, v in ref.items()), ""]
        be = {round(q["dt"], 12): q for q in res["sweep"] if q["scheme"] == "be"}
        u = be.get(1.6e-7, {}).get("resid", np.nan)
        ux = ref.get("XPBD", {}).get("resid", np.nan)
        ut = {round(q["dt"], 12): q for q in res["sweep"] if q["scheme"] == "trap"}.get(1.6e-7, {}).get("resid", np.nan)
        if np.isfinite(u) and np.isfinite(ux) and abs(ut) < 0.01:   # only if the trapezoidal rule books the energy within 1 %
            src = "time integration" if u >= 0.75 * ux else "one-sweep solve" if u <= 0.25 * ux else "both"
            res["unbooked"] = dict(u_be=u, u_xpbd=ux, source=src)
            L += [f"Unbooked energy: backward Euler at the XPBD substep loses {100 * u:.1f} % "
                  f"against XPBD's {100 * ux:.1f} % ({src}).", ""]
    size = sorted(glob.glob(str(OUT / "size_*")))
    for d in size:
        runs = _load(Path(d) / "e3i_*.json")
        if not runs:
            continue
        g, ga, excl = {}, {}, []
        rows = []
        for r in runs:
            q = summarise(r)
            if q["diverged"]:
                excl.append((r["h"], r["seed"]))
                ga.setdefault(r["h"], []).append(np.nan)   # the spread is then "open"
                rows.append((r, q))
                continue
            ga.setdefault(r["h"], []).append(q["G_end_any"] / 5)
            if q["windowed"]:
                g.setdefault(r["h"], []).append(q["G_end"] / 5)
            else:
                excl.append((r["h"], r["seed"]))
            rows.append((r, q))
        stat = lambda d_: {h: (float(np.mean(a)), float(np.std(a, ddof=1)) if len(a) > 1 else 0.0, len(a))  # noqa: E731
                           for h, a in sorted(d_.items())}
        G, GA = stat(g), stat(ga)
        S, SA = E3F.spread(G), E3F.spread(GA)
        hs = sorted(GA)
        name = Path(d).name
        L += [f"## Size study {name}: crack band G_c/G, mean +- SD (n)", "",
              "| solver | " + " | ".join(f"h = {h:g}" for h in hs) + " | spread |", "|---|" + "---|" * (len(hs) + 1),
              f"| implicit ({name}) | " + " | ".join(f"{G[h][0]:.3f} +- {G[h][1]:.3f} ({G[h][2]})" if h in G else "-"
                                                for h in hs) + f" | {100 * S:.1f} % |"]
        for nm, pat in (("explicit FEM SF 0.1", E3F.OUT / "e3f_*_G5.json"), ("XPBD", X3.RES / "e3x_*_G5.json")):
            src = E3F.collect(str(pat))
            tb = E3F.table(src, "cb", "G_end", 1 / 5)
            L.append(f"| {nm} | " + " | ".join(f"{tb[h][0]:.3f} +- {tb[h][1]:.3f} ({tb[h][2]})" if h in tb else "-"
                                              for h in hs) + f" | {100 * E3F.spread(tb):.1f} % |")
        S_no = E3F.spread({h: v for h, v in G.items() if h != min(G)}) if len(G) > 2 else np.nan
        kind = E3F.size_class(S) if not excl or E3F.size_class(S) == E3F.size_class(SA) else "open"
        sb = {round(q["dt"], 12): q for q in res.get("sweep", []) if q["scheme"] == runs[0]["scheme"]}
        g_dt, g_ref = sb.get(round(runs[0]["dt"], 12), {}).get("G", np.nan), sb.get(4.444e-8, {}).get("G", np.nan)
        conv = abs(g_dt / g_ref - 1) if np.isfinite(g_dt) and np.isfinite(g_ref) else np.nan
        note = ("" if not np.isfinite(conv) else
                f" G_c/G at h = 0.4, seed 0 differs from the smallest-dt sweep value by {100 * conv:.1f} % "
                + ("(> 10 %: not converged in dt)." if conv > 0.10 else "(<= 10 %)."))
        L += ["", f"Excluded by the window rule: {excl or 'none'}; spread with them counted (end values): {100 * SA:.1f} %. "
              f"Without the finest size: {100 * S_no:.1f} %.",
              f"Spread S = {100 * S:.1f} % ({kind}).{note}", "",
              "| h | seed | m | torn | G_c/G | G_c/G end | band (mm) | unbooked | K/W_ext | peak F | Newton it./step | "
              "failures | wall (s) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r, q in sorted(rows, key=lambda t: (t[0]["h"], t[0]["seed"])):
            L.append(f"| {r['h']:g} | {r['seed']} | {r['m']} | {'yes' if q['torn'] else 'NO'} | "
                     f"{_fmt(q.get('G_end', np.nan) / 5)} | {q['G_end_any'] / 5:.3f} | {q['band_mm']:.2f} | "
                     f"{_fmt(q.get('budget_resid', np.nan), '+.4f')} | {_fmt(q.get('K_end_over_Wext', np.nan))} | "
                     f"{q['F_peak']:.1f} | {q['newton_per_step']:.2f} | {r['n_fail']} | {r['wall']:.0f} |")
        L.append("")
        res[name] = dict(per_h={f"{h:g}": G[h] for h in G}, S=S, S_counted=SA, S_no_finest=S_no, size=kind,
                         excluded=excl, dt_conv=conv)
    _dump(OUT / "summary.json", res)
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if PS.ONSET_E2 and not (cmd == "tear" or cmd == "one" and sys.argv[2:3] == ["tear"]):  # the rest write at G = 5
        sys.exit("e3_implicit.py runs only tear jobs with E3_ONSET=e2; unset E3_ONSET")
    if cmd == "verify":
        verify(sys.argv[2:])
    elif cmd == "tear":  # tear scheme variant h seed N [tol] [sub]
        s, v, h, sd, n = sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
        tol = float(sys.argv[7]) if len(sys.argv) > 7 else fi.TOL
        sub = sys.argv[8] if len(sys.argv) > 8 else "screen"
        tag = "" if tol == fi.TOL else f"_tol{tol:g}"
        r = run(v, h, sd, s, dt_of(n), tol=tol, out_dir=OUT / sub, tag=tag)
        q = summarise(r)
        print(f"{s} {v} h={h:g} s={sd} N={r['N_frame']:.6g}: G_end/G {q.get('G_end', np.nan) / r['G']:.3f} "
              f"(end values {q['G_end_any'] / r['G']:.3f}, windowed {q['windowed']}) G_dmg/G {q.get('G_dmg', np.nan) / r['G']:.3f} "
              f"band {q['band_mm']:.2f} F_peak {q['F_peak']:.1f} resid {q.get('budget_resid', np.nan):+.4f} (rows "
              f"{q['resid_row']:+.4f}) K/W {q.get('K_end_over_Wext', np.nan):.3f} tip {r['rows'][-1]['tip']:.1f} "
              f"steps {r['steps']} newton/step {q['newton_per_step']:.2f} fails {r['n_fail']} rejected "
              f"{r['n_rejected']} wall {r['wall']:.0f}s ({1e3 * q['wall_per_frame']:.0f} ms/frame)", flush=True)
    elif cmd == "e1i":
        r = pull(int(sys.argv[3]), int(sys.argv[4]), sys.argv[2])
        print(f"e1i {r['scheme']} ang {r['ang']} N {r['N_frame']}: max err {100 * r['max_abs_err']:.3f} %, KE/U "
              f"{r['KU_max']:.1e}, newton/frame {r['newton_per_frame']:.1f}, fails {r['n_fail']}, wall "
              f"{r['wall']:.0f}s ({1e3 * r['wall_per_frame']:.0f} ms/frame)", flush=True)
    elif cmd == "jobs":
        print("\n".join(jobs(sys.argv[2])))
    elif cmd == "one":
        print(one(" ".join(sys.argv[2:]))[0])
    elif cmd == "report":
        report()
    else:
        print(__doc__)
