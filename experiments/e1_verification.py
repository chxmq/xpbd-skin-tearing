"""E1: XPBD solver verification.

E1a  homogeneous 20 x 6 mm strip, sliding grips, quasi-static pull to stretch 1.5 at Langer angle
     0 and 90 deg vs the closed-form uniaxial GOH response (Eqs. 10-11, 16 of arXiv:1203.4733):
     error vs substep size and mesh size (verification mode), plus interactive mode (60 Hz frame,
     fixed substep budget) vs verification mode.
E1b  same strip at 45 deg (shear coupling, no closed form): curve saved.
E1c  ms/frame vs element count and n_sub.

E1h  stability: hold the exact homogeneous solution at stretch 1.5 for 3e5 substeps per dt.

E1i  interactive-mode stability: solver variants on the hold test, and mass-scaled 60 Hz pulls.

Usage: python experiments/e1_verification.py [a] [b] [c] [h] [i]   (default: all)
       python experiments/e1_verification.py report            (tables from results/*.csv)
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim import mesh, xpbd  # noqa: E402
from sim.material import GOH_SKIN as P, analytic_E1, analytic_uniaxial, fibre_dirs  # noqa: E402

RES = ROOT / "results"
RHO, L, W, LAM = 1.1e-9, 20.0, 6.0, 1.5
FIBRE = {0: P["gamma"], 90: np.pi / 2 - P["gamma"]}  # Langer angle -> fibre angle to load axis
LAM_GRID = np.round(np.linspace(1.0, LAM, 51)[1:], 10)  # sample stretches (step 0.01)
LAM_EVAL = [1.1, 1.2, 1.3, 1.4, 1.5]
FRAME = 1.0 / 60.0


def strip(h, langer_deg, seed=0, rho=RHO):
    X, T = mesh.rectangle(L, W, h, seed)
    left, right = np.flatnonzero(X[:, 0] < 1e-9), np.flatnonzero(X[:, 0] > L - 1e-9)
    fixed = np.zeros((len(X), 2), bool)
    fixed[left, 0] = fixed[right, 0] = True                 # sliding grips: x prescribed, y free
    fixed[left[np.argmin(np.abs(X[left, 1]))], 1] = True   # one node pinned in y
    st = xpbd.make_state(X, T, fibre_dirs(np.deg2rad(langer_deg), P["gamma"], len(T)), rho, fixed)
    return st, left, right


def pull(h, langer_deg, T_load, dt, lam_grid=LAM_GRID, seg=50, seed=0, rho=RHO, coupled=False):
    """Cosine-eased pull (zero grip velocity at start and end) to lam_grid[-1] over T_load with
    substep dt. The grip target is updated every `seg` substeps (one `step` call: a frame) and at each recorded
    stretch, so the grip path is smooth; piecewise-linear coarse targets excite undamped stress waves.
    Records the state at each stretch in lam_grid. coupled: per-element 3x3 solve (xpbd.step). Returns dict of arrays."""
    st, left, right = strip(h, langer_deg, seed, rho)
    m = len(st.T)
    s_m, s_f, alive = np.ones(m), np.ones((m, 2)), np.ones(m, bool)
    lam_of = lambda t: 1 + (lam_grid[-1] - 1) * 0.5 * (1 - np.cos(np.pi * min(t, T_load) / T_load))
    n_rec = np.round(T_load * np.arccos(1 - 2 * (lam_grid - 1) / (lam_grid[-1] - 1)) / np.pi / dt)
    out = {k: [] for k in ("lam", "P_right", "P_left", "KU", "F21", "F22", "n_inv")}
    k, cpu = 0, time.process_time()
    for n_end in n_rec.astype(int):
        while k < n_end:
            n = min(seg, n_end - k)
            k += n
            tg = st.x.copy()
            tg[right, 0] = L * lam_of(k * dt)
            xpbd.step(st, P, s_m, s_f, alive, n * dt, n, tg, coupled=coupled)
        U, K = xpbd.energies(st, P, s_m, s_f, alive)
        F = xpbd.element_F(st)
        for key, val in (("lam", lam_of(k * dt)),
                         ("P_right", xpbd.reaction_force(st, P, s_m, s_f, alive, right)[0] / W),
                         ("P_left", -xpbd.reaction_force(st, P, s_m, s_f, alive, left)[0] / W),
                         ("KU", K / U), ("F21", F[:, 1, 0].mean()), ("F22", F[:, 1, 1].mean()),
                         ("n_inv", st.n_inverted)):
            out[key].append(val)
    out = {key: np.array(v) for key, v in out.items()}
    out.update(m=m, cpu=time.process_time() - cpu, substeps=st.substeps)
    return out


def ref_curve(langer_deg, lam):
    return np.array([analytic_uniaxial(l, P, FIBRE[langer_deg])[2] for l in lam])


def rel_err(run, langer_deg):
    e = run["P_right"] / ref_curve(langer_deg, run["lam"]) - 1
    at = {l: e[np.argmin(np.abs(run["lam"] - l))] for l in LAM_EVAL}
    return e, at, np.abs(e[run["lam"] >= 1.1 - 1e-9]).max()


def write_csv(name, header, rows):
    np.savetxt(RES / name, np.array(rows, float), delimiter=",", header=",".join(header),
               comments="", fmt="%.8g")


# ------------------------------------------------------------------ E1a
T_LOAD = 0.05                                   # s; quasi-static (checked against 2*T_LOAD)
H_DT = {1.0: [1.6e-6, 8e-7, 4e-7, 2e-7],         # substep sizes per mesh size (verification)
        0.5: [8e-7, 4e-7, 2e-7, 1e-7],
        0.25: [4e-7, 2e-7, 1e-7]}
DT_REF = 1e-7                                   # finest dt at h = 0.5: reference curves, E1b
T_INTERACTIVE, NSUB_INTERACTIVE = 2.0, [10, 50, 200, 1000, 5000]
LAM_SMALL = np.round(np.linspace(1.0, 1.01, 11)[1:], 10)
WORKERS = min(6, os.cpu_count() or 1)  # one thread each


def e1a():
    cases = [(ang, h, dt, T_LOAD) for ang in (0, 90) for h, dts in H_DT.items() for dt in dts]
    cases += [(ang, 0.5, DT_REF, 2 * T_LOAD) for ang in (0, 90)]
    cases += [(ang, 0.5, FRAME / n, T_INTERACTIVE) for ang in (0, 90) for n in NSUB_INTERACTIVE]
    with ProcessPoolExecutor(WORKERS) as ex:  # independent runs; largest first
        futs = {c: ex.submit(pull, c[1], c[0], c[3], c[2], LAM_GRID,
                             round(FRAME / c[2]) if c[3] > 1 else 50)
                for c in sorted(cases, key=lambda c: c[3] / c[2] / c[1] ** 2, reverse=True)}
        slope = {ang: ex.submit(pull, 0.5, ang, T_LOAD, DT_REF, LAM_SMALL) for ang in (0, 90)}
        rows, curves = [], {}
        for c in cases:
            ang, h, dt, T_load = c
            run = curves[c] = futs[c].result()
            e, at, emax = rel_err(run, ang)
            mode = int(T_load > 1)
            rows.append([ang, mode, h, run["m"], dt, FRAME / dt, T_load, *at.values(), emax,
                         run["KU"][run["lam"] >= 1.1 - 1e-9].max(), run["n_inv"][-1], run["cpu"]])
            print(f"E1a ang {ang} {'interactive' if mode else 'verification'} h {h} m {run['m']} "
                  f"dt {dt:.2e} T {T_load}: err@1.5 {at[1.5]:+.4f} max {emax:.4f} "
                  f"KU {rows[-1][-3]:.1e} cpu {run['cpu']:.0f}s", flush=True)
        slope = {ang: f.result() for ang, f in slope.items()}
    write_csv("e1a_errors.csv", ["langer_deg", "interactive", "h_mm", "elements", "dt_sub_s",
                                 "nsub_per_60Hz_frame", "T_load_s",
                                 *[f"err_lam{l}".replace(".", "p") for l in LAM_EVAL], "max_abs_err",
                                 "max_KE_over_U", "inverted_skips", "cpu_s"], rows)
    for ang in (0, 90):  # reference curves (verification, h = 0.5, DT_REF) + interactive curves
        fine = curves[(ang, 0.5, DT_REF, T_LOAD)]
        cols = [fine["lam"], ref_curve(ang, fine["lam"]), fine["P_right"], fine["P_left"], fine["KU"]]
        hdr = ["lam", "P_analytic_MPa", "P_xpbd_MPa", "P_xpbd_left_MPa", "KE_over_U"]
        for n in NSUB_INTERACTIVE:
            cols.append(curves[(ang, 0.5, FRAME / n, T_INTERACTIVE)]["P_right"])
            hdr.append(f"P_interactive_nsub{n}_MPa")
        write_csv(f"e1a_curve_{ang}.csv", hdr, np.column_stack(cols))
    # initial slope: fit P = a*eps + b*eps^2 (eps = lam - 1) on the quasi-static pull to 1.01
    rows = []
    for ang, run in slope.items():
        eps = run["lam"] - 1
        fit = lambda y: np.linalg.lstsq(np.column_stack([eps, eps**2]), y, rcond=None)[0][0]
        E_x, E_ref, E1 = fit(run["P_right"]), fit(ref_curve(ang, run["lam"])), analytic_E1(P, FIBRE[ang])
        rows.append([ang, E_x, E_ref, E1, E_x / E1 - 1, run["KU"].max()])
        print(f"E1a slope ang {ang}: xpbd {E_x:.4f} fit-of-closed-form {E_ref:.4f} E1 {E1:.4f} MPa")
    write_csv("e1a_initial_slope.csv", ["langer_deg", "E_xpbd_MPa", "E_fit_of_analytic_curve_MPa",
                                        "E1_eq16_MPa", "rel_err_vs_E1", "max_KE_over_U"], rows)


# ------------------------------------------------------------------ E1b
def e1b():
    with ProcessPoolExecutor(2) as ex:  # 2*DT_REF run only as a convergence check
        run, run2 = [f.result() for f in [ex.submit(pull, 0.5, 45, T_LOAD, dt) for dt in (DT_REF, 2 * DT_REF)]]
    write_csv("e1b_curve_45.csv", ["lam", "P_xpbd_MPa", "P_xpbd_left_MPa", "mean_F21", "mean_F22",
                                   "KE_over_U", "P_xpbd_2dt_MPa"],
              np.column_stack([run["lam"], run["P_right"], run["P_left"], run["F21"], run["F22"],
                               run["KU"], run2["P_right"]]))
    print(f"E1b 45 deg: P@1.5 {run['P_right'][-1]:.3f} MPa (2*dt: {run2['P_right'][-1]:.3f}), "
          f"mean F21 {run['F21'][-1]:+.4f}", flush=True)


# ------------------------------------------------------------------ E1c
def e1c():
    rows = []
    for h in (0.5, 0.25, 0.125):
        st, left, right = strip(h, 0)
        m = len(st.T)
        s_m, s_f, alive = np.ones(m), np.ones((m, 2)), np.ones(m, bool)
        l2 = analytic_uniaxial(1.2, P, FIBRE[0])[0]
        for n in (10, 20, 50):
            st.x[:] = st.X * [1.2, l2]  # stretched start so that every fibre constraint is active
            st.v[:] = 0
            # cost per substep does not depend on dt except through skipped (inverted) elements, so
            # time with a stable dt (1e-7 s) to keep every constraint active
            xpbd.step(st, P, s_m, s_f, alive, n * 1e-7, n)  # warm-up (and JIT)
            wall, cpu = [], []
            for _ in range(10):
                t, c = time.perf_counter(), time.process_time()
                xpbd.step(st, P, s_m, s_f, alive, n * 1e-7, n)
                wall.append(time.perf_counter() - t)
                cpu.append(time.process_time() - c)
            ms = 1e3 * min(cpu)  # best of 10: other load on the machine inflates the typical frame
            rows.append([h, m, n, ms, 1e3 * min(wall), ms / n, int(16.7 / (ms / n)),
                         st.n_inverted, os.getloadavg()[0]])
            print(f"E1c m {m} n_sub {n}: {ms:.2f} ms/frame cpu, {rows[-1][4]:.2f} wall", flush=True)
    write_csv("e1c_timing.csv", ["h_mm", "elements", "nsub", "ms_per_frame_cpu", "ms_per_frame_wall",
                                 "ms_per_substep_cpu", "max_nsub_in_16p7ms", "inverted_skips",
                                 "loadavg_1min"], rows)


# ------------------------------------------------------------------ hold (stability)
def hold(ang, dt, lam=LAM, h=0.5, n=300_000, omega=1.0, n_iter=1, rho=RHO, coupled=False):
    """Start at the exact homogeneous solution, hold the grips for n substeps."""
    l2 = analytic_uniaxial(lam, P, FIBRE[ang])[0]
    st, left, right = strip(h, ang, rho=rho)
    m = len(st.T)
    s_m, s_f, alive = np.ones(m), np.ones((m, 2)), np.ones(m, bool)
    st.x[:] = st.X * [lam, l2]
    ref, errs, ku = ref_curve(ang, [lam])[0], [], []
    for _ in range(30):
        xpbd.step(st, P, s_m, s_f, alive, n // 30 * dt, n // 30, omega=omega, n_iter=n_iter, coupled=coupled)
        errs.append(xpbd.reaction_force(st, P, s_m, s_f, alive, right)[0] / W / ref - 1)
        U, K = xpbd.energies(st, P, s_m, s_f, alive)
        ku.append(K / U)
    return [ang, h, dt, lam, n, errs[-1], np.nanmax(np.abs(errs)), np.nanmax(ku), st.n_inverted]


def e1h():
    dts = [4e-7, 8e-7, 1.6e-6, 3.2e-6]
    with ProcessPoolExecutor(WORKERS) as ex:
        rows = [f.result() for f in [ex.submit(hold, 0, dt) for dt in dts]]
    for r in rows:
        print(f"E1h hold dt {r[2]:.1e}: err end {r[5]:+.3g} max|err| {r[6]:.3g} KU {r[7]:.1e} inv {r[8]}")
    write_csv("e1h_hold.csv", ["langer_deg", "h_mm", "dt_sub_s", "lam", "substeps", "err_end",
                               "max_abs_err", "max_KE_over_U", "inverted_skips"], rows)


# ------------------------------------------------------------------ interactive-mode stability
DT_EFF_H = 4e-7   # s/mm: dt_sub / h at which verification error is < 0.5 % (E1a)


def mass_factor(dt, h=0.5):
    """Mass scaling that maps dt onto the verified dt_eff = DT_EFF_H * h (solver sees w*dt^2)."""
    return max(1.0, (dt / (DT_EFF_H * h)) ** 2)


def e1i():
    holds = [(3.2e-6, om, it, ms) for om, it, ms in
             ((1, 1, 1), (0.5, 1, 1), (0.25, 1, 1), (1, 2, 1), (1, 4, 1), (1, 1, mass_factor(3.2e-6)))]
    holds += [(FRAME / 1000, om, it, ms) for om, it, ms in
              ((1, 1, 1), (0.25, 1, 1), (1, 8, 1), (1, 1, mass_factor(FRAME / 1000)))]
    nsubs = (10, 50, 200)
    with ProcessPoolExecutor(WORKERS) as ex:
        hf = [ex.submit(hold, 0, dt, n=30 * round(0.1 / dt / 30), omega=om, n_iter=it, rho=RHO * ms)
              for dt, om, it, ms in holds]
        pf = {(a, n): ex.submit(pull, 0.5, a, T_INTERACTIVE, FRAME / n, LAM_GRID, n, 0,
                                RHO * mass_factor(FRAME / n)) for a in (0, 90) for n in nsubs}
        rows = [[*c[1:], *f.result()[2:]] for c, f in zip(holds, hf)]
        prow = []
        for (a, n), f in pf.items():
            run = f.result()
            e, at, emax = rel_err(run, a)
            prow.append([a, n, FRAME / n, mass_factor(FRAME / n), *at.values(), emax,
                         run["KU"][run["lam"] >= 1.1 - 1e-9].max(), run["n_inv"][-1]])
            print(f"E1i ang {a} n_sub {n} mass x{prow[-1][3]:.3g}: max err {emax:.4f} KU {prow[-1][-2]:.1e}")
    write_csv("e1i_hold_variants.csv", ["omega", "n_iter", "mass_factor", "dt_sub_s", "lam", "substeps",
                                        "err_end", "max_abs_err", "max_KE_over_U", "inverted_skips"], rows)
    write_csv("e1i_interactive_mass_scaled.csv",
              ["langer_deg", "nsub", "dt_sub_s", "mass_factor",
               *[f"err_lam{l}".replace(".", "p") for l in LAM_EVAL], "max_abs_err", "max_KE_over_U",
               "inverted_skips"], prow)


# ------------------------------------------------------------------ summary
def summary():
    err = np.genfromtxt(RES / "e1a_errors.csv", delimiter=",", names=True)
    slope = np.genfromtxt(RES / "e1a_initial_slope.csv", delimiter=",", names=True)
    tim = np.genfromtxt(RES / "e1c_timing.csv", delimiter=",", names=True)
    ver = (err["interactive"] == 0) & (err["T_load_s"] == T_LOAD)
    lines = ["# E1: XPBD verification", "",
             f"Strip {L:g} x {W:g} mm, sliding grips, GOH_SKIN, rho = {RHO:g} t/mm^3 (no mass scaling), "
             f"cosine-eased pull to stretch {LAM} over T_load = {T_LOAD:g} s (verification) or "
             f"{T_INTERACTIVE:g} s (interactive, 60 Hz frames). Error = P11(XPBD, right-grip reaction / W) "
             "/ P11(closed form) - 1.", "",
             "## E1a verification mode: max |error| over stretch 1.1-1.5 (KE/U = max kinetic/internal "
             "energy ratio over the same range)", "",
             "| Langer | h (mm) | elements | dt_sub (s) | n_sub per 1/60 s | err @1.1 | err @1.3 | err @1.5 "
             "| max abs err | max KE/U |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in err[ver]:
        lines.append(f"| {r['langer_deg']:.0f} | {r['h_mm']:g} | {r['elements']:.0f} | {r['dt_sub_s']:.1e} "
                     f"| {r['nsub_per_60Hz_frame']:.0f} | {r['err_lam1p1']:+.4f} | {r['err_lam1p3']:+.4f} "
                     f"| {r['err_lam1p5']:+.4f} | {r['max_abs_err']:.4f} | {r['max_KE_over_U']:.1e} |")
    qs = (err["interactive"] == 0) & (err["T_load_s"] == 2 * T_LOAD)
    lines += ["", f"Quasi-static check (h = 0.5, dt = {DT_REF:g} s, T_load doubled to {2 * T_LOAD:g} s): "
              + "; ".join(f"{r['langer_deg']:.0f} deg max abs err {r['max_abs_err']:.4f}, "
                          f"max KE/U {r['max_KE_over_U']:.1e}" for r in err[qs])]
    conv = [(a, h, err[ver & (err["langer_deg"] == a) & (err["h_mm"] == h)]) for a in (0, 90)
            for h in sorted(set(err["h_mm"][ver]))]
    worst = max(r["max_abs_err"][np.argmin(r["dt_sub_s"])] for _, _, r in conv)
    ok_ku = all(r["max_KE_over_U"][np.argmin(r["dt_sub_s"])] < 0.01 for _, _, r in conv)
    lines += ["", f"Largest error at the finest dt of every h, both angles: {100 * worst:.2f} % "
              f"(KE/U < 1 % at those runs: {'yes' if ok_ku else 'no'}).", ""]
    lines += ["Initial slope (pull to 1.01, fit P = a eps + b eps^2):", "",
              "| Langer | a XPBD (MPa) | same fit on closed form (MPa) | E1 closed form (MPa) | XPBD vs E1 |",
              "|---|---|---|---|---|"]
    for r in slope:
        lines.append(f"| {r['langer_deg']:.0f} | {r['E_xpbd_MPa']:.4f} | {r['E_fit_of_analytic_curve_MPa']:.4f} "
                     f"| {r['E1_eq16_MPa']:.4f} | {r['rel_err_vs_E1']:+.4f} |")
    b = np.genfromtxt(RES / "e1b_curve_45.csv", delimiter=",", names=True)
    sel = b["lam"] >= 1.1 - 1e-9
    lines += ["", f"E1b (45 deg, h = 0.5, dt = {DT_REF:g} s): P11 at stretch {b['lam'][-1]:.2f} = "
              f"{b['P_xpbd_MPa'][-1]:.2f} MPa, mean F21 = {b['mean_F21'][-1]:+.4f} (shear coupling), "
              f"max KE/U = {b['KE_over_U'][sel].max():.1e}; max |P(dt) / P(2 dt) - 1| over stretch "
              f">= 1.1 = {np.abs(b['P_xpbd_MPa'][sel] / b['P_xpbd_2dt_MPa'][sel] - 1).max():.4f}. "
              "Curve: results/e1b_curve_45.csv (no closed form)."]
    h05 = err[ver & (err["h_mm"] == 0.5)]
    dts = sorted(set(h05["dt_sub_s"]))
    good = [dt for dt in dts if (h05["max_abs_err"][h05["dt_sub_s"] == dt] < 0.02).all()]
    ms1k = tim["ms_per_substep_cpu"][(tim["h_mm"] == 0.5) & (tim["nsub"] == 50)][0]
    lines += ["", "## Interactive mode (h = 0.5 mm, 60 Hz frames, 2 s pull)", "",
              "| Langer | n_sub/frame | dt_sub (s) | err @1.1 | err @1.3 | err @1.5 | max abs err "
              "| skipped (inverted) element updates |", "|---|---|---|---|---|---|---|---|"]
    for r in err[err["interactive"] == 1]:
        lines.append(f"| {r['langer_deg']:.0f} | {r['nsub_per_60Hz_frame']:.0f} | {r['dt_sub_s']:.1e} "
                     f"| {r['err_lam1p1']:+.3g} | {r['err_lam1p3']:+.3g} | {r['err_lam1p5']:+.3g} "
                     f"| {r['max_abs_err']:.3g} | {r['inverted_skips']:.0f} |")
    if (RES / "e1h_hold.csv").exists():
        hd = np.genfromtxt(RES / "e1h_hold.csv", delimiter=",", names=True)
        lines += ["", "## E1h stability: exact homogeneous state at stretch 1.5 (0 deg, h = 0.5 mm) held "
                  "for 3e5 substeps", "", "| dt_sub (s) | err at end | max abs err | max KE/U | skipped "
                  "(inverted) updates |", "|---|---|---|---|---|"]
        for r in np.atleast_1d(hd):
            lines.append(f"| {r['dt_sub_s']:.1e} | {r['err_end']:+.3g} | {r['max_abs_err']:.3g} "
                         f"| {r['max_KE_over_U']:.1e} | {r['inverted_skips']:.0f} |")
    if (RES / "e1i_hold_variants.csv").exists():
        hv = np.genfromtxt(RES / "e1i_hold_variants.csv", delimiter=",", names=True)
        lines += ["", "## E1i interactive-mode stability", "",
                  "Hold test (exact homogeneous state at stretch 1.5, 0 deg, h = 0.5 mm, 0.1 s): solver "
                  "variants at a substep size that diverges with the verified scheme.", "",
                  "| dt_sub (s) | omega | sweeps/substep | mass factor | err at end | max abs err | max KE/U "
                  "| skipped (inverted) updates |", "|---|---|---|---|---|---|---|---|"]
        for r in hv:
            lines.append(f"| {r['dt_sub_s']:.2e} | {r['omega']:g} | {r['n_iter']:.0f} | {r['mass_factor']:.3g} "
                         f"| {r['err_end']:+.3g} | {r['max_abs_err']:.3g} | {r['max_KE_over_U']:.1e} "
                         f"| {r['inverted_skips']:.0f} |")
        ms = np.genfromtxt(RES / "e1i_interactive_mass_scaled.csv", delimiter=",", names=True)
        lines += ["", f"60 Hz pulls (2 s, h = 0.5 mm) with mass scaling to dt_eff = {DT_EFF_H:g} s/mm x h "
                  "(mass factor = (dt_sub / dt_eff)^2; equivalently stiffness softened by 1 / factor, "
                  "same trajectory, stresses divided by the factor):", "",
                  "| Langer | n_sub/frame | mass factor | err @1.1 | err @1.3 | err @1.5 | max abs err "
                  "| max KE/U | skipped updates |", "|---|---|---|---|---|---|---|---|---|"]
        for r in ms:
            lines.append(f"| {r['langer_deg']:.0f} | {r['nsub']:.0f} | {r['mass_factor']:.3g} "
                         f"| {r['err_lam1p1']:+.3g} | {r['err_lam1p3']:+.3g} | {r['err_lam1p5']:+.3g} "
                         f"| {r['max_abs_err']:.3g} | {r['max_KE_over_U']:.1e} | {r['inverted_skips']:.0f} |")
    lines += ["", "## E1c timing (best of 10 frames, CPU time, single thread; stored values: M1 Pro; machine load average recorded)", "",
              "| elements | n_sub | ms/frame (CPU) | ms/frame (wall) | ms/substep | max n_sub in 16.7 ms "
              "| load avg |", "|---|---|---|---|---|---|---|"]
    for r in tim:
        lines.append(f"| {r['elements']:.0f} | {r['nsub']:.0f} | {r['ms_per_frame_cpu']:.2f} "
                     f"| {r['ms_per_frame_wall']:.2f} | {r['ms_per_substep_cpu']:.3f} "
                     f"| {r['max_nsub_in_16p7ms']:.0f} | {r['loadavg_1min']:.0f} |")
    if good:
        n_req = FRAME / max(good)
        lines += ["", f"Physical skin stiffness at h = 0.5 mm needs dt_sub <= {max(good):.1e} s for < 2 % "
                  f"(largest tested dt that passes at both angles), i.e. {n_req:.0f} substeps per 60 Hz "
                  f"frame, about {n_req * ms1k / 1e3:.1f} s of CPU per frame at {ms1k:.3f} ms/substep: "
                  f"{n_req * ms1k / 16.7:.0f}x slower than real time."]
    print("\n".join(lines))


if __name__ == "__main__":
    parts = sys.argv[1:] or ["a", "b", "c", "h", "i"]
    RES.mkdir(exist_ok=True)
    for p in parts if parts != ["report"] else []:
        {"a": e1a, "b": e1b, "c": e1c, "h": e1h, "i": e1i}[p]()
    summary()
