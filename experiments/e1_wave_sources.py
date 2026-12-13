"""Sources of the XPBD wave-speed error (case wave of experiments/e1_extra.py), one factor at a time.

Base case (as e1_extra): strip 30 x 2 mm, Langer 0 and 90 deg, pre-stretch 1.1, sin^2 displacement pulse of length
c tau = 2 mm and strain amplitude 1e-3 applied at x = 0, stations x = 5 and 15 mm, recorded until the pulse has passed
station 2 by 2 c tau, dt_sub = 2e-7 s/mm x h, one Gauss-Seidel sweep per substep, h = 0.6 and 0.4 mm.
Factors, each varied alone from the base:
  dt     dt_sub / h from 8e-7 to 6.25e-9 s/mm, h fixed
  mesh   h from 0.6 to 0.1 mm at dt_sub / h = 1.25e-8 s/mm (time error negligible, see dt) and at one absolute
         dt_sub = 2e-8 s
  iter   1, 2, 4, 8, 16 sweeps per substep (lambdas accumulated)
  ell    pulse length c tau from 1 to 12 mm, at the base dt_sub and at dt_sub / h = 1.25e-8 s/mm
  amp    strain amplitude 1e-4 and -1e-3 (material nonlinearity; a negative amplitude pulls the end first)
  win    record until 1 mm of travel before the reflection from x = 30 mm reaches station 2
  fe     reference for the time-converged limit: the same mesh, lumped masses and elastic forces (xpbd._elastic)
         integrated with explicit central differences (symplectic Euler) at dt_sub / h = 1.25e-8 s/mm, no constraints
Every job also applies the estimator (e1_extra.delay) to the exact, non-dispersive station signals of the same nodes,
sampled at the same dt and over the same window: err_estimator is the bias of the measurement itself.
Writes results/wave_sources/<job>.json (existing files are skipped) and results/wave_sources/summary.md.
Usage: python experiments/e1_wave_sources.py run | report     (E1X_PROCS processes, default 2)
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
from experiments.e1_extra import EPS_P, LAM0, RHO, WL, WW, X_ST, delay, rectangle_sets, wave_speed  # noqa: E402
from sim import mesh, xpbd  # noqa: E402
from sim.material import GOH_SKIN as P, fibre_dirs  # noqa: E402

OUT = ROOT / "results" / "wave_sources"
DT_BASE, DT_FINE = 2e-7, 1.25e-8          # s/mm: dt_sub / h of e1_extra and of the time-converged runs
ANGS, HS_BASE = (0, 90), (0.6, 0.4)


def job_wave(ang, h, dt, ell, n_iter=1, eps=EPS_P, win="base", integ="xpbd"):
    """e1_extra.job_wave with dt_sub (s), sweeps per substep, strain amplitude, window and integrator as parameters."""
    X, T = mesh.rectangle(WL, WW, h, 0)
    left, right, bot, top = rectangle_sets(X, WL, WW)
    fixed = np.zeros((len(X), 2), bool)
    fixed[left | right, 0] = True
    fixed[bot | top, 1] = True
    A = fibre_dirs(np.deg2rad(ang), P["gamma"], len(T))
    m = len(T)
    s_m, s_f, alive = np.ones(m), np.ones((m, 2)), np.ones(m, bool)
    c, C = wave_speed(A[0])
    tau, amp = ell / c, eps * ell / np.pi
    reach = X_ST[1] + 2 * ell if win == "base" else 2 * WL - X_ST[1] - 1.0   # mm of travel recorded
    n = int(np.ceil(reach / c / dt))
    sta = [np.flatnonzero(np.abs(X[:, 0] - xs) <= 0.5 * h) for xs in X_ST]
    X0 = X * [LAM0, 1.0]
    sig, inv = [], 0
    for a in (amp, 0.0):  # pulse run and no-pulse run (removes the solver's drift from the exact state)
        st = xpbd.make_state(X, T, A, RHO, fixed)
        st.x[:] = X0
        s = np.empty((n, 2))
        for k in range(n):
            t = (k + 1) * dt
            tg = X0.copy()
            tg[left, 0] += a * np.sin(np.pi * min(t, tau) / tau) ** 2
            if integ == "xpbd":
                xpbd.step(st, P, s_m, s_f, alive, dt, 1, tg, n_iter=n_iter)
            else:  # central differences on the same semi-discrete system (w = 0 on fixed DOFs)
                st.v -= dt * st.w * xpbd._elastic(st, P, s_m, s_f, alive)[1]
                st.x += dt * st.v
                st.x[st.fixed] = tg[st.fixed]
            s[k] = [st.x[i, 0].mean() for i in sta]
        sig.append(s)
        inv += st.n_inverted
    d = sig[0] - sig[1]
    xbar = [float(X[i, 0].mean()) for i in sta]
    c_meas = (xbar[1] - xbar[0]) / delay(d[:, 0], d[:, 1], dt)
    # the same estimator on the exact d'Alembert signals u = g(t - X/c) of the same station nodes
    t = (np.arange(n) + 1) * dt
    exact = [(amp * np.sin(np.pi * np.clip(t[:, None] - X[i, 0][None, :] / c, 0.0, tau) / tau) ** 2).mean(1) for i in sta]
    c_est = (xbar[1] - xbar[0]) / delay(exact[0], exact[1], dt)
    return dict(c_theory=c, C_tangent=C, c_meas=c_meas, err=c_meas / c - 1, err_estimator=c_est / c - 1,
                ell_over_h=ell / h, dt_over_h=dt / h, n_sub=n, m=m, amp=amp, xbar=xbar, inverted=inv,
                peak=[float(np.abs(d[:, j]).max()) for j in range(2)])


def key(ang, h, dt, ell, n_iter=1, eps=EPS_P, win="base", integ="xpbd"):
    return (ang, round(h, 6), float(f"{dt:.6g}"), ell, n_iter, eps, win, integ)


def name(k):
    ang, h, dt, ell, n_iter, eps, win, integ = k
    return f"a{ang}_h{h:g}_dt{dt:.4g}_l{ell:g}_i{n_iter}_e{eps:g}_{win}" + ("" if integ == "xpbd" else f"_{integ}")


def factors():
    """{factor: [(label, job key)]}; every factor holds the base row so each table reads on its own."""
    F = {f: [] for f in ("dt", "mesh_fine", "mesh_fixed", "iter", "ell", "ell_fine", "amp", "win", "fe")}
    for ang in ANGS:
        for h in HS_BASE:
            base = dict(ang=ang, h=h, dt=DT_BASE * h, ell=2.0)
            for r in (8e-7, 4e-7, 2e-7, 1e-7, 5e-8, 2.5e-8, 1.25e-8, 6.25e-9):
                F["dt"].append((f"{r:g}", key(**dict(base, dt=r * h))))
            for n_it in (1, 2, 4, 8, 16):
                F["iter"].append((n_it, key(**base, n_iter=n_it)))
            for ell in (1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0):
                F["ell"].append((ell, key(**dict(base, ell=ell))))
                F["ell_fine"].append((ell, key(**dict(base, ell=ell, dt=DT_FINE * h))))
            for eps in (1e-4, EPS_P, -EPS_P):
                F["amp"].append((eps, key(**base, eps=eps)))
            for win in ("base", "long"):
                F["win"].append((win, key(**base, win=win)))
            for integ in ("xpbd", "cd"):
                F["fe"].append((integ, key(**dict(base, dt=DT_FINE * h), integ=integ)))
        for h in (0.6, 0.4, 0.28, 0.2, 0.14, 0.1):
            F["mesh_fine"].append((h, key(ang, h, DT_FINE * h, 2.0)))
            F["mesh_fixed"].append((h, key(ang, h, 2e-8, 2.0)))
    return F


def run_one(k):
    f = OUT / f"{name(k)}.json"
    if f.exists():
        return f"skip {f.name}"
    t_wall, t_cpu = time.perf_counter(), time.process_time()
    out = job_wave(*k)
    out.update(job=list(k), wall_s=time.perf_counter() - t_wall, cpu_s=time.process_time() - t_cpu)
    f.write_text(json.dumps(out))
    return f"{f.name}: err {100 * out['err']:+.2f} %, cpu {out['cpu_s']:.0f} s"


def check_base():
    """The parametrised job must reproduce the stored e1_extra wave result bit for bit."""
    ref = json.loads((ROOT / "results" / "e1x" / "wave_0_0.6_2e-07_2.json").read_text())
    new = job_wave(0, 0.6, DT_BASE * 0.6, 2.0)
    assert new["c_meas"] == ref["c_meas"], (new["c_meas"], ref["c_meas"])
    return f"base reproduces e1x wave_0_0.6_2e-07_2: err {100 * new['err']:+.3f} %"


def run():
    print(check_base(), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    js = sorted({k for rows in factors().values() for _, k in rows}, key=lambda k: k[1] ** -3 / k[2] * k[3], reverse=True)
    with Pool(int(os.environ.get("E1X_PROCS", "2"))) as pool:
        for msg in pool.imap_unordered(run_one, js):
            print(msg, flush=True)


def load(k):
    f = OUT / f"{name(k)}.json"
    return json.loads(f.read_text()) if f.exists() else None


TITLES = {"dt": "substep at fixed mesh (dt_sub / h, s/mm); pulse 2 mm",
          "mesh_fine": "mesh size at dt_sub / h = 1.25e-8 s/mm (time error removed); pulse 2 mm",
          "mesh_fixed": "mesh size at one absolute dt_sub = 2e-8 s; pulse 2 mm",
          "iter": "Gauss-Seidel sweeps per substep at the base dt_sub; pulse 2 mm",
          "ell": "pulse length c tau (mm) at the base dt_sub",
          "ell_fine": "pulse length c tau (mm) at dt_sub / h = 1.25e-8 s/mm",
          "amp": "strain amplitude (negative: end pulled first) at the base dt_sub; pulse 2 mm",
          "win": "recording window (base: pulse + 2 c tau past station 2; long: until the end reflection)",
          "fe": "time-converged limit, dt_sub / h = 1.25e-8 s/mm: XPBD vs explicit central differences on the same mesh"}


def report():
    F, L = factors(), ["# Wave-speed error by source (generated by experiments/e1_wave_sources.py; set-up in its docstring)", "",
                       "Entries: measured / sqrt(C / rho) - 1 in %; in brackets the estimator's own bias on the exact signals.", ""]
    summary = {}
    for f, rows in F.items():
        hs = sorted({k[1] for _, k in rows}, reverse=True)
        cols = [(a, h) for a in ANGS for h in hs] if not f.startswith("mesh") else [(a, None) for a in ANGS]
        labels = list(dict.fromkeys(lab for lab, _ in rows))
        L += [f"## {TITLES[f]}", ""]
        if f.startswith("mesh"):
            L += ["| h (mm) | Langer 0 | Langer 90 |", "|---|---|---|"]
        else:
            L += ["| value | " + " | ".join(f"{a} deg, h {h:g}" for a, h in cols) + " |", "|---|" + "---|" * len(cols)]
        summary[f] = []
        for lab in labels:
            cells = []
            for a, h in cols:
                k = next((k for l2, k in rows if l2 == lab and k[0] == a and (h is None or k[1] == h)), None)
                r = load(k) if k else None
                cells.append("-" if r is None else f"{100 * r['err']:+.2f} ({100 * r['err_estimator']:+.2f})")
                if r:
                    summary[f].append(dict(value=lab, ang=a, h=k[1], dt=k[2], ell=k[3], n_iter=k[4], eps=k[5], win=k[6], integ=k[7],
                                           err=r["err"], err_estimator=r["err_estimator"], inverted=r["inverted"], cpu_s=r["cpu_s"]))
            L.append(f"| {lab} | " + " | ".join(cells) + " |")
        L.append("")
    tot = sum(r["cpu_s"] for f in OUT.glob("a*.json") for r in [json.loads(f.read_text())])
    inv = sum(r["inverted"] for f in OUT.glob("a*.json") for r in [json.loads(f.read_text())])
    L += [f"Total CPU {tot / 60:.1f} min over {len(list(OUT.glob('a*.json')))} runs; skipped (inverted) updates {inv}."]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        run()
    elif sys.argv[1:2] == ["report"]:
        report()
    else:
        print(__doc__)
