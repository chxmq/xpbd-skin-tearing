"""E8: tearing at interactive rates with a Newton-solved implicit step (sim/fem_fast.py) in place of XPBD's one-sweep projection.

Pure-shear strip of E3 (40 x 5 mm, 8 mm notch, G = 5 N/mm), clamps pulled at a constant rate to stretch 1.35 in 2 s and then held, 60 Hz
frames with n steps each, until the tip has passed 34 mm or 4 s of simulated time. One damage variable on the whole energy:
arm `one` on the skin-like membrane, `scalar` on the isotropic membrane. Wall time is taken per frame (steps, damage, clamp
targets), without output. Physical stiffness, no mass scaling, no damping besides that of backward Euler.
Usage: python experiments/e8_interactive.py run      -> results/e8_interactive/tear.json (all arms, sizes, meshes, budgets)
       python experiments/e8_interactive.py frames   -> results/e8_interactive/frames.json (time of every frame, h = 0.6 mm, 10 steps per frame, mesh seed 0)
       python experiments/e8_interactive.py pull     -> results/e8_interactive/pull.json (undamaged E1 strip against the closed form)
       python experiments/e8_interactive.py ref h seed arm -> results/e8_interactive/ref_*.json (quasi-static peak force, sim/qs.py)
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import e1_verification as E1  # noqa: E402
import e3_pureshear as PS  # noqa: E402
import e3_scalar as S  # noqa: E402
from sim import xpbd  # noqa: E402
from sim.damage import DamageParams  # noqa: E402
from sim.damage_nb import DamageNB, ScalarDamageNB  # noqa: E402
from sim.damage_scalar import ScalarDamage  # noqa: E402
from sim.fem_fast import FastBE  # noqa: E402
from sim.material import GOH_SKIN, analytic_uniaxial, fibre_dirs  # noqa: E402
from sim.mesh import trouser  # noqa: E402
from sim.qs import QS  # noqa: E402

OUT = ROOT / "results" / "e8_interactive"
MAT = {"one": GOH_SKIN, "scalar": S.NH}
FRAME, T_PULL, T_MAX, LAM_END, RHO = 1 / 60, 2.0, 4.0, 1.35, 1.1e-9
BUDGETS, SIZES, SEEDS, ITERS = (1, 2, 4, 10), (0.6, 0.4, 0.28), (0, 1, 2), 30


def strip(arm, h, seed):
    X, T = trouser(PS.L, PS.H0, PS.A0, h=h, band=1.5, seed=seed)
    A = fibre_dirs(PS.LANGER, GOH_SKIN["gamma"], len(T))
    c = X[T].mean(1)
    zone = (c[:, 0] > PS.A0 - 1.0) & (c[:, 0] < PS.L - 2.0) & (np.abs(c[:, 1]) < PS.BAND)
    return X, T, A, c, zone, X[:, 1] > PS.H0 / 2 - 1e-9, X[:, 1] < -PS.H0 / 2 + 1e-9


def tear(arm, h, seed, n):
    p = MAT[arm]
    X, T, A, c, zone, top, bot = strip(arm, h, seed)
    st = xpbd.make_state(X, T, A, RHO, top | bot)
    dmg = ScalarDamageNB(X, T, A, p, DamageParams(Gf=S.G), zone=zone, psi_on=S.PSI_ON)
    sol = FastBE(st, p)
    dt = FRAME / n
    ms, cpu, F, W, l0, newton, tip, inv, solves, died = [], [], [], 0.0, 1.0, [], PS.A0, 0, [], []
    while st.t < T_MAX - 1e-9 and tip < PS.L - 6.0:
        t0, c0, n0, s0 = time.perf_counter(), time.process_time(), st.newton, st.solves
        for _ in range(n):
            lam = 1 + (LAM_END - 1) * min((st.t + dt) / T_PULL, 1.0)
            tg = st.x.copy()
            tg[top | bot, 1] = X[top | bot, 1] * lam
            sol.step(dmg, dt, tg, iters=ITERS)
            t1, c1 = time.perf_counter(), time.process_time()
            R = xpbd.reaction_force(st, p, *sol.fac, top)[1]     # with the damage of the last solve of the step
            Fe = xpbd.element_F(st)
            W += R * PS.H0 * (lam - l0)                          # backward Euler: force at the end of the step
            F.append(R); l0 = lam
            inv += int(((Fe[:, 0, 0] * Fe[:, 1, 1] - Fe[:, 0, 1] * Fe[:, 1, 0]) <= 0)[dmg.alive].sum())
            t0 += time.perf_counter() - t1                       # bookkeeping of this script is not solver time
            c0 += time.process_time() - c1
        ms.append(1e3 * (time.perf_counter() - t0)); cpu.append(1e3 * (time.process_time() - c0)); newton.append(st.newton - n0); solves.append(st.solves - s0)
        dead = ~dmg.alive
        died.append(int(dead.sum()))
        tip = float(c[dead, 0].max()) if dead.any() else PS.A0
    s = dmg.factors()
    U, K = xpbd.energies(st, p, *s)[0], 0.5 * float((st.mass[:, None] * st.v ** 2 * ~st.fixed).sum())
    D = dmg.dissipated + dmg.eroded
    ms, first = np.array(ms), next((i for i, q in enumerate(F) if q < 0.98 * max(F) and i > int(np.argmax(F))), len(F))
    return dict(arm=arm, h=h, seed=seed, n=n, m=len(T), frames=len(ms), cpu_mean=float(np.mean(cpu)), cpu_p95=float(np.percentile(cpu, 95)),
                cpu_max=float(max(cpu[1:])), solves_per_step=st.solves / st.steps, ms_mean=float(ms.mean()), ms_p95=float(np.percentile(ms, 95)), ms_max=float(ms[1:].max()),
                ms_tear=float(ms[first // n:].mean()) if first < len(F) else None, newton_per_step=st.newton / st.steps, newton_frame_max=int(max(newton)),
                n_fail=st.n_fail, n_shift=st.n_shift, n_cap=st.n_cap, frame_cpu=cpu, frame_solves=solves, frame_dead=died, inverted=inv, tip=tip, crossed=tip >= PS.L - 6.0, F_peak=float(max(F)), W=W, U=U, K=K, D=D,
                Gbook=D / max(tip - PS.A0, 1e-9) / S.G, unbooked=(W - U - K - D) / W, band=float(st.area[dead & (c[:, 0] > 11) & (c[:, 0] < 32)].sum() / 21 / h))


def run():
    f = OUT / "tear.json"
    assert not f.exists(), f"{f} exists; stored results are not overwritten"
    OUT.mkdir(parents=True, exist_ok=True)
    tear("scalar", 0.6, 0, 1)                                    # compile
    rows = []
    for arm in MAT:
        for h in SIZES:
            for n in BUDGETS:
                for s in SEEDS:
                    rows.append(tear(arm, h, s, n)); r = rows[-1]
                    print(f"{arm:6s} h{h} n{n:2d} s{s}: {r['ms_mean']:5.1f} ms/frame (cpu {r['cpu_mean']:.1f}, p95 {r['cpu_p95']:.1f}, max {r['cpu_max']:.1f}) crossed {r['crossed']} G_book/G {r['Gbook']:.3f} "
                          f"F {r['F_peak']:.2f} unbooked {100 * r['unbooked']:.0f}% band {r['band']:.2f} inv {r['inverted']} fail {r['n_fail']}", flush=True)
    f.write_text(json.dumps(dict(rows=rows, host=dict(machine=platform.machine(), load=os.getloadavg(), python=platform.python_version()))))


def frames():
    """Two runs of run() on their own: h = 0.6 mm, 10 steps per frame, mesh seed 0."""
    f = OUT / "frames.json"
    assert not f.exists(), f"{f} exists"
    tear("scalar", 0.6, 0, 1)
    f.write_text(json.dumps(dict(rows=[tear(arm, 0.6, 0, 10) for arm in MAT], load=os.getloadavg())))


def ref(h, seed, arm):
    """Peak force of the quasi-static solver (load steps of 0.002 in stretch near the peak; damage at fixed clamps until it stops)."""
    f = OUT / f"ref_{arm}_h{h:g}_s{seed}.json"
    assert not f.exists(), f"{f} exists"
    p = MAT[arm]
    X, T, A, c, zone, top, bot = strip(arm, h, seed)
    q, dmg = QS(X, T, A, p), ScalarDamage(X, T, A, p, DamageParams(Gf=S.G), zone=zone, psi_on=S.PSI_ON)
    fixed, x, lam, F = np.repeat(top | bot, 2), X.copy(), 1.0, []
    while lam < 1.6 and (~dmg.alive).sum() < 15:
        dl = 0.01 if lam < 1.12 else 0.002
        lam += dl
        x[:, 1] += dl * X[:, 1]; x[top | bot, 1] = X[top | bot, 1] * lam
        for _ in range(100):
            x, *_ = q.solve(x, fixed, *dmg.factors())
            d0 = dmg.d_f.copy()
            if dmg.update(q.element_F(x), q.area) == 0 and np.abs(dmg.d_f - d0).max() < 1e-3 or (~dmg.alive).sum() >= 15:
                break
        F.append((lam, float(q.internal_force(x, *dmg.factors())[top, 1].sum())))
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(dict(arm=arm, h=h, seed=seed, F_peak=max(v for _, v in F), rows=F)))   # booked energy: stored E3 runs
    print(f.name, "peak", round(max(v for _, v in F), 2), flush=True)


def pull():
    """The undamaged uniaxial pull of E1 (20 x 6 mm, h = 0.5 mm, stretch 1.5 in 2 s, cosine-eased) against the closed form: largest
    nominal-stress error over stretches 1.1-1.5, as e3_implicit.pull, and wall time per frame."""
    f = OUT / "pull.json"
    assert not f.exists(), f"{f} exists"
    grid, rows = E1.LAM_GRID, []
    for ang in (0, 0, 90):                                       # the first pass compiles and is dropped
        for n in BUDGETS:
            st, left, right = E1.strip(0.5, ang)
            m, dt = len(st.T), FRAME / n
            sol, dmg = FastBE(st, GOH_SKIN), DamageNB(st.X, st.T, st.A, GOH_SKIN, DamageParams(), zone=np.zeros(m, bool))
            lam_of = lambda t: 1 + (grid[-1] - 1) * 0.5 * (1 - np.cos(np.pi * min(t, 2.0) / 2.0))  # noqa: E731
            lam, P, ms = [], [], []
            for _ in range(120):
                t0 = time.perf_counter()
                for _ in range(n):
                    tg = st.x.copy()
                    tg[right, 0] = E1.L * lam_of(st.t + dt)
                    sol.step(dmg, dt, tg, update=False)
                ms.append(1e3 * (time.perf_counter() - t0))
                lam.append(lam_of(st.t)); P.append(xpbd.reaction_force(st, GOH_SKIN, *dmg.factors(), right)[0] / E1.W)
            lam, P = np.array(lam), np.array(P)
            sel = lam >= 1.1
            g = np.radians(41.0 if ang == 0 else 49.0)           # fibre angle to the load axis
            ref_ = np.array([analytic_uniaxial(v, GOH_SKIN, g)[2] for v in lam[sel]])
            rows.append(dict(ang=ang, n=n, m=m, err=float(np.abs(P[sel] / ref_ - 1).max()), ms_mean=float(np.mean(ms)), ms_max=float(max(ms[1:])),
                             newton_per_step=st.newton / st.steps, n_fail=st.n_fail))
    rows = rows[len(BUDGETS):]
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(dict(rows=rows, load=os.getloadavg())))
    for r in rows:
        print(f"{r['ang']:2d} deg n{r['n']:2d}: err {100 * r['err']:.3f}% {r['ms_mean']:.1f} ms/frame (max {r['ms_max']:.1f}) fail {r['n_fail']}")


if __name__ == "__main__":
    a = sys.argv[1:]
    assert a, __doc__
    if a[0] in ("run", "frames"):
        run() if a[0] == "run" else frames()
    elif a[0] == "pull":
        pull()
    elif a[0] == "ref":
        ref(float(a[1]), int(a[2]), a[3])
