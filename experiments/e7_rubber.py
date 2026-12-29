"""E7: the scalar crack band against measured tearing forces: the edge-cut strips of Rivlin and Thomas, J. Polym. Sci. 10
(1953) 291-318, Tables IV and V (three natural-rubber vulcanizates, 20 tests).

A strip of width a and thickness t with an edge cut of length c is pulled until it tears catastrophically at the force F.
Inputs of the model, all measured by the authors on other test pieces of the same sheets: C1 and C2 = alpha C1 of the
Mooney law and the tearing energy T (their "simple extension" tear test), used as the fracture energy G. Nothing is
fitted to the strips. Not reported there and chosen here: the strip length between the clamps (2.5 a; they give more than
2 a) and the onset energy density psi_on = G / h_crit with h_crit = 1 mm. Elements of size h = h_crit / 4 along the line of
the cut, damage allowed everywhere but next to the clamps.
Solvers: qs (sim/qs.py), xpbd (one sweep per substep), fem (explicit, sim/fem_explicit.py). The prediction is the largest
force. The dynamic runs pull at a constant clamp-stretch rate that is slow against the wave transit of the strip.
griffith is not a solver of the crack band: the force at which the undamaged strip releases T per unit growth of the cut.
Usage: python experiments/e7_rubber.py one <qs|xpbd|fem|griffith> <test 0-19> [h=..] [hcrit=..] [seed=..] [len=..] [rate=..] [step=..] [far=..]
       -> results/e7_rubber/<solver>/t<test>[_opt].json (never overwrites)
       python experiments/e7_rubber.py theory | report (-> results/e7_rubber/summary.json)
       python experiments/e7_rubber.py snap <test> -> results/e7_rubber/snap_t<test>.npz (qs: mesh, positions and damage at the
       largest force and at the end)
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
from scipy.optimize import brentq  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim import fem_explicit as fem, xpbd  # noqa: E402
from sim.damage import DamageParams  # noqa: E402
from sim.damage_nb import ScalarDamageNB, step_coupled  # noqa: E402
from sim.damage_scalar import ScalarDamage  # noqa: E402
from sim.material import fibre_dirs, rubber  # noqa: E402
from sim.mesh import sent  # noqa: E402
from sim.qs import QS  # noqa: E402

OUT = ROOT / "results" / "e7_rubber"
KGF = 9.80665                                                   # N
# Table IV: C1 (kg/cm^2), alpha = C2 / C1, T (10^6 erg/cm^2 = N/mm)
RUBBER = {"A": (1.00, 0.90, 5.2), "D": (1.42, 0.74, 6.9), "E": (1.85, 0.54, 2.3)}
# Table V: vulcanizate, a (cm), t (mm), c (cm), F (kg)
TESTS = [("A", 6.1, 0.80, 0.55, 2.38), ("A", 6.1, 0.80, 1.50, 1.72), ("A", 6.5, 0.90, 0.93, 2.05), ("A", 6.5, 0.90, 1.10, 2.66),
         ("A", 2.9, 0.90, 0.33, 1.66), ("A", 2.9, 0.82, 0.49, 1.20), ("A", 5.0, 0.82, 0.53, 2.10), ("A", 5.0, 0.82, 0.84, 1.77),
         ("D", 6.0, 1.60, 1.103, 4.9), ("D", 5.5, 1.60, 1.148, 4.4), ("D", 4.65, 1.60, 0.691, 4.3), ("D", 2.7, 1.61, 0.462, 2.88),
         ("D", 4.3, 1.57, 0.888, 3.38), ("E", 9.0, 0.81, 1.54, 1.77), ("E", 9.0, 0.81, 1.61, 1.88), ("E", 8.13, 0.81, 0.88, 2.82),
         ("E", 8.13, 0.81, 1.08, 2.33), ("E", 7.35, 0.81, 0.49, 3.16), ("E", 7.35, 0.81, 0.58, 2.38), ("E", 3.95, 0.80, 0.29, 2.10)]
RHO = 0.95e-9                                                   # t/mm^3, natural rubber (assumed; the pull is quasi-static)
DEFAULT = dict(h=0.25, hcrit=1.0, seed=0, len=2.5, rate=3.0, step=0.01, far=1e9)   # step: stretch per load step (qs); far: largest element
DT_H = 1.2e-6                                                   # XPBD substep over element size (s/mm)


def test(i):
    """Test i in N and mm: (rubber, C1, C2, G, width, cut length, measured force per thickness)."""
    v, a, t, c, F = TESTS[i]
    C1, al, T = RUBBER[v]
    return v, C1 * KGF / 100, al * C1 * KGF / 100, T, 10 * a, 10 * c, F * KGF / t


def simple_tension(lam, C1, C2):
    """Energy density and nominal stress of the uncut strip."""
    return C1 * (lam ** 2 + 2 / lam - 3) + C2 * (1 / lam ** 2 + 2 * lam - 3), 2 * (lam - lam ** -2) * (C1 + C2 / lam)


def lindley(lam):
    """The factor K' of an edge cut in the fit of Lindley (1972), strain in place of the authors' constant 2."""
    return (2.95 - 0.08 * (lam - 1)) / np.sqrt(lam)


def theory(i, k=lambda lam: 2.0):
    """Force per thickness at which 2 K' c W0 = T (Rivlin and Thomas, Section 9); K' = 2 is the value they fitted."""
    _, C1, C2, G, a, c, _ = test(i)
    lam = brentq(lambda s: 2 * k(s) * c * simple_tension(s, C1, C2)[0] - G, 1 + 1e-9, 20)
    return a * simple_tension(lam, C1, C2)[1], lam


def mesh(i, o):
    _, C1, C2, G, a, c, _ = test(i)
    L = o["len"] * a
    X, T = sent(L, a, c, h=o["h"], h_far=min(o["far"], max(3 * o["h"], a / 14)), band=6 * o["h"], nw=0.6 * o["h"], seed=o["seed"])
    left, right = X[:, 0] < 1e-9, X[:, 0] > L - 1e-9
    P = X[T]
    line = (P[..., 0].min(1) < L / 2) & (P[..., 0].max(1) > L / 2) & (P[..., 1].mean(1) > c - a / 2)
    assert np.ptp(P[line][..., 0], axis=1).max() < 2 * o["h"], "a coarse step jumped over the fine band at the cut line: set far="
    xc = X[T].mean(1)[:, 0]
    return X, T, L, left, right, (xc > 0.15 * L) & (xc < 0.85 * L), rubber(C1, C2), DamageParams(Gf=G), G / o["hcrit"]


def qs(i, o, snap=None):
    """snap: list that receives (positions, live elements, damage, clamp stretch) after every load step."""
    X, T, L, left, right, zone, p, pd, psi_on = mesh(i, o)
    A = fibre_dirs(0.0, 0.0, len(T))
    sol, dmg = QS(X, T, A, p), ScalarDamage(X, T, A, p, pd, zone=zone, psi_on=psi_on)
    fixed = np.repeat(left | right, 2)
    x, lam, rows, nbad = X.copy(), 1.0, [], 0
    while lam < 6.0:
        lam += o["step"]
        x[:, 0] += o["step"] * X[:, 0]
        x[right, 0] = L * lam
        for it in range(200):                                    # damage at fixed clamps until it stops changing
            f = dmg.factors()
            x, _, ok = sol.solve(x, fixed, *f)
            nbad += not ok
            d0 = dmg.d_f.copy()
            if dmg.update(sol.element_F(x), sol.area) == 0 and np.abs(dmg.d_f - d0).max() < 1e-3:
                break
            if it and (~dmg.alive).sum() > 40:                   # the crack runs at this stretch: the peak is behind
                break
        F = float(sol.internal_force(x, *dmg.factors())[right, 0].sum())
        rows.append(dict(lam=lam, F=F, n_dead=int((~dmg.alive).sum()), stag=it + 1))
        if snap is not None:
            snap.append((x.copy(), dmg.alive.copy(), dmg.d_f[:, 0].copy(), lam))
        if F < 0.9 * max(r["F"] for r in rows) or rows[-1]["n_dead"] > 40:
            break
    return dict(m=len(T), rows=rows, unconverged=nbad, oversized=int(dmg.oversized.sum()), dead_xy=X[T].mean(1)[~dmg.alive].tolist())


def griffith(i, o):
    """Clamp force at which the energy release rate of the undamaged strip equals T. Rate: -dU/dc at fixed clamps, from
    moving the reference positions of the nodes around the tip along the cut (rigidly within c / 4, fading to zero at c / 2 or
    the far edge); at equilibrium the current positions do not contribute."""
    X, T, L, left, right, _, p, pd, _ = mesh(i, o)
    _, _, _, G, a, c, _ = test(i)
    A, ones = fibre_dirs(0.0, 0.0, len(T)), (np.ones(len(T)), np.ones((len(T), 2)), np.ones(len(T), bool))
    sol, fixed = QS(X, T, A, p), np.repeat(left | right, 2)
    r = np.hypot(X[:, 0] - L / 2, X[:, 1] - (c - a / 2))
    r1, r2 = 0.25 * c, 0.5 * c
    V = np.zeros_like(X); V[:, 1] = np.clip((r2 - r) / (r2 - r1), 0.0, 1.0)
    eps = 1e-4 * c
    q = [QS(X + s * eps * V, T, A, p) for s in (1, -1)]
    x, lam, rows, nbad = X.copy(), 1.0, [], 0
    while lam < 6.0 and (not rows or rows[-1]["G"] < G):
        lam += 0.01
        x[:, 0] += 0.01 * X[:, 0]; x[right, 0] = L * lam
        x, _, ok = sol.solve(x, fixed, *ones)
        nbad += not ok
        rows.append(dict(lam=lam, F=float(sol.internal_force(x, *ones)[right, 0].sum()),
                         G=float(-(q[0].energy_grad(x, *ones)[0] - q[1].energy_grad(x, *ones)[0]) / (2 * eps))))
    u, v = rows[-2], rows[-1]
    t = (G - u["G"]) / (v["G"] - u["G"])
    return dict(m=len(T), rows=rows, unconverged=nbad, oversized=0, dead_xy=[], F_max=u["F"] + t * (v["F"] - u["F"]))


def dynamic(i, o, solver):
    X, T, L, left, right, zone, p, pd, psi_on = mesh(i, o)
    A = fibre_dirs(0.0, 0.0, len(T))
    st = xpbd.make_state(X, T, A, RHO, left | right)
    dmg = ScalarDamageNB(X, T, A, p, pd, zone=zone, psi_on=psi_on)
    if solver == "fem":
        fem.prepare(st, RHO, p, dmg)
    st.v[:, 0] = o["rate"] * X[:, 0]                              # start at the constant stretch rate, without a wave
    xp_step, fem_step = step_coupled, fem.advance
    if os.environ.get("ABL_GPU") == "1":
        from sim import fem_gpu, xpbd_gpu
        xp_step, fem_step = xpbd_gpu.step_coupled, fem_gpu.advance
    n, dt = 200, DT_H * o["h"]
    rows, lam, t = [], 1.0, 0.0
    while lam < 6.0:
        t += n * dt
        lam = 1.0 + o["rate"] * t
        tg = st.x.copy()
        tg[right, 0] = L * lam
        if solver == "xpbd":
            xp_step(st, dmg, n * dt, n, tg)
        else:
            fem_step(st, dmg, n * dt, tg, sf=0.2)
        F = float(xpbd.reaction_force(st, p, *dmg.factors(), right)[0])
        rows.append(dict(lam=lam, F=F, n_dead=int((~dmg.alive).sum())))
        if F < 0.8 * max(r["F"] for r in rows) and rows[-1]["n_dead"] > 5:
            break
    return dict(m=len(T), rows=rows[:: max(1, len(rows) // 400)] + rows[-1:], F_max=max(r["F"] for r in rows), inverted=int(st.n_inverted),
                oversized=int(dmg.oversized.sum()), dead_xy=X[T].mean(1)[~dmg.alive].tolist())


def one(solver, i, **kw):
    o = dict(DEFAULT, **kw)
    tag = "".join(f"_{k}{o[k]:g}" for k in DEFAULT if o[k] != DEFAULT[k])
    f = OUT / solver / f"t{i:02d}{tag}.json"
    if f.exists():
        return f"{f.name}: exists, not rerun"
    t0, c0 = time.time(), time.process_time()
    r = dict(qs=qs, griffith=griffith)[solver](i, o) if solver in ("qs", "griffith") else dynamic(i, o, solver)
    r.setdefault("F_max", max(q["F"] for q in r["rows"]))
    v, *_, a, c, Fm = test(i)
    r.update(test=i, solver=solver, opt=o, rubber=v, a=a, c=c, F_exp=Fm, F_theory=theory(i)[0], wall=time.time() - t0, cpu=time.process_time() - c0,
             gpu=solver in ("xpbd", "fem") and os.environ.get("ABL_GPU") == "1", host=dict(machine=platform.machine(), python=platform.python_version()))
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(r))
    return f"{solver} {f.name}: m={r['m']} dead={len(r['dead_xy'])} lam={r['rows'][-1]['lam']:.2f} wall={r['wall']:.0f}s"


def stat(q):
    """Geometric mean, SD of the logarithm, range, number within 20 % of 1, 95 % t interval of the geometric mean."""
    from scipy.stats import t
    ln = np.log(q)
    m, s, w = ln.mean(), ln.std(ddof=1), t.ppf(0.975, len(q) - 1) * ln.std(ddof=1) / np.sqrt(len(q))
    return dict(gm=float(np.exp(m)), sd=float(s), lo=float(np.min(q)), hi=float(np.max(q)), n20=int((np.abs(np.asarray(q) - 1) <= 0.2).sum()),
                ci=[float(np.exp(m - w)), float(np.exp(m + w))], n=len(q))


def report():
    """Largest forces of all stored runs against the measured ones and against the Griffith force of the undamaged strip."""
    n = range(len(TESTS))
    F = lambda s, tag="": np.array([json.loads(f.read_text())["F_max"] if (f := OUT / s / f"t{i:02d}{tag}.json").exists() else np.nan for i in n])  # noqa: E731
    exp, rub, gr = np.array([test(i)[6] for i in n]), np.array([test(i)[0] for i in n]), F("griffith")
    k2, lin = np.array([theory(i)[0] for i in n]), np.array([theory(i, lindley)[0] for i in n])
    need = np.array([brentq(lambda s, i=i: _griffith_scaled(i, s) - exp[i], 0.05, 4) for i in n])   # T that would explain each force
    r = dict(griffith_exp=stat(gr / exp), theory_exp=stat(k2 / exp), lindley_exp=stat(lin / exp), T_needed=stat(need), solvers={}, sensitivity={})
    seeds = [F("qs", "" if s == 0 else f"_seed{s}") for s in range(5)]
    for name, f in (("qs", F("qs")), ("qs_seeds", np.mean(seeds, 0)), ("xpbd", F("xpbd")), ("fem", F("fem"))):
        if np.isfinite(f).all():
            r["solvers"][name] = dict(F=f.tolist(), exp=stat(f / exp), griffith=stat(f / gr), rubber={v: stat((f / exp)[rub == v]) for v in RUBBER},
                                      qs=stat(f / F("qs")), qs_dev_max=float(np.abs(f / F("qs") - 1).max()))
    r.update(F_exp=exp.tolist(), F_griffith=gr.tolist(), mesh_sd=float(np.sqrt(np.mean(np.log(seeds).var(0, ddof=1)))) if np.isfinite(seeds).all() else None)
    for f in sorted((OUT / "qs").glob("t*_*.json")):
        q = json.loads(f.read_text())
        w = _ligament(q)
        r["sensitivity"][f.stem] = dict(change=q["F_max"] / F("qs")[q["test"]] - 1, griffith=q["F_max"] / gr[q["test"]], valid=w)
    (OUT / "summary.json").write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k not in ("F_exp", "F_griffith")}, indent=1))


def _ligament(q):
    """False for a stored run whose mesh is coarse across the cut line (the assertion of mesh)."""
    try:
        mesh(q["test"], dict(DEFAULT, **q["opt"]))
        return True
    except AssertionError:
        return False


def _griffith_scaled(i, s):
    """Force of the stored Griffith run at which the energy release rate reaches s times T (closed form beyond the stored steps)."""
    rows, G = json.loads((OUT / "griffith" / f"t{i:02d}.json").read_text())["rows"], test(i)[3]
    g, f = np.array([q["G"] for q in rows]), np.array([q["F"] for q in rows])
    if s * G <= g[-1]:
        return float(np.interp(s * G, g, f))
    _, C1, C2, _, a, c, _ = test(i)
    lam = lambda e: brentq(lambda v: 2 * lindley(v) * c * simple_tension(v, C1, C2)[0] - e, 1 + 1e-9, 20)  # noqa: E731
    return float(f[-1] * simple_tension(lam(s * G), C1, C2)[1] / simple_tension(lam(g[-1]), C1, C2)[1])


if __name__ == "__main__":
    a = sys.argv[1:]
    assert a, __doc__
    if a[0] == "one":
        kw = {k: (int if k == "seed" else float)(v) for k, v in (s.split("=") for s in a[3:])}
        print(one(a[1], int(a[2]), **kw), flush=True)
    elif a[0] == "snap":                                         # the strip of one test at its largest force and at the end
        i, s = int(a[1]), []
        r = qs(i, dict(DEFAULT), s)
        k = int(np.argmax([q["F"] for q in r["rows"]]))
        X, T, *_ = mesh(i, dict(DEFAULT))
        f = OUT / f"snap_t{i:02d}.npz"
        assert not f.exists(), f"{f} exists"
        np.savez_compressed(f, X=X, T=T, **{f"{n}{j}": v for j, q in enumerate((s[k], s[-1])) for n, v in zip(("x", "alive", "d", "lam"), q)})
        print(f.name, "peak at", s[k][3], "end at", s[-1][3], "eroded", int((~s[-1][1]).sum()))
    elif a[0] == "report":
        report()
    elif a[0] == "theory":
        for i in range(len(TESTS)):
            print(i, TESTS[i], "K'=2: lam %.2f" % theory(i)[1])
