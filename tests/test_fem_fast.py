"""Compiled backward Euler (sim.fem_fast) against the reference implicit solver (sim.fem_implicit): a notched strip of the
skin-like membrane pulled until elements are removed, one damage variable on the whole energy."""
import numpy as np

from experiments import e3_scalar as S
from sim import fem_implicit as fi, mesh, xpbd
from sim.damage import DamageParams
from sim.damage_nb import ScalarDamageNB
from sim.fem_fast import FastBE
from sim.material import GOH_SKIN, fibre_dirs


def test_same_trajectory_as_the_reference_solver():
    X, T = mesh.trouser(12.0, 5.0, 4.0, h=0.7, band=1.5, seed=0)
    A = fibre_dirs(np.pi / 2, GOH_SKIN["gamma"], len(T))
    grip = np.abs(X[:, 1]) > 2.5 - 1e-9
    out, late = [], 0
    for new in (False, True):
        st = xpbd.make_state(X, T, A, 1.1e-9, grip)
        dmg = ScalarDamageNB(X, T, A, GOH_SKIN, DamageParams(Gf=5.0), psi_on=S.PSI_ON)
        sol = FastBE(st, GOH_SKIN, tol=1e-7) if new else fi.Implicit(st, GOH_SKIN, dmg, "be", tol=1e-7)
        for k in range(1, 101):
            tg = st.x.copy()
            tg[grip, 1] = X[grip, 1] * (1 + 0.45 * k / 100)
            it, ok = sol.step(dmg, 1 / 600, tg)
            late += 40 < k <= 80 and not ok                 # near rest (start; after the strip has torn through) both can stall
        out.append((st.x.copy(), dmg.alive.copy(), dmg.d_f.copy(), dmg.dissipated))
    a, b = out
    assert late == 0 and (~a[1]).any() and a[1].any()
    assert np.array_equal(a[1], b[1]) and np.abs(a[2] - b[2]).max() < 1e-5 and np.isclose(a[3], b[3], rtol=1e-6)
    live = np.unique(T[a[1]])                               # nodes of live elements
    assert np.abs(a[0] - b[0])[live].max() < 1e-5


def test_iterated_step_is_backward_euler_from_the_old_state():
    """iters > 1 (experiments/e8_interactive.py): after every step the residual, formed from the state before the step and the damage of
    the last solve, vanishes, and the step ends with settled damage or is counted in n_cap."""
    X, T = mesh.trouser(12.0, 5.0, 4.0, h=0.7, band=1.5, seed=0)
    A, dt = fibre_dirs(np.pi / 2, GOH_SKIN["gamma"], len(T)), 1 / 600
    grip = np.abs(X[:, 1]) > 2.5 - 1e-9
    st = xpbd.make_state(X, T, A, 1.1e-9, grip)
    dmg = ScalarDamageNB(X, T, A, GOH_SKIN, DamageParams(Gf=5.0), psi_on=S.PSI_ON)
    sol, seen = FastBE(st, GOH_SKIN), 0
    for k in range(1, 66):                                  # elements go at steps 45 to 64
        tg = st.x.copy()
        tg[grip, 1] = X[grip, 1] * (1 + 0.45 * k / 100)
        v0, cap, solves = st.v.copy(), st.n_cap, st.solves
        _, ok = sol.step(dmg, dt, tg, iters=30)
        f = xpbd._elastic(st, GOH_SKIN, *sol.fac)[1]         # dU/dx
        r = (st.mass[:, None] * (st.v - v0) / dt + f)[~grip]
        fe = np.zeros(1)                                    # force scale of the solver: summed over the elements before assembly
        for e in np.flatnonzero(sol.fac[2]):
            one = np.zeros(len(T), bool); one[e] = True
            fe += np.abs(xpbd._elastic(st, GOH_SKIN, *sol.fac[:2], one)[1]).sum()
        assert not ok or np.abs(r).max() < 1.1e-7 * fe[0] + 1.1e-10
        assert st.n_cap - cap == (st.solves - solves == 30 and np.abs(dmg.factors()[0] - sol.fac[0]).max() >= 1e-3)
        seen += st.solves - solves > 1
    assert seen and (~dmg.alive).any()

