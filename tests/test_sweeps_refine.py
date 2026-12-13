"""Options n_iter (Gauss-Seidel sweeps per XPBD substep in damage_nb.step_coupled) and refine (step halving after a
failed Newton solve in fem_implicit.Implicit)."""
import numpy as np
import pytest

from sim import fem_implicit as fi, mesh
from sim.damage import DamageParams
from sim.damage_nb import DamageNB, step_coupled
from sim.material import GOH_SKIN as P, fibre_dirs
from sim.xpbd import element_F, make_state, step

X, T = mesh.rectangle(4.0, 2.0, 0.5, seed=1)
A = fibre_dirs(1.2, P["gamma"], len(T))
LEFT, RIGHT = np.flatnonzero(X[:, 0] < 1e-9), np.flatnonzero(X[:, 0] > 4.0 - 1e-9)
FIXED = np.zeros(len(X), bool)
FIXED[LEFT] = FIXED[RIGHT] = True


def _pull_coupled(n_iter=None, j_end=40):
    st = make_state(X, T, A, 1.1e-9, FIXED)
    dmg = DamageNB(X, T, A, P, DamageParams(E0=0.05, c0=0.25, Gf=0.2))
    for j in range(1, j_end + 1):
        tg = st.x.copy()
        tg[RIGHT, 0] = 4.0 * (1 + 0.4 * j / 40)
        if n_iter is None:
            step_coupled(st, dmg, 4e-6, 40, tg)
        else:
            step_coupled(st, dmg, 4e-6, 40, tg, n_iter=n_iter)
    return st, dmg


def test_step_coupled_sweeps_equal_python_loop():
    """n_iter = 2 in the compiled coupled step equals xpbd.step(n_iter=2) + DamageNB.update per substep; n_iter = 1 is
    the default bit for bit; n_iter = 2 is a different solve."""
    sa, da = _pull_coupled(2)
    sb = make_state(X, T, A, 1.1e-9, FIXED)
    db = DamageNB(X, T, A, P, DamageParams(E0=0.05, c0=0.25, Gf=0.2))
    for j in range(1, 41):
        tg = 4.0 * (1 + 0.4 * j / 40)
        for i in range(40):
            t2 = sb.x.copy()
            t2[RIGHT, 0] = sb.x[RIGHT, 0] + (tg - sb.x[RIGHT, 0]) / (40 - i)
            step(sb, P, *db.factors(), 1e-7, 1, t2, n_iter=2)
            db.update(element_F(sb), sb.area, 1e-7)
    assert np.allclose(sa.x, sb.x, atol=1e-9)
    assert np.array_equal(da.alive, db.alive) and da.on_f.any() and (~da.alive).any()
    assert np.isclose(da.dissipated, db.dissipated, rtol=1e-8) and np.isclose(da.eroded, db.eroded, rtol=1e-8)
    s1, d1 = _pull_coupled(1)
    s0, d0 = _pull_coupled(None)
    assert np.array_equal(s1.x, s0.x) and np.array_equal(s1.v, s0.v) and np.array_equal(d1.d_f, d0.d_f)
    assert np.abs(sa.x - s0.x).max() > 1e-6


def _implicit(scheme, refine=0):
    st = make_state(X, T, A, 1.1e-9, FIXED)
    dmg = DamageNB(X, T, A, P, DamageParams(E0=0.05, c0=0.25, Gf=0.2))
    st.x[:] = X * [1.1, 1.0]
    return st, dmg, fi.Implicit(st, P, dmg, scheme, tol=1e-10, refine=refine)


def _fail_first(sol):
    """Report the next Newton solve as failed (its iterate is discarded by the refinement)."""
    orig, calls = sol.minimise, []

    def wrapped(*a):
        r = orig(*a)
        if not calls:
            calls.append(1)
            return r[0], r[1], False, 1.0, r[4]
        return r
    sol.minimise = wrapped


@pytest.mark.parametrize("scheme", fi.SCHEMES)
def test_refined_step_equals_two_half_steps(scheme):
    """A step whose solve fails is replaced by two half steps with damage frozen and one damage update at the end:
    the same state as two half-step calls (the first without update); without failures refine changes nothing."""
    dt, k_end = 2e-7, 30
    tg = lambda k: np.where(FIXED[:, None], X * [1.1 + 0.3 * k / k_end, 1.0], 0.0)  # noqa: E731
    sa, da, ra = _implicit(scheme, refine=2)
    sb, db, rb = _implicit(scheme)
    sc, dc, rc = _implicit(scheme)
    for k in range(1, k_end + 1):
        if k == k_end // 2:
            _fail_first(ra)
            ra.step(da, dt, tg(k))
            rb.step(db, 0.5 * dt, 0.5 * (sb.x + tg(k)), update=False)
            rb.step(db, 0.5 * dt, tg(k))
        else:
            ra.step(da, dt, tg(k))
            rb.step(db, dt, tg(k))
        rc.step(dc, dt, tg(k))
    for a, b in ((sa.x, sb.x), (sa.v, sb.v), (da.d_f, db.d_f), (sa.acc, sb.acc)):
        assert np.array_equal(a, b)
    assert sa.Wd == sb.Wd and da.dissipated == db.dissipated and da.on_f.any()
    assert sa.n_refined == 1 and sa.n_fail == 0 and sa.steps == k_end and sa.refine_log[0][2]
    assert abs(sa.t - k_end * dt) < 1e-18
    sd, dd, rd = _implicit(scheme, refine=2)  # no failure: identical to refine = 0
    for k in range(1, k_end + 1):
        rd.step(dd, dt, tg(k))
    assert sd.n_refined == 0 and np.array_equal(sd.x, sc.x) and np.array_equal(sd.v, sc.v) and sd.Wd == sc.Wd


def test_step_failing_at_depth_counted_once():
    """When the parts at the maximum depth still fail, the step counts once in n_fail, with their residual."""
    st, dmg, sol = _implicit("be", refine=1)
    sol.maxit = 0  # no iteration: every solve that does not start converged fails
    it, ok = sol.step(dmg, 2e-7, np.where(FIXED[:, None], X * [1.2, 1.0], st.x))
    assert not ok and st.n_fail == 1 and st.n_refined == 1 and len(st.fail_log) == 1 and not st.refine_log[0][2]
    assert st.fail_log[0][1] > sol.tol and st.steps == 1
