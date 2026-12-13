import numpy as np

from sim import fem_explicit as fem, fem_implicit as fi, mesh, xpbd
from sim.damage import DamageParams
from sim.damage_nb import DamageNB
from sim.material import GOH_SKIN as P, fibre_dirs

RHO = 1.1e-9


def _state(fixed=None, seed=0):
    X, T = mesh.rectangle(2.0, 1.0, 0.25, seed=1)
    A = fibre_dirs(0.4, P["gamma"], len(T))
    st = xpbd.make_state(X, T, A, RHO, np.zeros(len(X), bool) if fixed is None else fixed)
    rng = np.random.default_rng(seed)
    st.x[:] = X * [1.1, 0.95] + 0.01 * rng.standard_normal(X.shape)
    st.v[:] = 50.0 * rng.standard_normal(X.shape)  # mm/s
    return st, DamageNB(st.X, st.T, st.A, P, DamageParams())


def _grips(X):
    fixed = np.zeros((len(X), 2), bool)
    fixed[X[:, 0] < 1e-9] = fixed[X[:, 0] > 2.0 - 1e-9] = True
    return fixed


def test_step_solves_discrete_equations():
    """After a step: w M (x - xhat) + dU/dx = 0 on the free DOFs, with damaged and eroded elements; a node of eroded
    elements only moves with constant velocity."""
    for scheme in fi.SCHEMES:
        st, dmg = _state(_grips(mesh.rectangle(2.0, 1.0, 0.25, seed=1)[0]))
        dmg.d_f[::3, 0] = 0.6
        corner = int(np.argmin(np.abs(st.X - [2.0, 1.0]).sum(1)))
        dmg.alive[np.flatnonzero((st.T == corner).any(1))] = False  # the corner node becomes an orphan
        st.fixed[corner] = False
        sol = fi.Implicit(st, P, dmg, scheme, tol=1e-10)
        dt = 3e-7
        x_n, v_n, a_n = st.x.copy(), st.v.copy(), st.acc.copy()
        it, ok = sol.step(dmg, dt, np.where(st.fixed, st.x * 1.002, st.x), update=False)
        assert ok
        w, xhat = (1 / dt ** 2, x_n + dt * v_n) if scheme == "be" else (4 / dt ** 2, x_n + dt * v_n + dt ** 2 / 4 * a_n)
        g = sol.qs.energy_grad(st.x, *dmg.factors())[1]
        r = (w * sol.m2 * (st.x - xhat).ravel() + g)[sol.free]
        assert np.abs(r).max() < 1e-8 * np.abs(g).sum()
        assert np.allclose(st.x[corner], x_n[corner] + dt * v_n[corner], rtol=0, atol=1e-12)
        assert np.allclose(st.v[corner], v_n[corner], rtol=0, atol=1e-6)


def test_free_vibration_energy_and_momentum():
    """Free body: linear momentum conserved by both schemes; backward Euler energy decreases at every step; the
    trapezoidal energy error is second order in dt."""
    drift = {}
    for scheme in fi.SCHEMES:
        for dt, n in ((2e-7, 20), (1e-7, 40)):
            st, dmg = _state()
            sol = fi.Implicit(st, P, dmg, scheme, tol=1e-9)
            p0 = (st.mass[:, None] * st.v).sum(0)
            E = [sum(fi.energies(st, dmg, sol))]
            for _ in range(n):
                assert sol.step(dmg, dt, st.x, update=False)[1]
                E.append(sum(fi.energies(st, dmg, sol)))
            E = np.array(E)
            pscale = (st.mass[:, None] * np.abs(st.v)).sum()
            assert np.abs((st.mass[:, None] * st.v).sum(0) - p0).max() < 1e-9 * pscale
            if scheme == "be":
                assert np.all(np.diff(E) < 0)
            drift[scheme, dt] = (E[-1] - E[0]) / E[0]
    assert drift["be", 2e-7] < -0.1  # strong numerical damping of the element-scale modes
    assert abs(drift["trap", 2e-7]) < 0.02
    assert 3.0 < drift["trap", 2e-7] / drift["trap", 1e-7] < 5.0


def test_matches_explicit_at_equal_step():
    """Grips pulled from rest to 1.3 over 4 us with damage switched on, 100 steps of 0.17 x the explicit critical step
    (same step and damage-update times in all three solvers): the trapezoidal rule follows the explicit solver to
    round-off level, backward Euler to its first-order error."""
    X = mesh.rectangle(2.0, 1.0, 0.25, seed=1)[0]
    runs, n = {}, 100
    for name in ("explicit",) + fi.SCHEMES:
        st, dmg = _state(_grips(X))
        st.x[:], st.v[:] = X, 0.0
        dmg.pd.E0, dmg.pd.c0, dmg.pd.Gf = 0.15, 0.3, 0.05
        tg = np.where(st.fixed, X * [1.3, 1.0], X)
        if name == "explicit":
            fem.prepare(st, RHO, P, dmg)
            fem.advance(st, dmg, 4e-6, tg, dt_fixed=4e-6 / n)
        else:
            sol = fi.Implicit(st, P, dmg, name, tol=1e-10)
            for k in range(n):
                sol.step(dmg, 4e-6 / n, X + (tg - X) * (k + 1) / n)
        runs[name] = (st.x.copy(), dmg.dissipated, int((~dmg.alive).sum()))
    xe, De, ne = runs["explicit"]
    du = np.abs(xe - X).max()
    assert De > 0 and ne > 0
    for scheme, tx, tD in (("trap", 1e-3, 5e-3), ("be", 2e-2, 5e-2)):
        x, D, ner = runs[scheme]
        assert np.abs(x - xe).max() < tx * du
        assert abs(D / De - 1) < tD and ner == ne


def test_energy_identity_with_moving_grips():
    """W_d (each scheme's discrete external work) - dU - dK: >= 0 for backward Euler, ~0 for the trapezoidal rule."""
    X = mesh.rectangle(2.0, 1.0, 0.25, seed=1)[0]
    out = {}
    for scheme in fi.SCHEMES:
        st, dmg = _state(_grips(X))
        st.v[:] = 0.0
        sol = fi.Implicit(st, P, dmg, scheme, tol=1e-10)
        E0 = sum(fi.energies(st, dmg, sol))
        x0, n = st.x.copy(), 40
        tg = np.where(st.fixed, x0 * [1.02, 1.0], x0)
        for k in range(n):
            sol.step(dmg, 1e-7, x0 + (tg - x0) * 0.5 * (1 - np.cos(np.pi * (k + 1) / n)), update=False)
        out[scheme] = (st.Wd - (sum(fi.energies(st, dmg, sol)) - E0)) / abs(st.Wd)
    assert out["be"] > 0
    assert abs(out["trap"]) < 0.02 * out["be"]


def test_analytic_hessian_matches_qs_finite_differences():
    """Element Hessians from the analytic tangent equal QS.hessian (finite differences of the gradient), with damaged
    and eroded elements, exact and PSD-projected."""
    st, dmg = _state()
    dmg.d_f[::4, 1] = 0.4
    dmg.alive[::7] = False
    sol = fi.Implicit(st, P, dmg)
    st.x[:] = st.X * [1.15, 1.05] + 0.01 * np.random.default_rng(1).standard_normal(st.X.shape)
    fac = dmg.factors()
    for project in (False, True):
        Ka, Kf = sol.hessian(st.x, *fac, project=project), sol.qs.hessian(st.x, *fac, project=project)
        assert abs(Ka - Kf).max() < 1e-6 * abs(Kf).max()
