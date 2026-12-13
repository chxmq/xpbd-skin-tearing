import json

import numpy as np
import scipy.linalg

from sim import fem_explicit as fem, mesh, xpbd
from sim.damage import DamageParams
from sim.damage_nb import DamageNB
from sim.material import GOH_SKIN as P, fibre_dirs
from sim.xpbd import _term

ARGS = (P["mu"], P["k1"], P["k2"], P["kappa"])
RHO = 1.1e-9
rng = np.random.default_rng(3)


def _block():
    X, T = mesh.rectangle(2.0, 1.0, 0.25, seed=1)
    A = fibre_dirs(0.4, P["gamma"], len(T))
    return X, T, A


def _state(fixed=None):
    X, T, A = _block()
    st = xpbd.make_state(X, T, A, RHO, np.zeros(len(X), bool) if fixed is None else fixed)
    return st


def _P(F, a, s):
    out, Pk = np.zeros((2, 2)), np.empty((2, 2))
    for k in range(3):
        _term(F, a, k, *ARGS, Pk)
        out += s[k] * Pk
    return out.ravel()


def test_tangent_fd():
    a = fibre_dirs(0.3, P["gamma"])[0]
    n_slack = 0
    for _ in range(60):
        F = np.eye(2) + 0.25 * rng.standard_normal((2, 2))
        if np.linalg.det(F) < 0.4:
            continue
        s = rng.uniform(0, 1, 3)
        H = fem.tangent(F, a, *s, *ARGS)
        fd = np.zeros((4, 4))
        for q in range(4):
            dF = np.zeros(4)
            dF[q] = 1e-6
            fd[:, q] = (_P(F + dF.reshape(2, 2), a, s) - _P(F - dF.reshape(2, 2), a, s)) / 2e-6
        assert np.allclose(H, fd, rtol=1e-6, atol=1e-6 * np.abs(fd).max())
        assert np.allclose(H, H.T)
        E = [P["kappa"] * (F ** 2).sum() + P["kappa"] / np.linalg.det(F) ** 2
             + (1 - 3 * P["kappa"]) * ((F @ a[i]) ** 2).sum() - 1 for i in range(2)]
        n_slack += min(E) < 0
        Hb = fem.tangent(F, a, *s, *ARGS, True)  # the stability bound dominates the tangent
        assert np.linalg.eigvalsh(Hb - H).min() > -1e-9 * np.abs(H).max()
        H2 = np.empty((4, 4))
        r = np.abs(np.linalg.eigvalsh(Hb)).max()
        assert r <= fem._radius_bound(Hb, H2) <= 4 ** 0.125 * r * (1 + 1e-12)
    assert n_slack > 0


def _factors(m, eroded=3):
    s_m, s_f, alive = np.ones(m), rng.uniform(0.0, 1.0, (m, 2)), np.ones(m, bool)
    alive[rng.choice(m, eroded, replace=False)] = False
    return s_m * alive, s_f * alive[:, None], alive


def test_forces_are_minus_energy_gradient():
    st = _state()
    s_m, s_f, alive = _factors(len(st.T))
    x = st.X * [1.2, 0.95] + 0.02 * rng.standard_normal(st.X.shape)
    f = np.empty_like(x)
    U, n_inv, _ = fem._forces(x, st.T, st.Dm_inv, st.area, st.A, s_m, s_f, alive, *ARGS, f, np.ones(len(st.T)), RHO)
    assert n_inv == 0
    st.x[:] = x
    U_ref, grad = xpbd._elastic(st, P, s_m, s_f, alive)
    assert np.isclose(U, U_ref, rtol=1e-12)
    assert np.allclose(f, -grad, rtol=1e-10, atol=1e-12 * np.abs(grad).max())
    for i, d in [(3, 0), (10, 1), (len(x) - 2, 0)]:  # finite differences of U
        xp, xm = x.copy(), x.copy()
        xp[i, d] += 1e-7
        xm[i, d] -= 1e-7
        g = np.empty_like(x)
        gam = np.ones(len(st.T))
        fd = (fem._forces(xp, st.T, st.Dm_inv, st.area, st.A, s_m, s_f, alive, *ARGS, g, gam, RHO)[0]
              - fem._forces(xm, st.T, st.Dm_inv, st.area, st.A, s_m, s_f, alive, *ARGS, g, gam, RHO)[0]) / 2e-7
        assert np.isclose(-fd, f[i, d], rtol=1e-5, atol=1e-6 * np.abs(f).max())


def test_momentum_and_energy_conserved():
    """Free body, no fixed DOFs, no damage: linear and angular momentum exact to round-off, energy drift small."""
    st = _state()
    c, s = np.cos(0.3), np.sin(0.3)
    st.x[:] = st.X @ np.array([[c, s], [-s, c]]) * [1.02, 0.99] + 5e-4 * rng.standard_normal(st.X.shape)
    st.v[:] = 2.0 * rng.standard_normal(st.X.shape) + 500.0 * st.x[:, ::-1] * [-1, 1]  # vibration plus a spin
    dmg = DamageNB(st.X, st.T, st.A, P, DamageParams())
    fem.prepare(st, RHO, P, dmg)
    mom = lambda: (st.mass @ st.v, float((st.mass * (st.x[:, 0] * st.v[:, 1] - st.x[:, 1] * st.v[:, 0])).sum()))  # noqa: E731
    p0, L0 = mom()
    E0 = sum(fem.energies(st, dmg))
    pscale = st.mass.sum() * np.abs(st.v).max()
    n = fem.advance(st, dmg, 400 * fem.SF * st.dt_crit_now, None)
    p1, L1 = mom()
    assert n > 300  # dt follows the current critical step
    assert np.abs(p1 - p0).max() < 1e-12 * pscale
    assert abs(L1 - L0) < 1e-12 * pscale * np.abs(st.x).max()
    assert abs(sum(fem.energies(st, dmg)) / E0 - 1) < 1e-2  # bounded O(dt^2) oscillation, no drift


def test_damage_coupling_matches_reference_loop():
    """_advance == velocity Verlet with damage frozen during each step + DamageNB.update after it, in Python."""
    X, T = mesh.trouser(10.0, 3.0, 3.0, h=0.4, band=1.0, seed=0)
    A = fibre_dirs(np.pi / 2, P["gamma"], len(T))
    top, bot = X[:, 1] > 1.5 - 1e-9, X[:, 1] < -1.5 + 1e-9
    pd = DamageParams(E0=0.2, c0=0.5, Gf=1.0)
    sts, dmgs = [], []
    for _ in range(2):
        st = xpbd.make_state(X, T, A, RHO, top | bot)
        st.x[:] = X * [1.0, 1.3]  # stretched beyond onset: damage starts at the first update
        dmg = DamageNB(X, T, A, P, pd)
        fem.prepare(st, RHO, P, dmg)
        sts.append(st)
        dmgs.append(dmg)
    dt = fem.SF * sts[0].dt_crit_now
    n = 30
    fem.advance(sts[0], dmgs[0], n * dt, None, dt_fixed=dt)
    st, dmg = sts[1], dmgs[1]
    free = ~st.fixed
    for _ in range(n):
        st.v += 0.5 * dt * st.acc * free
        st.x += dt * st.v * free
        st.acc[:] = fem.forces(st, dmg)[0] * st.minv  # damage frozen during the step
        st.v += 0.5 * dt * st.acc * free
        dmg.update(xpbd.element_F(st), st.area, dt)  # then updated from the end-of-step positions
        st.acc[:] = fem.forces(st, dmg)[0] * st.minv
    assert dmgs[0].on_f.any() and dmgs[0].d_f.max() > 0.1
    assert np.allclose(sts[0].x, st.x, rtol=0, atol=1e-12)
    assert np.allclose(dmgs[0].d_f, dmg.d_f, atol=1e-12)
    assert np.array_equal(dmgs[0].alive, dmg.alive)
    assert np.isclose(dmgs[0].dissipated, dmg.dissipated, rtol=1e-10)


def test_element_bound_is_below_global_critical_step():
    st = _state()
    st.x[:] = st.X * [1.25, 0.9] + 0.01 * rng.standard_normal(st.X.shape)
    dmg = DamageNB(st.X, st.T, st.A, P, DamageParams())
    fem.prepare(st, RHO, P, dmg)
    n = len(st.x)
    K = np.zeros((2 * n, 2 * n))
    F_all = xpbd.element_F(st)
    for e in range(len(st.T)):
        H = fem.tangent(F_all[e], st.A[e], 1.0, 1.0, 1.0, *ARGS)
        G = np.vstack([-st.Dm_inv[e, 0] - st.Dm_inv[e, 1], st.Dm_inv[e, 0], st.Dm_inv[e, 1]])
        B = np.zeros((4, 6))
        for a in range(3):
            for i in range(2):
                B[2 * i:2 * i + 2, 2 * a + i] = G[a]
        dofs = np.ravel([[2 * v, 2 * v + 1] for v in st.T[e]])
        K[np.ix_(dofs, dofs)] += st.area[e] * B.T @ H @ B
    w2 = scipy.linalg.eigh(K, np.diag(np.repeat(st.mass, 2)), eigvals_only=True)[-1]
    ratio = st.dt_crit_now / (2 / np.sqrt(w2))
    assert 0.4 < ratio <= 1.0


def test_e3_fem_jobs_write_where_the_stored_runs_are():
    """Every line of `e3_fem.py jobs` and `jobs 0.4`, passed to `one`, maps to its stored run at that time step."""
    from experiments import e3_fem
    for sf in (e3_fem.SF_RUN, 0.4):
        for line in e3_fem.jobs(sf):
            v, h, s, f = line.split()
            p = e3_fem.out_path(v, float(h), int(s), float(f))
            assert p.exists(), p
            assert json.loads(p.read_text())["sf"] == sf
