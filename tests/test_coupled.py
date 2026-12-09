"""Per-element coupled XPBD solve (xpbd.step(coupled=True), damage_nb.step_coupled(coupled=True))."""
import numpy as np

from sim import mesh
from sim.damage import DamageParams
from sim.damage_nb import DamageNB, step_coupled
from sim.material import GOH_SKIN as P, energy_parts, fibre_dirs
from sim.xpbd import element_F, make_state, step

rng = np.random.default_rng(5)


def _tri_state(rho):
    X = np.array([[0.0, 0.0], [1.0, 0.1], [0.2, 0.9]])
    return make_state(X, np.array([[0, 1, 2]]), fibre_dirs(0.3, P["gamma"], 1), rho, np.zeros(3, bool))


def test_block_step_is_gauss_newton_step_of_element_energy():
    """Gradient/energy consistency: from rest velocity, one coupled substep moves the nodes by the Gauss-Newton step
    -(M/dt^2 + sum_k a s_k grad psi_k grad psi_k^T / (2 psi_k))^-1 grad U_e of the element's incremental potential,
    everything built here from material.energy_parts (an independent code path)."""
    s_m, s_f, dt = np.ones(1), np.array([[0.8, 0.5]]), 1e-6
    n_checked = 0
    for trial in range(30):
        st = _tri_state(1.1e-9)
        st.x = st.X @ np.array([[1.25, 0.08], [0.03, 0.9]]).T + rng.normal(0, 0.02, (3, 2))
        x0 = st.x.copy()
        F = element_F(st)
        psi_m, psi_f, dpsi_m, dpsi_f, _, _ = energy_parts(F, st.A, P)
        psis, dps, ss = [psi_m[0], *psi_f[0]], [dpsi_m[0], *dpsi_f[0]], [s_m[0], *s_f[0]]
        if min(psis) < 1e-6:  # want all three constraints active
            continue
        grads = []
        for dp in dps:
            H = dp @ st.Dm_inv[0].T  # d psi / d Ds: columns are nodes 1, 2
            grads.append(np.concatenate([-H[:, 0] - H[:, 1], H[:, 0], H[:, 1]]))  # (x0, y0, x1, y1, x2, y2)
        grads = np.array(grads)
        a = st.area[0]
        gradU = a * sum(s * gk for s, gk in zip(ss, grads))
        Hgn = a * sum(s * np.outer(gk, gk) / (2 * p) for s, gk, p in zip(ss, grads, psis))
        M = np.repeat(st.mass, 2)
        dx_gn = -np.linalg.solve(np.diag(M / dt**2) + Hgn, gradU).reshape(3, 2)
        step(st, P, s_m, s_f, np.ones(1, bool), dt, 1, coupled=True)
        assert np.allclose(st.x - x0, dx_gn, rtol=1e-9, atol=1e-12 * np.abs(dx_gn).max())
        st2 = _tri_state(1.1e-9)
        st2.x = x0.copy()
        step(st2, P, s_m, s_f, np.ones(1, bool), dt, 1)
        assert np.abs(st2.x - x0 - dx_gn).max() > 1e-3 * np.abs(dx_gn).max()  # the scalar sweep is not this step
        n_checked += 1
    assert n_checked > 20


def _strip(langer_deg=30, seed=2):
    X, T = mesh.rectangle(4.0, 2.0, 0.5, seed=seed)
    left, right = np.flatnonzero(X[:, 0] < 1e-9), np.flatnonzero(X[:, 0] > 4.0 - 1e-9)
    return X, T, fibre_dirs(np.deg2rad(langer_deg), P["gamma"], len(T)), left, right


def _pull(coupled, s_m, s_f, omega=1.0, n_iter=1):
    X, T, A, left, right = _strip()
    fixed = np.zeros(len(X), bool)
    fixed[left] = fixed[right] = True
    st = make_state(X, T, A, 1.1e-9, fixed)
    for j in range(1, 21):
        tg = st.x.copy()
        tg[right, 0] = 4.0 * (1 + 0.3 * j / 20)
        step(st, P, s_m, s_f, np.ones(len(T), bool), 2e-5, 50, tg, omega=omega, n_iter=n_iter, coupled=coupled)
    return st


def test_one_active_constraint_is_the_scalar_update_bit_for_bit():
    m = len(_strip()[1])
    for s_m, s_f in ((np.ones(m), np.zeros((m, 2))),                          # matrix only
                     (np.zeros(m), np.tile([1.0, 0.0], (m, 1))),              # fibre 1 only
                     (np.zeros(m), np.tile([0.0, 0.6], (m, 1)))):             # fibre 2 only, damaged
        for n_iter in (1, 2):
            a, b = _pull(False, s_m, s_f, n_iter=n_iter), _pull(True, s_m, s_f, n_iter=n_iter)
            assert np.array_equal(a.x, b.x) and np.array_equal(a.v, b.v) and a.n_inverted == b.n_inverted == 0
    a, b = _pull(False, np.ones(m), np.full((m, 2), 0.7)), _pull(True, np.ones(m), np.full((m, 2), 0.7))
    assert np.abs(a.x - b.x).max() > 1e-6  # with all three active the two solvers differ


def test_default_path_unchanged():
    """xpbd.step with coupled off, pinned from the code before the option existed (9 Dec 2026)."""
    m = len(_strip()[1])
    s_f = np.full((m, 2), 0.7)
    s_f[::3, 1] = 0.0
    for (om, it), want in (((1.0, 1), ("0x1.0072bec88e0b6p+7", "0x1.e8d7c8a113d46p+8", "0x1.311863405e897p+16")),
                           ((0.5, 2), ("0x1.fef37b5cae3ddp+6", "0x1.e8aea231b1bc0p+8", "0x1.ef0b34829303cp+15"))):
        st = _pull(False, np.ones(m), s_f, om, it)
        got = (float(st.x.sum()), float((st.x ** 2).sum()), float(st.v.sum()))
        assert got == tuple(float.fromhex(v) for v in want)


def test_momentum_conservation_free_body():
    """Free, pre-stretched strip with large random velocities: linear momentum is conserved to round-off; angular
    momentum drifts at O(dt) (PBD: gradients at the moving positions), by the same amount as with the scalar solver."""
    X, T, A, _, _ = _strip(60, seed=4)
    m = len(T)
    s_m, s_f, alive = np.ones(m), np.full((m, 2), 0.8), np.ones(m, bool)
    drift = {}
    for coupled in (False, True):
        for n_sub in (200, 800):
            r = np.random.default_rng(0)
            st = make_state(X, T, A, 1.1e-9, np.zeros(len(X), bool))
            st.x = X @ np.array([[1.3, 0.1], [0.0, 0.85]]).T + r.normal(0, 0.01, X.shape)
            st.v = r.normal(0, 1e3, X.shape)
            st.v -= st.v.mean(0) - [500.0, -200.0]

            def Lz(s):
                c = s.mass @ s.x / s.mass.sum()
                return float(s.mass @ ((s.x[:, 0] - c[0]) * s.v[:, 1] - (s.x[:, 1] - c[1]) * s.v[:, 0]))
            p0, L0 = st.mass @ st.v, Lz(st)
            scale = float(st.mass @ np.hypot(*(st.x - st.mass @ st.x / st.mass.sum()).T) * np.hypot(*st.v.T).mean())
            step(st, P, s_m, s_f, alive, 2e-5, n_sub, coupled=coupled)
            assert st.n_inverted == 0
            assert np.allclose(st.mass @ st.v, p0, rtol=1e-8, atol=0)
            drift[coupled, n_sub] = abs(Lz(st) - L0) / scale
    for coupled in (False, True):
        assert drift[coupled, 800] < drift[coupled, 200] / 3  # first order in dt
    assert drift[True, 200] < 1.02 * drift[False, 200] and drift[True, 800] < 1.02 * drift[False, 800]


def test_rigid_translation_and_slow_pull():
    from sim.material import analytic_uniaxial
    X, T, A, left, right = _strip()
    m = len(T)
    s_m, s_f, alive = np.ones(m), np.ones((m, 2)), np.ones(m, bool)
    st = make_state(X, T, A, 1.1e-9, np.zeros(len(X), bool))
    st.v[:] = [3.0, -1.0]
    step(st, P, s_m, s_f, alive, 1e-3, 10, coupled=True)
    assert np.allclose(st.x, X + np.array([3.0, -1.0]) * 1e-3, atol=1e-12)
    # 90 deg strip, sliding grips, slow pull to 1.2 vs the closed form (as test_xpbd, coupled solver)
    X, T = mesh.rectangle(4.0, 2.0, 0.5, seed=0)
    left, right = np.flatnonzero(X[:, 0] < 1e-9), np.flatnonzero(X[:, 0] > 4.0 - 1e-9)
    fixed = np.zeros((len(X), 2), bool)
    fixed[left, 0] = fixed[right, 0] = True
    fixed[left[np.argmin(np.abs(X[left, 1]))], 1] = True
    st = make_state(X, T, fibre_dirs(np.pi / 2, P["gamma"], len(T)), 1.1e-9, fixed)
    m = len(T)
    s_m, s_f, alive = np.ones(m), np.ones((m, 2)), np.ones(m, bool)
    for j in range(1, 101):
        tg = st.x.copy()
        tg[right, 0] = 4.0 * (1 + 0.1 * (1 - np.cos(np.pi * j / 100)))
        step(st, P, s_m, s_f, alive, 1e-4, 1000, tg, coupled=True)
    from sim.xpbd import energies, reaction_force
    U, K = energies(st, P, s_m, s_f, alive)
    Pnom = reaction_force(st, P, s_m, s_f, alive, right)[0] / 2.0
    ref = analytic_uniaxial(1.2, P, np.pi / 2 - P["gamma"])[2]
    assert K < 0.01 * U and st.n_inverted == 0
    assert abs(Pnom / ref - 1) < 0.01, (Pnom, ref)


def test_step_coupled_block_equals_python_loop():
    X, T = mesh.rectangle(4.0, 2.0, 0.5, seed=1)
    A = fibre_dirs(1.2, P["gamma"], len(T))
    left, right = np.flatnonzero(X[:, 0] < 1e-9), np.flatnonzero(X[:, 0] > 4.0 - 1e-9)
    fixed = np.zeros(len(X), bool)
    fixed[left] = fixed[right] = True
    pd = DamageParams(E0=0.05, c0=0.25, Gf=0.2)
    sts = [make_state(X, T, A, 1.1e-9, fixed) for _ in range(3)]
    dms = [DamageNB(X, T, A, P, pd) for _ in range(3)]
    for j in range(1, 41):
        tg = sts[0].x.copy()
        tg[right, 0] = 4.0 * (1 + 0.4 * j / 40)
        step_coupled(sts[0], dms[0], 4e-6, 40, tg, coupled=True)
        step_coupled(sts[2], dms[2], 4e-6, 40, tg)
        for i in range(40):
            t2 = sts[1].x.copy()
            t2[right, 0] = sts[1].x[right, 0] + (tg[right, 0] - sts[1].x[right, 0]) / (40 - i)
            step(sts[1], P, *dms[1].factors(), 1e-7, 1, t2, coupled=True)
            dms[1].update(element_F(sts[1]), sts[1].area, 1e-7)
    assert np.allclose(sts[0].x, sts[1].x, atol=1e-9)
    assert np.array_equal(dms[0].alive, dms[1].alive) and dms[0].on_f.any() and (~dms[0].alive).any()
    assert np.isclose(dms[0].dissipated, dms[1].dissipated, rtol=1e-8)
    assert np.isclose(dms[0].eroded, dms[1].eroded, rtol=1e-8)
    assert np.abs(sts[0].x - sts[2].x).max() > 1e-6  # and it is not the scalar solver
