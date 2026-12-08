import numpy as np

from sim import mesh
from sim.material import GOH_SKIN as P, energy_parts, fibre_dirs
from sim.xpbd import (_constraint, _term, element_F, energies, make_state, reaction_force, step)

ARGS = (P["mu"], P["k1"], P["k2"], P["kappa"])
rng = np.random.default_rng(1)


def random_F(n, scale):
    F = np.eye(2) + scale * rng.standard_normal((n, 2, 2))
    return F[np.linalg.det(F) > 0.3]


def test_term_matches_energy_parts():
    F = np.concatenate([random_F(200, 0.05), random_F(200, 0.3), [np.diag([8.0, 0.3])]])  # last: exp cap
    A = fibre_dirs(rng.uniform(0, np.pi), P["gamma"], len(F))
    psi_m, psi_f, dpsi_m, dpsi_f, _, E = energy_parts(F, A, P)
    assert (E > 0).any() and (E <= 0).any()  # both fibre states covered
    Pk = np.empty((2, 2))
    for e in range(len(F)):
        for k, (psi, dpsi) in enumerate([(psi_m[e], dpsi_m[e]), (psi_f[e, 0], dpsi_f[e, 0]),
                                         (psi_f[e, 1], dpsi_f[e, 1])]):
            p, _ = _term(F[e], A[e], k, *ARGS, Pk)
            assert np.isclose(p, psi, rtol=1e-12, atol=1e-14)
            assert np.allclose(Pk, dpsi, rtol=1e-10, atol=1e-12)


def _tri():
    X = np.array([[0.0, 0.0], [1.0, 0.1], [0.2, 0.9]])
    Dm = np.stack([X[1] - X[0], X[2] - X[0]], axis=1)
    return X, np.linalg.inv(Dm), 0.5 * np.linalg.det(Dm)


TRI = np.array([[0, 1, 2]])


def _C(x, D, a, k):
    F, Pk, g = np.empty((2, 2)), np.empty((2, 2)), np.zeros((3, 2))
    C, J = _constraint(x, TRI, D[None], a[None], 0, k, *ARGS, F, Pk, g)
    return C, g


def test_constraint_gradient_fd():
    X, D, _ = _tri()
    a = fibre_dirs(0.3, P["gamma"])[0]
    n_checked = 0
    for trial in range(20):
        x = X + rng.normal(0, 0.15 if trial % 2 else 0.03, X.shape)
        for k in range(3):
            C, g = _C(x, D, a, k)
            if C == 0.0:
                continue
            n_checked += 1
            h = 1e-6
            fd = np.zeros((3, 2))
            for i in range(3):
                for d in range(2):
                    xp, xm = x.copy(), x.copy()
                    xp[i, d] += h
                    xm[i, d] -= h
                    fd[i, d] = (_C(xp, D, a, k)[0] - _C(xm, D, a, k)[0]) / (2 * h)
            assert np.allclose(g, fd, rtol=1e-5, atol=1e-6 * np.abs(fd).max())
    assert n_checked > 30


def test_zero_at_rest_and_under_rotation():
    X, D, _ = _tri()
    a = fibre_dirs(0.7, P["gamma"])[0]
    c, s = np.cos(0.8), np.sin(0.8)
    for x in (X, X @ np.array([[c, s], [-s, c]]) + 3.0):
        for k in range(3):
            assert _C(x, D, a, k)[0] == 0.0


def test_constraint_energy_equals_material():
    X, D, area = _tri()
    a = fibre_dirs(0.2, P["gamma"])
    s_m, s_f = 0.7, np.array([0.4, 0.9])
    for _ in range(20):
        x = X + rng.normal(0, 0.1, X.shape)
        psi_m, psi_f, *_ = energy_parts(element_F_single(x, D), a, P)
        U = area * (s_m * psi_m[0] + s_f @ psi_f[0])
        alpha = 1.0 / (area * np.array([s_m, *s_f]))
        Ux = sum(0.5 * _C(x, D, a[0], k)[0] ** 2 / alpha[k] for k in range(3))
        assert np.isclose(Ux, U, rtol=1e-10, atol=1e-16)


def element_F_single(x, D):
    return (np.stack([x[1] - x[0], x[2] - x[0]], axis=1) @ D)[None]


def _strip():
    X, T = mesh.rectangle(4.0, 2.0, 1.0, seed=3)
    A = fibre_dirs(np.deg2rad(30), P["gamma"], len(T))
    m = len(T)
    return X, T, A, np.full(m, 0.8), np.full((m, 2), 0.6), np.ones(m, bool)


def test_reaction_is_energy_gradient():
    X, T, A, s_m, s_f, alive = _strip()
    alive[3] = False
    st = make_state(X, T, A, 1.1e-9, np.zeros(len(X), bool))
    st.x = X @ np.array([[1.3, 0.05], [0.1, 0.85]]) + rng.normal(0, 0.02, X.shape)
    nodes = np.flatnonzero(X[:, 0] > 3.9)
    R = reaction_force(st, P, s_m, s_f, alive, nodes)
    fd = np.zeros(2)
    x0 = st.x.copy()
    for d in range(2):
        for sgn in (1, -1):
            st.x = x0.copy()
            st.x[nodes, d] += sgn * 1e-7
            fd[d] += sgn * energies(st, P, s_m, s_f, alive)[0] / 2e-7
    assert np.allclose(R, fd, rtol=1e-5)


def test_rest_and_rigid_translation_preserved():
    X, T, A, s_m, s_f, alive = _strip()
    for seed, beta in ((None, 0.0), (0, 1e-6)):  # also the shuffled order and damping paths
        st = make_state(X, T, A, 1.1e-9, np.zeros(len(X), bool), shuffle_seed=seed)
        st.v[:] = [3.0, -1.0]
        step(st, P, s_m, s_f, alive, 1e-3, 10, beta=beta)
        assert np.allclose(st.x, X + np.array([3.0, -1.0]) * 1e-3, atol=1e-12)
        assert st.n_inverted == 0


def test_slow_pull_matches_uniaxial_closed_form():
    # 90 deg strip, sliding grips, slow cosine-eased pull to stretch 1.2 vs Eqs. (10)-(11)
    from sim.material import analytic_uniaxial
    X, T = mesh.rectangle(4.0, 2.0, 0.5, seed=0)
    left, right = np.flatnonzero(X[:, 0] < 1e-9), np.flatnonzero(X[:, 0] > 4.0 - 1e-9)
    fixed = np.zeros((len(X), 2), bool)
    fixed[left, 0] = fixed[right, 0] = True
    fixed[left[np.argmin(np.abs(X[left, 1]))], 1] = True
    st = make_state(X, T, fibre_dirs(np.pi / 2, P["gamma"], len(T)), 1.1e-9, fixed)
    m = len(T)
    s_m, s_f, alive = np.ones(m), np.ones((m, 2)), np.ones(m, bool)
    n = 100
    for j in range(1, n + 1):
        tg = st.x.copy()
        tg[right, 0] = 4.0 * (1 + 0.1 * (1 - np.cos(np.pi * j / n)))
        step(st, P, s_m, s_f, alive, 1e-2 / n, 1000, tg)  # dt_sub = 1e-7 s
    U, K = energies(st, P, s_m, s_f, alive)
    Pnom = reaction_force(st, P, s_m, s_f, alive, right)[0] / 2.0
    ref = analytic_uniaxial(1.2, P, np.pi / 2 - P["gamma"])[2]
    assert K < 0.01 * U and st.n_inverted == 0
    assert abs(Pnom / ref - 1) < 0.01, (Pnom, ref)
