import numpy as np
from scipy.optimize import brentq
from sim.material import GOH_SKIN, energy_parts, fibre_dirs, analytic_uniaxial, analytic_E1

P = GOH_SKIN


def total(F, A):
    pm, pf, dm, df, J, E = energy_parts(F, A, P)
    return pm + pf.sum(1), dm + df.sum(1)


def test_gradient_fd():
    rng = np.random.default_rng(0)
    F = np.eye(2) + 0.3 * rng.standard_normal((50, 2, 2))
    F[np.linalg.det(F) < 0.3] = np.eye(2) * 1.2
    A = np.concatenate([fibre_dirs(a, P["gamma"], 1) for a in rng.uniform(0, np.pi, 50)])
    psi, dpsi = total(F, A)
    h = 1e-6
    for i in range(2):
        for j in range(2):
            Fp, Fm = F.copy(), F.copy()
            Fp[:, i, j] += h
            Fm[:, i, j] -= h
            fd = (total(Fp, A)[0] - total(Fm, A)[0]) / (2 * h)
            assert np.allclose(fd, dpsi[:, i, j], rtol=1e-5, atol=1e-6)


def test_rest_state_is_stress_free():
    A = fibre_dirs(0.3, P["gamma"], 1)
    psi, dpsi = total(np.eye(2)[None], A)
    assert abs(psi[0]) < 1e-14 and np.abs(dpsi).max() < 1e-12


def _uniaxial_from_energy(l1, langer):
    """Lateral stress-free condition dpsi/dF22 = 0 with F = diag(l1, l2); nominal P11 = dpsi/dF11.
    (Root-finding on the gradient: minimising psi directly is only sqrt(eps)-accurate at tiny strain.)"""
    A = fibre_dirs(langer, P["gamma"], 1)
    g = lambda l2: total(np.array([[[l1, 0.0], [0.0, l2]]]), A)[1][0, 1, 1]
    grid = np.linspace(0.3, 1.0 + 1e-9, 1401)
    v = np.array([g(x) for x in grid])
    i = np.nonzero(np.sign(v[:-1]) != np.sign(v[1:]))[0][-1]  # physical (largest) root
    l2 = brentq(g, grid[i], grid[i + 1], xtol=1e-15)
    return l2, total(np.array([[[l1, 0.0], [0.0, l2]]]), A)[1][0, 0, 0]


def test_matches_closed_form_eqs_10_11():
    """energy_parts vs the closed-form uniaxial solution printed in arXiv:1203.4733."""
    for langer, g in [(0.0, P["gamma"]), (np.pi / 2, np.pi / 2 - P["gamma"])]:
        for l1 in [1.05, 1.2, 1.35, 1.5]:
            l2, Pn = _uniaxial_from_energy(l1, langer)
            l2a, _, Pa = analytic_uniaxial(l1, P, g)
            assert abs(l2 - l2a) < 1e-5
            assert abs(Pn - Pa) <= 1e-4 * max(1.0, abs(Pa))


def test_small_strain_modulus_eq_16():
    for langer, g in [(0.0, P["gamma"]), (np.pi / 2, np.pi / 2 - P["gamma"])]:
        e = 1e-5
        _, Pn = _uniaxial_from_energy(1 + e, langer)
        assert abs(Pn / e - analytic_E1(P, g)) < 1e-3 * analytic_E1(P, g)
