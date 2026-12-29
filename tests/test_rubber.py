"""Mooney term of the rubber law (sim.material.rubber) in every solver: gradient, simple tension, energy of the two damage
codes, and the tangent of the explicit solver."""
import numpy as np

from experiments import e7_rubber as R
from sim import fem_explicit as fem, mesh, xpbd
from sim.damage import DamageParams
from sim.damage_nb import ScalarDamageNB
from sim.damage_scalar import ScalarDamage
from sim.material import energy_parts, fibre_dirs, rubber

C1, C2 = 0.12, 0.09
P = rubber(C1, C2)
RNG = np.random.default_rng(0)
F = np.eye(2) * 1.4 + RNG.normal(0, 0.25, (40, 2, 2))
F = F[np.linalg.det(F) > 0.4]
A = fibre_dirs(0.0, 0.0, len(F))


def psi(F):
    C = np.einsum("eki,ekj->eij", F, F)
    tr, det = np.einsum("eii->e", C), np.linalg.det(C)
    return C1 * (tr + 1 / det - 3) + C2 * (tr / det + det - 3)       # I2 = l1^2 l2^2 + (l1^2 + l2^2) l3^2, l3^2 = 1 / det


def test_energy_and_gradient_numpy_and_numba():
    pm, pf, dm, df, _, _ = energy_parts(F, A, P)
    assert np.allclose(pm, psi(F)) and np.abs(pf).max() == 0 and np.abs(df).max() == 0
    for i in range(2):
        for j in range(2):
            d = np.zeros((2, 2)); d[i, j] = 1e-6
            assert np.allclose(dm[:, i, j], (psi(F + d) - psi(F - d)) / 2e-6, atol=1e-7)
    out = np.empty((2, 2))
    for e in range(len(F)):
        s, _ = xpbd._term(F[e], A[e], 0, P["mu"], P["k1"], P["k2"], P["kappa"], out)
        assert np.isclose(s, pm[e], rtol=1e-12) and np.allclose(out, dm[e], rtol=1e-11, atol=1e-13)


def test_simple_tension():
    lam = 2.1
    w, s = R.simple_tension(lam, C1, C2)
    pm, _, dm, *_ = energy_parts(np.array([[[lam, 0], [0, lam ** -0.5]]]), A[:1], P)
    assert np.isclose(pm[0], w) and np.isclose(dm[0, 0, 0], s) and abs(dm[0, 1, 1]) < 1e-12


def test_tangent_of_the_explicit_solver():
    for e in range(8):
        H = fem.tangent(F[e], A[e], 0.7, 0.7, 0.7, P["mu"], P["k1"], P["k2"], P["kappa"])
        for q in range(4):
            d = np.zeros(4); d[q] = 1e-6; d = d.reshape(1, 2, 2)
            g = (energy_parts(F[e:e + 1] + d, A[:1], P)[2] - energy_parts(F[e:e + 1] - d, A[:1], P)[2]) / 2e-6
            assert np.allclose(H[:, q], 0.7 * g.ravel(), rtol=1e-6, atol=1e-7)


def test_both_damage_codes_agree():
    X, T = mesh.rectangle(4.0, 2.0, 0.5, seed=1)
    a = fibre_dirs(0.0, 0.0, len(T))
    ar = xpbd.make_state(X, T, a, 1.0, np.zeros(len(X), bool)).area
    kw = dict(psi_on=0.3)
    one, two = ScalarDamage(X, T, a, P, DamageParams(Gf=0.5), **kw), ScalarDamageNB(X, T, a, P, DamageParams(Gf=0.5), **kw)
    G = np.repeat(np.eye(2)[None], len(T), 0)
    for _ in range(400):
        G = G + RNG.normal(0, 0.01, G.shape) + np.diag([0.02, -0.004])
        assert one.update(G, ar) == two.update(G, ar)
    assert np.allclose(one.d_f, two.d_f, atol=1e-10) and np.isclose(one.dissipated, two.dissipated) and (~one.alive).any()
