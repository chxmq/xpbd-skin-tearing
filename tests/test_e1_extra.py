"""Closed form, wave-delay estimator and boundary-reaction average stress used by experiments/e1_extra.py."""
import numpy as np
from scipy.optimize import brentq

from experiments.e1_extra import closed_form, delay
from sim import mesh, xpbd
from sim.material import GOH_SKIN as P, analytic_uniaxial, energy_parts, fibre_dirs


def test_closed_form_matches_energy_parts():
    for ang in (0, 30, 90):
        A = fibre_dirs(np.deg2rad(ang), P["gamma"], 1)
        for l1, l2 in ((1.0, 1.0), (1.2, 1.0), (1.3, 1.3), (1.5, 0.8), (0.9, 1.1)):
            for s_f in ((1.0, 1.0), (0.5, 1.0)):
                _, _, dm, df, _, _ = energy_parts(np.diag([l1, l2])[None], A, P)
                ref = dm[0] + np.einsum("f,fij->ij", s_f, df[0])
                assert np.allclose(closed_form(l1, l2, A[0], s_f), ref, rtol=1e-12, atol=1e-12)


def test_closed_form_uniaxial_root_matches_analytic_uniaxial():
    for ang, g in ((0, P["gamma"]), (90, np.pi / 2 - P["gamma"])):
        A = fibre_dirs(np.deg2rad(ang), P["gamma"], 1)[0]
        for lam in (1.1, 1.3, 1.5):
            l2 = brentq(lambda y: closed_form(lam, y, A)[1, 1], 0.5, 1.0)
            l2_ref, _, P11 = analytic_uniaxial(lam, P, g)
            assert abs(l2 - l2_ref) < 1e-9 and np.isclose(closed_form(lam, l2, A)[0, 0], P11, rtol=1e-9)


def test_delay_recovers_shift():
    t = np.arange(4000) * 1e-8
    pulse = lambda t0: np.where(np.abs(t - t0) < 5e-6, np.cos(np.pi * (t - t0) / 1e-5) ** 2, 0.0)
    assert abs(delay(pulse(8e-6), pulse(8e-6 + 1.2345e-5), 1e-8) - 1.2345e-5) < 1e-9


def test_boundary_reaction_average_stress_is_exact_for_homogeneous_F():
    X, T = mesh.rectangle(6.0, 3.0, 0.5, 0)
    A = fibre_dirs(0.0, P["gamma"], len(T))
    bnd = (X[:, 0] < 1e-9) | (X[:, 0] > 6 - 1e-9) | (np.abs(X[:, 1]) > 1.5 - 1e-9)
    st = xpbd.make_state(X, T, A, 1.1e-9, bnd)
    st.x[:] = X * [1.3, 1.0]
    m = len(T)
    s_f = np.ones((m, 2))
    s_f[:, 0] = 0.5
    R = xpbd._elastic(st, P, np.ones(m), s_f, np.ones(m, bool))[1]
    assert np.abs(R[~bnd]).max() < 1e-9 * np.abs(R).max()  # interior in equilibrium
    Pbar = R[bnd].T @ X[bnd] / st.area.sum()
    assert np.allclose(Pbar, closed_form(1.3, 1.0, A[0], (0.5, 1.0)), rtol=1e-9)
