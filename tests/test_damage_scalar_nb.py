"""Numba scalar crack band (sim.damage_nb.ScalarDamageNB) against the NumPy reference (sim.damage_scalar.ScalarDamage),
alone and inside the two dynamic solvers (XPBD step_coupled, explicit FEM advance)."""
import numpy as np
import pytest

from experiments import e3_scalar as S
from sim import fem_explicit as fem
from sim import mesh, xpbd
from sim.damage import DamageParams
from sim.damage_nb import ScalarDamageNB, step_coupled
from sim.damage_scalar import ScalarDamage
from sim.material import GOH_SKIN, fibre_dirs

X, T = mesh.rectangle(4.0, 2.0, 0.5, seed=1)
m = len(T)
AREA = xpbd.make_state(X, T, fibre_dirs(0, 0, m), 1.0, np.zeros(len(X), bool)).area
A = fibre_dirs(1.2, GOH_SKIN["gamma"], m)
NH = dict(GOH_SKIN, mu=0.2, k1=0.0)
CASES = {"nh": (NH, 0.025, 0.02), "nh_oversized": (NH, 0.002, 0.02), "goh": (GOH_SKIN, 1.0, 0.05)}


@pytest.mark.parametrize("name", list(CASES))
def test_update_matches_numpy_reference(name):
    p, Gf, psi_on = CASES[name]
    rng = np.random.default_rng(len(name))
    zone = rng.random(m) < 0.8
    ref = ScalarDamage(X, T, A, p, DamageParams(Gf=Gf), zone=zone, psi_on=psi_on)
    nb = ScalarDamageNB(X, T, A, p, DamageParams(Gf=Gf), zone=zone, psi_on=psi_on)
    F = np.repeat(np.eye(2)[None], m, 0)
    for _ in range(80):  # noisy, mostly increasing stretch
        F = F + rng.normal(0, 0.01, (m, 2, 2)) + np.diag([0.012, -0.004])
        assert nb.update(F, AREA) == ref.update(F, AREA)
        for a in ("alive", "on_f", "oversized"):
            assert np.array_equal(getattr(nb, a), getattr(ref, a)), a
        for a in ("d_f", "h", "D_f", "Y0", "s_on", "Es", "kappa", "tau_u"):
            assert np.allclose(getattr(nb, a), getattr(ref, a), rtol=1e-10, atol=1e-12, equal_nan=True), a
        assert np.isclose(nb.dissipated, ref.dissipated, rtol=1e-10, atol=1e-12)
        assert np.isclose(nb.eroded, ref.eroded, rtol=1e-10, atol=1e-12)
    for a, b in zip(nb.factors(), ref.factors()):
        assert np.allclose(a, b, atol=1e-12)
    assert ref.on_f.any() and (~ref.alive).any() and ref.dissipated > 0  # the sequence exercised it
    assert ref.oversized.any() == (name == "nh_oversized")


def _pd_psi(p):
    return DamageParams(Gf=0.01), 0.05 * p["mu"]


def test_xpbd_coupled_step_equals_python_loop():
    left, right = np.flatnonzero(X[:, 0] < 1e-9), np.flatnonzero(X[:, 0] > 4.0 - 1e-9)
    fixed = np.zeros(len(X), bool)
    fixed[left] = fixed[right] = True
    pd, psi_on = _pd_psi(NH)
    sts = [xpbd.make_state(X, T, A, 1.1e-9, fixed) for _ in range(2)]
    dms = [ScalarDamageNB(X, T, A, NH, pd, psi_on=psi_on), ScalarDamage(X, T, A, NH, pd, psi_on=psi_on)]
    for j in range(1, 41):
        tg = sts[0].x.copy()
        tg[right, 0] = 4.0 * (1 + 0.6 * j / 40)
        step_coupled(sts[0], dms[0], 4e-6, 40, tg)
        for i in range(40):  # the same through the Python API and the NumPy model
            t2 = sts[1].x.copy()
            t2[right, 0] = sts[1].x[right, 0] + (tg[right, 0] - sts[1].x[right, 0]) / (40 - i)
            xpbd.step(sts[1], NH, *dms[1].factors(), 1e-7, 1, t2)
            dms[1].update(xpbd.element_F(sts[1]), sts[1].area)
    assert dms[0].on_f.any() and (~dms[0].alive).any()
    assert np.allclose(sts[0].x, sts[1].x, atol=1e-9)
    assert np.array_equal(dms[0].alive, dms[1].alive)
    assert np.allclose(dms[0].d_f, dms[1].d_f, atol=1e-9)
    assert np.isclose(dms[0].dissipated, dms[1].dissipated, rtol=1e-8)


def test_fem_advance_equals_python_loop_and_closes_energy():
    Xt, Tt = mesh.trouser(10.0, 3.0, 3.0, h=0.4, band=1.0, seed=0)
    At = fibre_dirs(np.pi / 2, NH["gamma"], len(Tt))
    top, bot = Xt[:, 1] > 1.5 - 1e-9, Xt[:, 1] < -1.5 + 1e-9
    pd, psi_on = _pd_psi(NH)
    sts, dms = [], [ScalarDamageNB(Xt, Tt, At, NH, pd, psi_on=psi_on), ScalarDamage(Xt, Tt, At, NH, pd, psi_on=psi_on)]
    for dmg in dms:
        st = xpbd.make_state(Xt, Tt, At, 1.1e-9, top | bot)
        st.x[:] = Xt * [1.0, 1.3]  # stretched beyond onset: damage starts at the first update
        fem.prepare(st, 1.1e-9, NH, dmg)
        sts.append(st)
    dt = fem.SF * sts[0].dt_crit_now
    U0 = fem.forces(sts[0], dms[0])[1]
    n = 40
    fem.advance(sts[0], dms[0], n * dt, None, dt_fixed=dt)
    st, dmg = sts[1], dms[1]
    free = ~st.fixed
    for _ in range(n):
        st.v += 0.5 * dt * st.acc * free
        st.x += dt * st.v * free
        st.acc[:] = fem.forces(st, dmg)[0] * st.minv
        st.v += 0.5 * dt * st.acc * free
        dmg.update(xpbd.element_F(st), st.area)
        st.acc[:] = fem.forces(st, dmg)[0] * st.minv
    assert dms[0].on_f.any() and dms[0].d_f.max() > 0.1
    assert np.allclose(sts[0].x, st.x, rtol=0, atol=1e-10)
    assert np.allclose(dms[0].d_f, dmg.d_f, atol=1e-10)
    assert np.array_equal(dms[0].alive, dmg.alive)
    assert np.isclose(dms[0].dissipated, dmg.dissipated, rtol=1e-9)
    U, K = fem.energies(sts[0], dms[0])  # clamps held: U0 = U + K + dissipated + eroded up to the integrator error
    assert abs(U0 - U - K - dms[0].dissipated - dms[0].eroded) < 0.01 * U0


def test_e3_scalar_constants_unchanged():
    """The dynamic scalar runs use the material and onset of the quasi-static ones (experiments/e3_scalar.py)."""
    assert S.NH["k1"] == 0.0 and S.H_CRIT == pytest.approx(0.808, abs=1e-3)
