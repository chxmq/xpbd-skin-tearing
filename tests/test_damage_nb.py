import numpy as np
import pytest

from sim import mesh
from sim.damage import Damage, DamageParams
from sim.damage_nb import DamageNB, step_coupled
from sim.material import GOH_SKIN as P, fibre_dirs
from sim.xpbd import element_F, make_state, step

X, T = mesh.rectangle(4.0, 2.0, 0.5, seed=1)
m = len(T)
AREA = make_state(X, T, fibre_dirs(0, 0, len(T)), 1.0, np.zeros(len(X), bool)).area
A = fibre_dirs(1.2, P["gamma"], m)
CASES = {"cb": dict(), "cb_brittle": dict(Gf=0.2), "oversized": dict(Gf=0.05), "local": dict(),
         "naive": dict(instant=True), "fixed_Es": dict(regularise=False, es_local=0.05),
         "fibre_only": dict(c0=np.inf), "levine": dict(instant=True, c0=np.inf),
         "dd_capped": dict(dd_max=0.1), "naive_capped": dict(instant=True, dd_max=0.3),
         "band": dict(band=1.51), "local_band": dict(band=1.51),
         # R1 (budget), R2 (tau_c; dt = 1e-6 per update -> cap 0.05) and both; R1 is ignored by instant variants
         "r1": dict(budget=True), "r1_brittle": dict(Gf=0.2, budget=True), "r1_oversized": dict(Gf=0.05, budget=True),
         "r1_eps": dict(budget=True, eps_b=0.1), "r2": dict(tau_c=2e-5), "r1r2": dict(budget=True, tau_c=2e-5),
         "r1_naive": dict(instant=True, budget=True)}
DT = 1e-6


@pytest.mark.parametrize("name", list(CASES))
def test_update_matches_numpy_reference(name):
    rng = np.random.default_rng(len(name))
    pd = DamageParams(**{**dict(E0=0.05, c0=0.25, Gf=1.0), **CASES[name]})
    zone = rng.random(m) < 0.8
    e0s = rng.uniform(0.7, 1.3, m) if name == "levine" else None
    ref = Damage(X, T, A, P, pd, zone=zone, e0_scale=e0s)
    nb = DamageNB(X, T, A, P, pd, zone=zone, e0_scale=e0s, h_ref=0.4 if name.startswith("local") else 0.0)
    F = np.repeat(np.eye(2)[None], m, 0)
    for k in range(60):  # noisy, mostly increasing stretch, element by element
        F = F + rng.normal(0, 0.01, (m, 2, 2)) + np.diag([0.012, -0.004])
        on0 = ref.on_f.copy()
        n_ref = ref.update(F, AREA, DT)
        if name.startswith("local"):  # e3_pureshear.py 'local': freeze the band width at h_ref after onset
            ii = np.nonzero(ref.on_f & ~on0)
            ref.Es[ii] = np.maximum((0.5 * pd.Gf / (pd.band * 0.4) - ref.Y0[ii]) / ref.s_on[ii], pd.es_min)
        assert nb.update(F, AREA, DT) == n_ref
        assert np.array_equal(nb.alive, ref.alive) and np.array_equal(nb.on_f, ref.on_f)
        assert np.array_equal(nb.mode, ref.mode) and np.array_equal(nb.oversized, ref.oversized)
        assert np.array_equal(nb.off_f, ref.off_f)
        assert np.allclose(nb.d_f, ref.d_f, rtol=0, atol=1e-10)
        for a in ("E_on", "Es", "h", "chi", "D_f"):
            assert np.allclose(getattr(nb, a), getattr(ref, a), rtol=1e-10, atol=1e-12, equal_nan=True), a
        assert np.isclose(nb.dissipated, ref.dissipated, rtol=1e-10, atol=1e-12)
        assert np.isclose(nb.eroded, ref.eroded, rtol=1e-10, atol=1e-12)
    for a, b in zip(nb.factors(), ref.factors()):
        assert np.allclose(a, b, atol=1e-10)
    assert ref.on_f.any() and (~ref.alive).any() and ref.dissipated > 0  # the sequence exercised it
    if ref.pd.budget and not ref.pd.instant:
        assert ref.off_f.any()  # some budget was spent


@pytest.mark.parametrize("kw", [{}, dict(budget=True, tau_c=1e-6)])
def test_coupled_step_equals_python_loop(kw):
    left, right = np.flatnonzero(X[:, 0] < 1e-9), np.flatnonzero(X[:, 0] > 4.0 - 1e-9)
    fixed = np.zeros(len(X), bool)
    fixed[left] = fixed[right] = True
    pd = DamageParams(E0=0.05, c0=0.25, Gf=0.2, **kw)
    sts = [make_state(X, T, A, 1.1e-9, fixed) for _ in range(2)]
    dms = [DamageNB(X, T, A, P, pd) for _ in range(2)]
    for j in range(1, 41):
        tg = sts[0].x.copy()
        tg[right, 0] = 4.0 * (1 + 0.4 * j / 40)
        step_coupled(sts[0], dms[0], 4e-6, 40, tg)
        for i in range(40):  # same thing through the Python API
            t2 = sts[1].x.copy()
            t2[right, 0] = sts[1].x[right, 0] + (tg[right, 0] - sts[1].x[right, 0]) / (40 - i)
            step(sts[1], P, *dms[1].factors(), 1e-7, 1, t2)
            dms[1].update(element_F(sts[1]), sts[1].area, 1e-7)
    assert np.allclose(sts[0].x, sts[1].x, atol=1e-9)
    assert np.array_equal(dms[0].alive, dms[1].alive) and dms[0].on_f.any()
    assert np.isclose(dms[0].dissipated, dms[1].dissipated, rtol=1e-8)
    assert np.isclose(dms[0].eroded, dms[1].eroded, rtol=1e-8) and np.array_equal(dms[0].off_f, dms[1].off_f)
