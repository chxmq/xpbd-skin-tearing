"""R1 (per-family budget erosion) and R2 (bounded damage rate): energy bookkeeping and default behaviour."""
import numpy as np
import pytest

from sim import mesh
from sim.damage import Damage, DamageParams, ONSET_E3_E6
from sim.damage_nb import DamageNB, step_coupled
from sim.material import GOH_SKIN as P, energy_parts, fibre_dirs
from sim.xpbd import make_state


def psi_damaged(F, A, d, alive):
    psi_m, psi_f, *_ = energy_parts(F, A, P)
    return alive * (psi_m + ((1 - d) * psi_f).sum(1))


def drive(pd, h=0.2, dt=0.0, dlam=2e-4):
    """One right triangle of leg h on the E3 pure-shear path F = diag(1, lam) (fibres at 90 +- 41 deg), with an
    unload-reload cycle once damage is half-way, until the element is removed. Returns the damage object, the
    external work per element (sum of elastic increments at frozen damage), the matrix energy at removal and the
    largest damage increment of a family that was not removed in that update."""
    X, T = np.array([[0.0, 0.0], [h, 0.0], [0.0, h]]), np.array([[0, 1, 2]])
    area = np.array([0.5 * h * h])
    A = fibre_dirs(np.pi / 2, P["gamma"], 1)
    dmg = Damage(X, T, A, P, pd)
    lam, W, psi_m_er, dd_max, cycled = 1.0, 0.0, None, 0.0, False
    F = np.eye(2)[None]
    while dmg.alive[0] and lam < 6.0:
        if not cycled and dmg.d_f.max() > 0.5:
            path, cycled = list(lam + np.r_[-np.arange(1, 251), np.arange(-249, 1)] * dlam), True  # unload, reload
        else:
            path = [lam + dlam]
        for lam in path:
            F1 = np.array([[[1.0, 0.0], [0.0, lam]]])
            W += area[0] * (psi_damaged(F1, A, dmg.d_f, dmg.alive) - psi_damaged(F, A, dmg.d_f, dmg.alive))[0]
            d0, off0, F = dmg.d_f.copy(), dmg.off_f.copy(), F1
            psi_m = energy_parts(F, A, P)[0][0]
            dmg.update(F, area, dt)
            assert np.all(dmg.d_f >= d0) and np.all(dmg.off_f >= off0)  # irreversible
            if not dmg.alive[0] and psi_m_er is None:
                psi_m_er = psi_m
            dd_max = max(dd_max, (dmg.d_f - d0)[dmg.off_f == off0].max(initial=0.0))
    return dmg, area[0], W, psi_m_er, dd_max


@pytest.mark.parametrize("h", [0.2, 0.4, 0.6])
def test_r1_single_element_budget(h):
    pd = DamageParams(**ONSET_E3_E6, Gf=5.0, budget=True)
    dmg, area, W, psi_m_er, _ = drive(pd, h)
    assert not dmg.alive[0] and dmg.off_f.all()               # both families spent, then the matrix removed
    g = dmg.Y0[0] + dmg.s_on[0] * dmg.Es[0]                    # per-family budget (Eq. g)
    assert np.allclose(g, 5.0 / (2 * h))                       # = G / (2h): not oversized
    assert np.all(dmg.D_f[0] >= (1 - pd.eps_b) * g)            # every family spent its budget ...
    assert np.all(dmg.D_f[0] <= g * (1 + 1e-3))                # ... and not much more (explicit booking, step 2e-4)
    # no energy created or lost: external work = dissipated + eroded (stored energy is 0 after removal)
    assert np.isclose(W, dmg.dissipated + dmg.eroded, rtol=1e-9)
    assert np.isclose(dmg.dissipated, area * dmg.D_f.sum(), rtol=1e-12)
    # fibre energy consumed (dissipated + fibre energy eroded with the families) lies in [(1 - eps_b) g, g]
    fib = (dmg.dissipated + dmg.eroded - area * psi_m_er) / (area * g.sum())
    assert 1 - pd.eps_b <= fib <= 1 + 1e-3
    # the default erosion truncates the softening tail instead (e3_mechanism 'delivered': 0.86 at h = 0.2)
    base, area_b, W_b, _, _ = drive(DamageParams(**ONSET_E3_E6, Gf=5.0), h)
    assert np.isclose(W_b, base.dissipated + base.eroded, rtol=1e-9)
    if h == 0.2:
        assert base.dissipated / (area_b * g.sum()) < 0.75 and base.D_f.max() < 0.9 * g.min()


def test_r2_rate_bound():
    dt, tau = 1e-7, 2e-4                                       # cap 5e-4 per update (strain step 2e-4)
    dmg, area, W, _, dd = drive(DamageParams(**ONSET_E3_E6, Gf=5.0, tau_c=tau), 0.2, dt)
    assert dd <= dt / tau + 1e-15 and dd > 0.9 * dt / tau      # the cap binds and holds
    assert np.isclose(W, dmg.dissipated + dmg.eroded, rtol=1e-9)
    dmg2, *_ = drive(DamageParams(**ONSET_E3_E6, Gf=5.0, tau_c=tau, budget=True), 0.2, dt)
    assert not dmg2.alive[0] and dmg2.off_f.all()


def test_defaults_reproduce_pinned_values():
    """Values pinned from the code before R1/R2 were added (9 Dec 2026); defaults must reproduce them."""
    X, T = mesh.rectangle(4.0, 2.0, 0.5, seed=1)
    m = len(T)
    area = make_state(X, T, fibre_dirs(0, 0, m), 1.0, np.zeros(len(X), bool)).area
    A = fibre_dirs(1.2, P["gamma"], m)
    pinned = {"cb": ("0x1.1fd04612b3483p+2", "0x1.e01125d242b87p+0", "0x1.5e5786a217dd3p+6"),
              "dd": ("0x1.4a0b647110c13p+2", "0x1.e6639c4764463p+0", "0x1.5f35f5161f610p+6")}
    for name, kw in (("cb", {}), ("dd", dict(dd_max=0.1))):
        rng = np.random.default_rng(7)
        ref = Damage(X, T, A, P, DamageParams(E0=0.05, c0=0.25, Gf=1.0, **kw))
        F = np.repeat(np.eye(2)[None], m, 0)
        for _ in range(60):
            F = F + rng.normal(0, 0.01, (m, 2, 2)) + np.diag([0.012, -0.004])
            ref.update(F, area)
        got = (ref.dissipated, ref.eroded, float(ref.d_f.sum()))
        assert np.allclose(got, [float.fromhex(v) for v in pinned[name]], rtol=1e-12, atol=0)
    left, right = np.flatnonzero(X[:, 0] < 1e-9), np.flatnonzero(X[:, 0] > 4.0 - 1e-9)
    fixed = np.zeros(len(X), bool)
    fixed[left] = fixed[right] = True
    st, dm = make_state(X, T, A, 1.1e-9, fixed), DamageNB(X, T, A, P, DamageParams(E0=0.05, c0=0.25, Gf=0.2))
    for j in range(1, 41):
        tg = st.x.copy()
        tg[right, 0] = 4.0 * (1 + 0.4 * j / 40)
        step_coupled(st, dm, 4e-6, 40, tg)
    got = (dm.dissipated, dm.eroded, float(st.x.sum()))
    want = ("0x1.802528fc61c3bp-3", "0x1.8851aab88584bp-3", "0x1.34998a6e9d325p+7")
    assert np.allclose(got, [float.fromhex(v) for v in want], rtol=1e-12, atol=0) and dm.alive.sum() == 39
