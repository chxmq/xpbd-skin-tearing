"""Isotropic scalar crack band (sim/damage_scalar.py) and its E3 set-up (experiments/e3_scalar.py).

Textbook checks: a material point under monotone pure shear dissipates g = G / h and softens after onset; a band one
element thick in a bar, loaded through the quasi-static solver and the staggered loop of the E3 runs, dissipates G per
unit band length for two band thicknesses (crack-band property)."""
import numpy as np
import pytest

from experiments import e3_pureshear as PS
from experiments import e3_rivlin_thomas as RT
from experiments import e3_scalar as S
from sim.damage import DamageParams, psi_f_of_E
from sim.damage_scalar import ScalarDamage
from sim.material import GOH_SKIN, fibre_dirs
from sim.qs import QS

G, NH, PSI_ON = S.G, S.NH, S.PSI_ON


def test_e3_set_up():
    assert RT.H * RT.W_ps(S.LAM_C, p=NH) == pytest.approx(G, rel=1e-10)        # same lam_c as the fibre model
    assert S.LAM_C == pytest.approx(PS.lam_c(G), rel=1e-12)
    assert S.H_CRIT == pytest.approx(0.5 * G / psi_f_of_E(PS.E0, GOH_SKIN), rel=1e-12)   # same h_crit (0.808 mm)
    assert S.H_CRIT == pytest.approx(0.808, abs=1e-3)


def _point(hs, Gf, psi_on, mu, dlam=2e-4):
    """One right triangle of height h per entry of hs under F = diag(1, lam), lam raised until every element is removed.
    Returns the damage object, area, and the stretches and nominal stresses (1 - d) dpsi0/dlam per step."""
    hs = np.asarray(hs, float)
    X = np.concatenate([[[0.0, 0.0], [1.0, 0.0], [0.0, h]] for h in hs])
    T = np.arange(3 * len(hs)).reshape(-1, 3)
    area = 0.5 * hs
    p = dict(NH, mu=mu)
    d = ScalarDamage(X, T, fibre_dirs(PS.LANGER, p["gamma"], len(hs)), p, DamageParams(Gf=Gf), psi_on=psi_on)
    lam, lams, P = 1.0, [], []
    while d.alive.any() and lam < 50:
        lam += dlam
        alive = d.alive.copy()
        d.update(np.tile([[1.0, 0.0], [0.0, lam]], (len(hs), 1, 1)), area)
        lams.append(lam)
        P.append(np.where(alive, (1 - d.d_f[:, 0]) * mu * (lam - lam**-3), 0.0))
    return d, area, np.array(lams), np.array(P)


@pytest.mark.parametrize("Gf, psi_on, mu", [(G, PSI_ON, S.MU), (1.0, 0.5, 1.0)])
def test_material_point_dissipates_G_over_h(Gf, psi_on, mu):
    hs = np.array([0.14, 0.2, 0.4, 0.6]) * (Gf / psi_on) / S.H_CRIT   # eta 0.17-0.74, as the E3 sizes
    d, area, lams, P = _point(hs, Gf, psi_on, mu)
    assert not d.alive.any() and not d.oversized.any()
    g = np.array([d.D_f[i, 0] for i in range(len(hs))])
    assert g * hs == pytest.approx(np.full(len(hs), Gf), rel=5e-3)               # g h = G per element
    assert d.dissipated == pytest.approx((g * area).sum(), rel=1e-12)
    assert d.eroded == 0.0
    assert d.h[:, 0] == pytest.approx(hs, rel=1e-12)                              # width along the stretch direction
    for i in range(len(hs)):                                                      # stress falls monotonically after onset
        Pi = P[:, i]
        k = int(np.argmax(Pi))
        assert Pi[k] == pytest.approx(mu * (lams[k] - lams[k] ** -3), rel=1e-3)   # peak at onset, d ~ 0
        assert np.all(np.diff(Pi[k:]) <= 1e-12)


def test_oversized_element_is_counted_and_brittle():
    h = 1.5 * S.H_CRIT
    d, area, lams, P = _point([h], G, PSI_ON, S.MU)
    assert d.oversized[0, 0] and not d.alive[0]
    assert d.D_f[0, 0] * h > G                                                    # over-dissipates (g = psi_on > G/h)
    assert d.D_f[0, 0] == pytest.approx(PSI_ON, rel=1e-3)


def _bar(hb, a=0.05, w=0.5, nx=2, du=1e-3):
    """Bar of three element rows (heights a, hb, a), x fixed everywhere (pure shear), bottom fixed, top pulled in y.
    Only the middle row may damage. Staggered loop as e3_pureshear.run, converged to |dd| < 1e-6 per load step.
    Returns (dissipated, external work, final stored energy, eroded) per unit bar width."""
    ys = np.array([0.0, a, a + hb, 2 * a + hb])
    xs = np.linspace(0.0, w, nx + 1)
    X = np.array([[x, y] for y in ys for x in xs])
    idx = lambda i, j: j * (nx + 1) + i  # noqa: E731
    T = np.array([t for j in range(3) for i in range(nx) for t in
                  ([idx(i, j), idx(i + 1, j), idx(i, j + 1)], [idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)])])
    zone = np.zeros(len(T), bool)
    zone[2 * nx:4 * nx] = True
    A = fibre_dirs(PS.LANGER, NH["gamma"], len(T))
    qs = QS(X, T, A, NH)
    dmg = ScalarDamage(X, T, A, NH, DamageParams(Gf=G), zone=zone, psi_on=PSI_ON)
    top, bot = X[:, 1] > ys[-1] - 1e-9, X[:, 1] < 1e-9
    fixed = np.zeros((len(X), 2), bool)
    fixed[:, 0], fixed[top | bot, 1] = True, True
    fixed = fixed.ravel()
    x, u, Wext, Fprev = X.copy(), 0.0, 0.0, 0.0
    while dmg.alive[zone].any() and u < 2.0:
        u += du
        x[top, 1] = X[top, 1] + u
        for _ in range(200):
            x, _, _ = qs.solve(x, fixed, *dmg.factors())   # flag ignored as in e3_pureshear.run (False at zero load)
            d0 = dmg.d_f.copy()
            dmg.update(qs.element_F(x), qs.area)
            if np.abs(dmg.d_f - d0).max() < 1e-6:
                break
        Fy = qs.internal_force(x, *dmg.factors())[top, 1].sum()
        Wext += 0.5 * (Fy + Fprev) * du
        Fprev = Fy
    x, _, _ = qs.solve(x, fixed, *dmg.factors())
    U = qs.energy_grad(x, *dmg.factors())[0]
    assert not dmg.oversized.any()
    return dmg.dissipated / w, Wext / w, U / w, dmg.eroded / w


@pytest.mark.parametrize("hb", [0.14, 0.4])
def test_band_dissipates_G_per_unit_length(hb):
    D, W, U, Er = _bar(hb)
    assert D == pytest.approx(G, rel=0.02)          # G per unit band length, independent of the band thickness
    assert Er == 0.0 and U == pytest.approx(0.0, abs=1e-9)
    assert W == pytest.approx(D, rel=0.02)          # energy balance closes: no snap-back loss
