import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from e3_pureshear import W0
from e4_pathband import toughness
from sim.damage import DamageParams, ONSET_E3_E6
from sim.material import GOH_SKIN, fibre_dirs
from sim.mesh import trouser
from sim.path_band import PathBandDamage, PathTracker
from sim.qs import QS

H0, A0 = 5.0, 8.0


def strip(L, h, rot=None, seed=0):
    X, T = trouser(L, H0, A0, h=h, band=1.5, seed=seed, lattice=rot)
    A = fibre_dirs(np.pi / 2, GOH_SKIN["gamma"], len(T))
    top, bot = X[:, 1] > H0 / 2 - 1e-9, X[:, 1] < -H0 / 2 + 1e-9
    fixed = np.zeros((len(X), 2), bool); fixed[top | bot] = True
    return X, T, A, QS(X, T, A, GOH_SKIN), top, bot, fixed.ravel()


@pytest.mark.parametrize("rot", [None, 30])
def test_j_equals_rivlin_thomas(rot):
    """Undamaged pure-shear strip with a long slit: the domain J along the slit is W0(lambda) * H0 (Rivlin and
    Thomas) within 3%, the component across it is small, and two domains agree within 3%."""
    X, T, A, qs, top, bot, fixed = strip(40.0, 0.6, rot)
    lam = 1.15
    x = X.copy(); x[:, 1] *= lam
    tr = PathTracker(X, T, (A0, 0.0), (1.0, 0.0), 1.8, np.pi / 2, 5.0, 5.0)
    dmg = PathBandDamage(X, T, A, GOH_SKIN, DamageParams(), tr)
    x, _, _ = qs.solve(x, fixed, *dmg.factors())
    F = qs.element_F(x)
    J1 = tr.j_vector(dmg, F)
    tr.r_in, tr.r_out = 0.8, 2.4
    J2 = tr.j_vector(dmg, F)
    ref = W0(lam) * H0
    assert J1[0] == pytest.approx(ref, rel=0.03)
    assert abs(J1[1]) < 0.03 * ref
    assert J2[0] == pytest.approx(J1[0], rel=0.03)


def test_toughness_and_aim():
    """G_c is G_par along the Langer line and G_perp across it; the E4 scaling gives G on the straight path; with an
    isotropic toughness the aim is the CrackTracker direction, and with an anisotropic one in a uniform uniaxial
    stress it is the argmax of J_t (sigma_nn / sigma_1)^2 - G_c."""
    X, T, A, qs, *_ = strip(20.0, 0.6)
    tr = PathTracker(X, T, (A0, 0.0), (1.0, 0.0), 1.8, np.radians(45.0), 1.0, 4.0)
    assert tr.gc(np.array([1.0, 1.0]) / np.sqrt(2)) == pytest.approx(1.0)
    assert tr.gc(np.array([1.0, -1.0]) / np.sqrt(2)) == pytest.approx(4.0)
    for phi in (0, 30, 45, 90):
        gp, gq = toughness(phi, 4.0)
        t = np.array([0.0, 1.0]); a = np.array([np.cos(np.radians(phi)), np.sin(np.radians(phi))])
        assert gp * (t @ a) ** 2 + gq * (1 - (t @ a) ** 2) == pytest.approx(5.0)
        assert gq == pytest.approx(4 * gp)
    p = dict(GOH_SKIN, kappa=1.0 / 3.0)
    lam = 1.2
    F = np.broadcast_to(np.diag([lam ** -0.5, lam]), (len(T), 2, 2)).copy()   # uniaxial along y
    Ai = fibre_dirs(0.0, p["gamma"], len(T))
    tr.tip = np.array([10.0, 0.0])
    dmg = PathBandDamage(X, T, Ai, p, DamageParams(), tr)
    Jt = 6.0
    t, f = tr.aim(dmg, F, qs.area, Jt)
    al = np.radians(np.arange(-89.75, 90.0, 0.25))                     # material crack line at al from +x
    tt = np.stack([np.cos(al), np.sin(al)], 1)
    n = np.stack([-np.sin(al) * lam ** 0.5, np.cos(al) / lam], 1)      # current normal ~ F^-T N
    snn = n[:, 1] ** 2 / (n ** 2).sum(1)                               # sigma_nn / sigma_yy
    k = np.argmax(Jt * snn ** 2 - tr.gc(tt))
    assert np.degrees(np.arctan2(t[1], t[0])) == pytest.approx(np.degrees(al[k]), abs=0.3)
    assert f == pytest.approx(snn[k] ** 2, abs=1e-3)
    tr.G_par = tr.G_perp = 5.0
    t_iso, f_iso = tr.aim(dmg, F, qs.area, Jt)
    assert f_iso == 1.0 and np.allclose(t_iso, tr.direction(dmg, F, qs.area))


def test_energy_separation_on_the_path():
    """Pure-shear strip pulled past the critical stretch: the path grows from the slit, only path elements are removed,
    the booked energy is G_c times the path length, and the crack starts when J reaches G (not before)."""
    X, T, A, qs, top, bot, fixed = strip(24.0, 0.6)
    tr = PathTracker(X, T, (A0, 0.0), (1.0, 0.0), 1.8, np.pi / 2, 2.5, 5.0)
    dmg = PathBandDamage(X, T, A, GOH_SKIN, DamageParams(**ONSET_E3_E6), tr)
    x, first = X.copy(), None
    for lam in np.arange(1.10, 1.20, 0.005):
        x[:, 1] = X[:, 1] * lam
        for _ in range(200):
            x, _, _ = qs.solve(x, fixed, *dmg.factors())
            if not dmg.update(qs.element_F(x), qs.area):
                break
        first = first or (lam if tr.elems else None)
        if len(tr.elems) > 10:
            break
    assert len(tr.elems) > 10
    assert np.array_equal(np.nonzero(~dmg.alive)[0], np.sort(tr.elems))
    length = np.linalg.norm(np.diff(np.array(tr.points), axis=0), axis=1).sum()
    assert dmg.dissipated == pytest.approx(5.0 * length, rel=0.02)   # path nearly across the Langer line
    assert tr.log[0][1] >= tr.log[0][3]                               # J_t f >= G_c at the first growth
    assert 0.95 * 5.0 < W0(first) * H0 and W0(first - 0.005) * H0 < 1.05 * 5.0   # started at the critical stretch


def test_xpbd_chunks_match_the_damage_free_coupled_step():
    """e3x_pathband steps XPBD in chunks of N_UPD substeps with the clamps on the linear path of one SEG call; without
    damage this is the same scheme as sim.damage_nb.step_coupled (equal to round-off: the chunked clamp targets are a
    composition of linear interpolations)."""
    from e3x_pathband import N_UPD
    from e3_xpbd import RHO, SEG
    from sim import xpbd
    from sim.damage_nb import DamageNB, step_coupled
    X, T, A, _, top, bot, _ = strip(12.0, 0.8)
    clamp = top | bot
    sts = [xpbd.make_state(X, T, A, RHO, clamp) for _ in range(2)]
    dmg = PathBandDamage(X, T, A, GOH_SKIN, DamageParams(), PathTracker(X, T, (A0, 0.0), (1.0, 0.0), 1.8, np.pi / 2, 5.0, 5.0))
    nb = DamageNB(X, T, A, GOH_SKIN, DamageParams(), zone=np.zeros(len(T), bool))
    dt = 4e-7 * 0.8
    for lam in (1.002, 1.004):
        tg = sts[0].x.copy(); tg[clamp, 1] = X[clamp, 1] * lam
        step_coupled(sts[0], nb, SEG * dt, SEG, tg)
        x0 = sts[1].x.copy()
        for j in range(SEG // N_UPD):
            xpbd.step(sts[1], GOH_SKIN, *dmg.factors(), N_UPD * dt, N_UPD, x0 + (tg - x0) * (j + 1) * N_UPD / SEG)
    assert np.abs(sts[0].x - sts[1].x).max() < 1e-10
    assert np.abs(sts[0].v - sts[1].v).max() < 1e-8 * np.abs(sts[0].v).max()
