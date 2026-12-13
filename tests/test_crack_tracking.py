import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from sim.crack_tracking import CrackTracker, neighbours
from sim.damage import Damage, DamageParams, ONSET_E3_E6, projected_width
from sim.material import GOH_SKIN, fibre_dirs
from sim.mesh import rectangle, sent

ROOT, W = (5.0, -1.0), 6.0   # small single-edge-notch sheet: 10 x 6 mm, slit 2 mm, tip at (5, -1)


def small_sent(rot):
    return sent(L=10.0, W=W, a=2.0, h=0.5, band=3.0, seed=0, lattice=rot)


def unit(deg):  # deflection from +y, positive toward +x
    return np.array([np.sin(np.radians(deg)), np.cos(np.radians(deg))])


def test_neighbours_symmetric():
    X, T = small_sent(30)
    nb = neighbours(T)
    for e, k in zip(*np.nonzero(nb >= 0)):
        f = nb[e, k]
        assert e in nb[f]
        shared = set(T[e]) - {T[e, k]}
        assert shared <= set(T[f])


@pytest.mark.parametrize("rot,deg", [(0, 0.0), (0, 45.0), (0, 17.0), (30, 0.0), (30, -15.0), (60, 30.0), (None, 8.0)])
def test_straight_path_crosses_line_and_separates(rot, deg):
    """A path grown along a fixed direction follows that line (within the vertex shift), crosses every element the
    line passes through, steps only between edge neighbours, and its crossed elements cut the sheet in two.
    rot 0 / 0 deg and 45 deg run along mesh lines through vertices (the vertex shift is exercised)."""
    X, T = small_sent(rot)
    tr = CrackTracker(X, T, ROOT, unit(0.0), radius=1.0)
    t = unit(deg)
    while len(tr.cand):
        tr.grow(t)
    P = np.array(tr.points)
    assert tr.n_clamped == 0
    assert P[-1, 1] == pytest.approx(W / 2, abs=1e-9) or abs(P[-1, 0] - 5.0) > 4.9   # reached the outline
    off = (P - ROOT) @ np.array([t[1], -t[0]])                                        # distance from the line
    assert np.abs(off).max() < 2e-3 * 0.75                                            # vtol * longest edge
    nb = neighbours(T)
    for a, b in zip(tr.elems[:-1], tr.elems[1:]):
        assert b in nb[a]
    # every point of the line inside the sheet lies in a crossed element (sampled every 2 um)
    s = np.arange(1e-3, np.linalg.norm(P[-1] - ROOT), 2e-3)
    Q = np.asarray(ROOT) + s[:, None] * t
    lam = tr.bary(np.arange(len(T))[None, :], Q[:, None, :])
    inside = (lam > 1e-6).all(-1)
    hit = inside.any(1)
    assert set(np.nonzero(inside[hit])[1]) <= set(tr.elems)
    # removing the crossed elements leaves two parts connected through shared nodes
    keep = np.setdiff1d(np.arange(len(T)), tr.elems)
    Tk = T[keep]
    r, c = np.repeat(np.arange(len(Tk)), 3), Tk.ravel()
    n = len(Tk) + len(X)
    A = coo_matrix((np.ones(len(r)), (r, c + len(Tk))), shape=(n, n)).tocsr()
    _, lab = connected_components(A + A.T, directed=False)
    used = np.unique(Tk)
    assert len(np.unique(lab[:len(Tk)])) == 2 and len(np.unique(lab[len(Tk) + used])) == 2


def _uniaxial(m, beta, lam):
    c, s = np.cos(beta), np.sin(beta)
    R = np.array([[c, -s], [s, c]])
    return np.broadcast_to(R @ np.diag([lam, lam ** -0.5]) @ R.T, (m, 2, 2)).copy()


@pytest.mark.parametrize("beta", [0.0, 30.0, -50.0])
def test_direction_normal_to_max_principal_stress(beta):
    """Isotropic fibre term, uniform uniaxial stretch along beta (deg from x): the crack line is normal to the load."""
    X, T = small_sent(30)
    p = dict(GOH_SKIN, kappa=1.0 / 3.0)
    A = fibre_dirs(0.4, p["gamma"], len(T))
    dmg = Damage(X, T, A, p, DamageParams(**ONSET_E3_E6))
    tr = CrackTracker(X, T, ROOT, unit(0.0), radius=1.5)
    F = _uniaxial(len(T), np.radians(beta), 1.3)
    t = tr.direction(dmg, F, np.ones(len(T)))
    load = np.array([np.cos(np.radians(beta)), np.sin(np.radians(beta))])
    assert abs(t @ load) < 1e-8 and t[1] > 0


def test_damage_only_on_path_and_width_along_tracked_normal():
    X, T = small_sent(30)
    m = len(T)
    A = fibre_dirs(0.0, GOH_SKIN["gamma"], m)
    dmg = Damage(X, T, A, GOH_SKIN, DamageParams(Gf=5.0, **ONSET_E3_E6))
    dmg.tracker = tr = CrackTracker(X, T, ROOT, unit(0.0), radius=1.5)
    F = _uniaxial(m, 0.0, 1.6)   # every element past onset: the path grows one element per update
    area = np.ones(m)
    for _ in range(6):
        dmg.update(F, area)
    assert len(tr.elems) == 6
    assert np.array_equal(dmg.on_f.any(1), tr.on)
    e = np.array(tr.elems)
    assert np.allclose(dmg.h[e, 0], projected_width(X, T[e], tr.normal[e]))
    assert np.allclose(np.abs(np.array(tr.dirs) @ [1.0, 0.0]), 0.0, atol=1e-2)   # load along x: path along y


def test_default_off_bit_for_bit():
    """Damage without a tracker reproduces the update of the model before the tracking hook existed (values recorded
    from the unmodified sim/damage.py)."""
    X, T = rectangle(6.0, 3.0, 0.5, seed=0)
    m = len(T)
    A = fibre_dirs(0.3, GOH_SKIN["gamma"], m)
    rng = np.random.default_rng(1)
    th, amp = rng.uniform(0, np.pi, m), rng.uniform(0.6, 1.2, m)
    c, s = np.cos(th), np.sin(th)
    R = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], 1)
    dmg = Damage(X, T, A, GOH_SKIN, DamageParams(Gf=2.0, **ONSET_E3_E6))
    assert dmg.tracker is None
    area = np.full(m, 0.125)
    for k in range(1, 13):
        lam = 1.0 + 0.06 * k * amp
        D = np.zeros((m, 2, 2)); D[:, 0, 0], D[:, 1, 1] = lam, 1.0 / np.sqrt(lam)
        dmg.update(R @ D @ R.transpose(0, 2, 1), area)
    got = [float(dmg.d_f.sum()), int(dmg.alive.sum()), dmg.dissipated, dmg.eroded, float(np.nansum(dmg.h)), int(dmg.on_f.sum())]
    assert got == [174.6556540578237, 18, 81.85497059404463, 1.0895135202824018, 91.30918233084432, 178]


@pytest.mark.parametrize("ring", [None, 1.0])
def test_ring_trigger_grows_where_own_trigger_waits(ring):
    """Candidate below onset, one intact element just ahead of the tip past it: the own-element trigger waits; the ring
    trigger grows the path and the entered element starts to soften although it is below its own onset."""
    X, T = small_sent(30)
    m = len(T)
    A = fibre_dirs(0.0, GOH_SKIN["gamma"], m)
    dmg = Damage(X, T, A, GOH_SKIN, DamageParams(Gf=5.0, **ONSET_E3_E6))
    dmg.tracker = tr = CrackTracker(X, T, ROOT, unit(0.0), radius=1.5, ring=ring)
    F = _uniaxial(m, 0.0, 1.1)   # below both onset routes
    d = tr.c - ROOT
    ahead = np.nonzero((np.linalg.norm(d, axis=1) < 0.8) & (d[:, 1] > 0) & ~np.isin(np.arange(m), tr.cand))[0]
    F[ahead[0]] = _uniaxial(1, 0.0, 1.6)[0]
    dmg.update(F, np.ones(m))
    if ring is None:
        assert tr.elems == [] and not dmg.on_f.any()
    else:
        e = tr.elems
        assert len(e) == 1 and dmg.on_f[e[0]].any() and tr.n_forced == 1
        assert not dmg.on_f[ahead[0]].any()   # the hot element is off the path: stays elastic


@pytest.mark.parametrize("tip_zone", [False, True])
def test_tip_zone_lets_ring_elements_start(tip_zone):
    """An intact element just ahead of the tip past onset: without the tip zone it stays elastic; with it, it starts to
    soften (h along the normal at the tip), and nothing outside the ring or off the path starts."""
    X, T = small_sent(30)
    m = len(T)
    A = fibre_dirs(0.0, GOH_SKIN["gamma"], m)
    dmg = Damage(X, T, A, GOH_SKIN, DamageParams(Gf=5.0, **ONSET_E3_E6))
    dmg.tracker = tr = CrackTracker(X, T, ROOT, unit(0.0), radius=1.5, ring=1.0, tip_zone=tip_zone)
    F = _uniaxial(m, 0.0, 1.1)
    d = tr.c - ROOT
    ring = (np.linalg.norm(d, axis=1) < 1.0) & (d[:, 1] >= 0) & ~np.isin(np.arange(m), tr.cand)
    hot = np.nonzero(ring)[0][0]
    far = np.nonzero(np.linalg.norm(d, axis=1) > 2.0)[0][0]
    F[[hot, far]] = _uniaxial(2, 0.0, 1.6)
    dmg.update(F, np.ones(m))
    assert dmg.on_f[hot].any() == tip_zone and not dmg.on_f[far].any()
    started = np.nonzero(dmg.on_f.any(1))[0]
    assert set(started) <= set(tr.elems) | ({hot} if tip_zone else set())
    if tip_zone:
        assert np.allclose(dmg.h[hot, 0], projected_width(X, T[[hot]], np.array([[-1.0, 0.0]]))[0])


def test_tip_zone_disc_includes_elements_beside_the_tip():
    """'disc' lets an overloaded element beside/behind the tip start (the 'ahead' zone does not), and a ring element
    ahead that already failed grows the path although no live element there is at onset."""
    X, T = small_sent(30)
    m = len(T)
    A = fibre_dirs(0.0, GOH_SKIN["gamma"], m)
    started = {}
    for mode in (True, "disc"):
        dmg = Damage(X, T, A, GOH_SKIN, DamageParams(Gf=5.0, **ONSET_E3_E6))
        dmg.tracker = tr = CrackTracker(X, T, ROOT, unit(0.0), radius=1.5, ring=1.0, tip_zone=mode)
        F = _uniaxial(m, 0.0, 1.1)
        d = tr.c - ROOT
        beside = np.nonzero((np.linalg.norm(d, axis=1) < 1.0) & (d[:, 1] < 0))[0][0]
        F[beside] = _uniaxial(1, 0.0, 1.6)[0]
        dmg.update(F, np.ones(m))
        started[mode] = bool(dmg.on_f[beside].any())
        assert tr.elems == []          # nothing ahead at onset: no growth
    assert started == {True: False, "disc": True}
    ahead = np.nonzero((np.linalg.norm(d, axis=1) < 1.0) & (d[:, 1] > 0) & ~np.isin(np.arange(m), tr.cand))[0][0]
    dmg.alive[ahead] = False           # an eroded element ahead: the tip has failed
    dmg.update(_uniaxial(m, 0.0, 1.1), np.ones(m))
    assert len(tr.elems) == 1
