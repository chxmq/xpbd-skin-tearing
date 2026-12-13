import numpy as np
import pytest

from sim.mesh import _signed_area, sent, trouser

L, W, A, NW, H = 30.0, 15.0, 4.5, 0.3, 0.45
XC, TIP = L / 2, -W / 2 + A


def edges(T):
    e = np.sort(np.c_[T.ravel(), T[:, [1, 2, 0]].ravel()], axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    assert cnt.max() <= 2, "an edge is shared by more than two triangles"
    return u, cnt


@pytest.mark.parametrize("rot", [0, 30, 60])
def test_lattice_sent_conforms(rot):
    X, T = sent(L, W, A, h=H, band=7.0, lattice=rot)
    a = _signed_area(X, T)
    assert (a > 0).all()
    assert abs(a.sum() - (L * W - NW * A)) < 1e-6   # no holes, no overlaps
    u, cnt = edges(T)
    m = X[u[cnt == 1]].mean(1)   # boundary edges lie on the outline or the slit
    on = (np.isclose(m[:, 0], 0) | np.isclose(m[:, 0], L) | np.isclose(np.abs(m[:, 1]), W / 2)
          | (np.isclose(np.abs(m[:, 0] - XC), NW / 2) & (m[:, 1] <= TIP + 1e-9))
          | (np.isclose(m[:, 1], TIP) & (np.abs(m[:, 0] - XC) <= NW / 2 + 1e-9)))
    assert on.all()


@pytest.mark.parametrize("rot", [0, 30, 60])
def test_lattice_interior_is_the_rotated_grid(rot):
    X, T = sent(L, W, A, h=H, band=7.0, lattice=rot)
    c = X[T].mean(1)
    far = (c[:, 0] > 2) & (c[:, 0] < L - 2) & (np.abs(c[:, 1]) < W / 2 - 2) & (np.hypot(c[:, 0] - XC, c[:, 1] - TIP) > 2)
    far &= ~((np.abs(c[:, 0] - XC) < 2) & (c[:, 1] < TIP))
    assert np.allclose(_signed_area(X, T[far]), H * H / 2, rtol=1e-3)
    u, _ = edges(T[far])
    d = X[u[:, 1]] - X[u[:, 0]]
    ang = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180
    dev = np.abs((ang[:, None] - (rot + np.array([0, 45, 90]))[None] + 90) % 180 - 90).min(1)
    assert dev.max() < 0.5


@pytest.mark.parametrize("rot", [0, 30, 60])
def test_lattice_trouser_and_blunt_notch_conform(rot):
    X, T = trouser(40.0, 5.0, 8.0, h=0.4, band=1.5, lattice=rot)   # E3 strip
    a = _signed_area(X, T)
    assert (a > 0).all() and abs(a.sum() - (40.0 * 5.0 - 0.3 * 8.0)) < 1e-6
    edges(T)
    ref = _signed_area(*sent(L, W, A, h=0.4, band=L, tip_radius=0.75)).sum()   # E5 blunt notch, jittered outline
    X, T = sent(L, W, A, h=0.4, band=L, tip_radius=0.75, lattice=rot)
    a = _signed_area(X, T)
    assert (a > 0).all() and abs(a.sum() - ref) < 1e-6
    edges(T)
