import time
from pathlib import Path

import numpy as np

from sim.mesh import _signed_area, dogbone, rectangle
from sim.rivara import edge_lengths_material, lumped_mass, refine, relump, size_along

FIGS = Path(__file__).resolve().parents[1] / "figs"


def refine_geom(X, T, marked, **kw):
    return refine(X, X.copy(), np.zeros_like(X), T, marked, **kw)


def near_line(X, T, band):
    """Triangles whose material y-range comes within `band` of y = 0."""
    y = X[T][:, :, 1]
    return (y.min(1) < band) & (y.max(1) > -band)


def boundary_edges(T):
    e = np.sort(np.c_[T.ravel(), T[:, [1, 2, 0]].ravel()], axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    assert cnt.max() <= 2, "an edge is shared by more than two triangles"
    return u[cnt == 1]


def min_angle(X, T):
    P = X[T]
    e = P[:, [1, 2, 0]] - P  # e_k = P_{k+1} - P_k
    f = -e[:, [2, 0, 1]]  # P_{k-1} - P_k
    c = (e * f).sum(-1) / (np.linalg.norm(e, axis=-1) * np.linalg.norm(f, axis=-1))
    return np.degrees(np.arccos(np.clip(c, -1, 1))).min()


def check_mesh(X, T, X0, T0):
    a, a0 = _signed_area(X, T), _signed_area(X0, T0)
    assert (a > 0).all()
    assert abs(a.sum() - a0.sum()) <= 1e-12 * a0.sum()
    # each directed edge once and every interior edge met by its opposite: conforming and consistently CCW
    he = np.c_[T.ravel(), T[:, [1, 2, 0]].ravel()]
    assert len(np.unique(he, axis=0)) == len(he)
    B, B0 = boundary_edges(T), boundary_edges(T0)
    # single-use edges are the domain boundary only: an interior one would add length
    perim = lambda Y, E: np.linalg.norm(Y[E[:, 0]] - Y[E[:, 1]], axis=1).sum()
    assert abs(perim(X, B) - perim(X0, B0)) <= 1e-12 * perim(X0, B0)
    # no node strictly inside an unpaired edge (a hanging node always leaves its long edge unpaired)
    p, q = X[B[:, 0]][:, None], X[B[:, 1]][:, None]
    d, r = q - p, X[None] - p
    s = (r * d).sum(-1) / (d * d).sum(-1)
    off = np.abs(d[..., 0] * r[..., 1] - d[..., 1] * r[..., 0]) / (d * d).sum(-1)
    assert not ((s > 1e-9) & (s < 1 - 1e-9) & (off < 1e-9)).any()


def deformation_gradients(X, x, T):
    Dm = np.stack([X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]], axis=2)
    Ds = np.stack([x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]]], axis=2)
    return Ds @ np.linalg.inv(Dm)


def test_conforming_rectangle_random_marks():
    X0, T0 = rectangle(20.0, 6.0, 1.0, seed=1)
    rng = np.random.default_rng(0)
    X, T = X0, T0
    for _ in range(4):
        r = refine_geom(X, T, rng.random(len(T)) < 0.3)
        assert len(r.T) == len(T) + r.n_split and len(r.X) == len(X) + len(r.edge_nodes)
        X, T = r.X, r.T
        check_mesh(X, T, X0, T0)


def test_dogbone_gauge_refinement():
    X0, T0 = dogbone(h_gauge=1.0, h_grip=3.0)
    X, T = X0, T0
    for _ in range(3):
        c = X[T].mean(1)
        X, T = refine_geom(X, T, np.abs(c[:, 0] - 57.5) < 4.0)[:4:3]
        check_mesh(X, T, X0, T0)
    assert len(T) > 2 * len(T0)


def test_p1_fields_exact_and_no_energy_jump():
    X0, T0 = rectangle(20.0, 6.0, 1.0, seed=2)
    x0 = np.c_[X0[:, 0] + 0.1 * X0[:, 1] ** 2, 1.3 * X0[:, 1] + 0.05 * np.sin(X0[:, 0])]  # nonlinear map
    f0 = 0.7 - 1.3 * X0[:, 0] + 2.1 * X0[:, 1]
    X, x, T, f, F_parent = X0, x0, T0, f0, deformation_gradients(X0, x0, T0)
    for _ in range(3):
        r = refine(X, x, np.zeros_like(X), T, near_line(X, T, 0.5), node={"f": f})
        n = len(X)
        X, x, T, f = r.X, r.x, r.T, r.node["f"]
        F_parent = F_parent[r.parent]
        a, b = r.edge_nodes.T
        assert np.allclose(x[n:], 0.5 * (x[a] + x[b]), rtol=0, atol=1e-13)
        assert np.allclose(X[n:], 0.5 * (X[a] + X[b]), rtol=0, atol=1e-13)
    assert np.abs(f - (0.7 - 1.3 * X[:, 0] + 2.1 * X[:, 1])).max() < 1e-12
    assert np.abs(deformation_gradients(X, x, T) - F_parent).max() < 1e-10


def test_min_angle_bounded_under_repeated_refinement():
    X0, T0 = rectangle(20.0, 6.0, 1.0, seed=3)
    X, T = X0, T0
    for _ in range(7):
        X, T = refine_geom(X, T, near_line(X, T, 0.05))[:4:3]
    check_mesh(X, T, X0, T0)
    assert edge_lengths_material(X, T).min() < 1.0 / 2**3
    assert min_angle(X, T) >= 0.5 * min_angle(X0, T0)


def test_element_arrays_inherited_and_counts():
    X, T = rectangle(20.0, 6.0, 1.0, seed=4)
    m = len(T)
    rng = np.random.default_rng(1)
    elem = dict(id=np.arange(m), A=rng.random((m, 2, 2)), d=rng.random((m, 3)), alive=rng.random(m) < 0.9)
    marked = np.flatnonzero(rng.random(m) < 0.2)
    r = refine_geom(X, T, marked, elem=elem)
    assert np.array_equal(r.parent[:m], np.arange(m))
    for k, a in elem.items():
        assert r.elem[k].dtype == a.dtype and np.array_equal(r.elem[k], a[r.parent])
    assert (np.bincount(r.parent, minlength=m)[marked] >= 2).all()
    assert r.n_split - r.n_closure == len(marked) and r.n_closure > 0
    again = refine_geom(X, T, marked, elem=elem)  # deterministic
    assert np.array_equal(again.T, r.T) and np.array_equal(again.X, r.X)


def test_momentum_conserved_and_fixed_nodes_stay_fixed():
    X, T = rectangle(20.0, 6.0, 1.0, seed=5)
    rng = np.random.default_rng(2)
    v = rng.normal(size=X.shape)
    fixed = X[:, 0] < 1e-9  # left grip
    v[fixed] = [0.3, 0.0]  # prescribed grip velocity
    rho = 1.1e-9
    c = X[T].mean(1)
    marked = (c[:, 0] < 2.0) | (np.abs(c[:, 1]) < 0.5)  # touches the grip, so fixed-fixed edges get split
    for m_old in (lumped_mass(X, T, rho), lumped_mass(X, T, rho) * (1 + 0.05 * rng.random(len(X)))):
        P_old = m_old @ v
        r = refine(X, X.copy(), v, T, marked)
        m, v_new, w = relump(r, rho, m_old, fixed)
        assert np.abs(m @ v_new - P_old).max() <= 1e-12 * np.abs(m_old) @ np.abs(v).sum(1)
        assert abs(m.sum() - rho * _signed_area(r.X, r.T).sum()) <= 1e-12 * m.sum()
        assert (w[:len(X)][fixed] == 0).all() and np.array_equal(v_new[:len(X)][fixed], v[fixed])
        new_fixed = np.flatnonzero(w[len(X):] == 0) + len(X)
        assert len(new_fixed) > 0 and np.allclose(r.X[new_fixed, 0], 0.0)
        assert np.array_equal(v_new[new_fixed], np.tile([0.3, 0.0], (len(new_fixed), 1)))
        assert (w[r.X[:, 0] > 1e-9] > 0).all()
    # with consistent lumping the midpoint velocities alone already conserve momentum
    m_old = lumped_mass(X, T, rho)
    r = refine(X, X.copy(), v, T, marked)
    assert np.abs(lumped_mass(r.X, r.T, rho) @ r.v - m_old @ v).max() <= 1e-12 * (m_old @ np.abs(v).sum(1))


def test_size_along_and_edge_lengths():
    X = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
    T = np.array([[0, 1, 2]])
    assert np.allclose(edge_lengths_material(X, T), [[2.0, np.sqrt(5.0), 1.0]])
    assert np.allclose(size_along(X, T, np.array([1.0, 0.0])), 2.0)
    assert np.allclose(size_along(X, T, np.array([[0.0, 1.0]])), 1.0)
    assert np.allclose(size_along(X, T, np.array([1.0, 1.0]) / np.sqrt(2)), np.sqrt(2))


def test_interactive_speed():
    X, T = rectangle(100.0, 25.0, 0.7)  # ~10k triangles
    c = X[T].mean(1)
    marked = np.flatnonzero(np.abs(c[:, 1]) < 0.6)[:200]
    refine_geom(X, T, marked)  # JIT warm-up
    ts = []
    for _ in range(10):
        t0 = time.perf_counter()
        refine_geom(X, T, marked, elem={"A": np.zeros((len(T), 2, 2)), "d": np.zeros((len(T), 3))})
        ts.append(time.perf_counter() - t0)
    print(f"refine {len(marked)} of {len(T)} triangles: median {1e3 * np.median(ts):.2f} ms")
    assert len(T) > 10_000 and np.median(ts) < 0.05  # loose bound for CI noise; target is < 5 ms


def test_demo_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X0, T0 = rectangle(40.0, 12.0, 1.5, seed=0)
    X, T, n_closure = X0, T0, 0
    for _ in range(4):
        r = refine_geom(X, T, near_line(X, T, 0.05))
        X, T, n_closure = r.X, r.T, n_closure + r.n_closure
    check_mesh(X, T, X0, T0)
    fig, axs = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
    for ax, (Y, E, title) in zip(axs, [(X0, T0, f"initial: {len(T0)} triangles"),
                                       (X, T, f"4 rounds marking triangles that cross y = 0: {len(T)} triangles, "
                                              f"{n_closure} closure splits, min angle {min_angle(X, T):.1f} deg "
                                              f"(initial {min_angle(X0, T0):.1f})")]):
        ax.triplot(Y[:, 0], Y[:, 1], E, lw=0.4, color="0.2")
        ax.axhline(0.0, color="tab:red", lw=0.8, ls="--")
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("y (mm)")
    axs[1].set_xlabel("x (mm)")
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "rivara_demo.png", dpi=200)
    plt.close(fig)
