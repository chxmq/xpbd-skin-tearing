"""Graded, jittered Delaunay meshes for strip-like specimens (mm; load along x, in trouser along y)."""
import numpy as np
from scipy.spatial import Delaunay

# Die of Ni Annaidh et al. 2012 (arXiv:1302.3022), Fig. 1b (mm): 115 long, 6 wide x 33 gauge, 25-wide ends.
# Taper length/shape digitised from the figure: 18 straight + 23 taper per side (cosine taper).
DOGBONE = dict(L=115.0, grip=18.0, taper=23.0, gauge=33.0, w_gauge=6.0, w_grip=25.0)


def dogbone_width(x, g=DOGBONE):
    x = np.asarray(x, float)
    a, b = g["grip"], g["grip"] + g["taper"]
    c, d = b + g["gauge"], b + g["gauge"] + g["taper"]
    s = np.clip(np.where(x < b, (x - a) / g["taper"], (d - x) / g["taper"]), 0.0, 1.0)
    w_t = g["w_gauge"] + (g["w_grip"] - g["w_gauge"]) * 0.5 * (1 + np.cos(np.pi * s))
    return np.where((x >= b) & (x <= c), g["w_gauge"], w_t)


def _centred(L, h_fn, rows):
    """Column positions placed symmetrically about x = L/2 with the local size: rows = "node", a column on that line;
    "element", the line halfway between two columns."""
    c = L / 2
    d = [0.0 if rows == "node" else 0.5 * h_fn(c)]
    while c + d[-1] < L:
        d.append(min(L - c, d[-1] + h_fn(c + d[-1])))
    if L - c - d[-2] < 0.5 * h_fn(L):
        d.pop(-2)
    return sorted({c - v for v in d} | {c + v for v in d})


def strip(L, width_fn, h_fn, seed=0, jitter=0.15, rows=None):
    """Columns of points across the local width, alternate columns offset, light jitter.
    rows: None = columns laid from the edge x = 0 (the default); "node" or "element", see _centred."""
    rng = np.random.default_rng(seed)
    xs = [0.0]
    while xs[-1] < L:
        xs.append(min(L, xs[-1] + h_fn(xs[-1])))
    if L - xs[-2] < 0.5 * h_fn(L):
        xs.pop(-2)
    if rows is not None:
        xs = _centred(L, h_fn, rows)
    pts = []
    for j, x in enumerate(xs):
        h, w = h_fn(x), float(width_fn(x))
        n = max(1, int(round(w / h)))
        ys = np.linspace(-w / 2, w / 2, n + 1)
        if j % 2 and n > 1:
            ys = np.concatenate([[ys[0]], 0.5 * (ys[1:] + ys[:-1]), [ys[-1]]])
        col = np.column_stack([np.full_like(ys, x), ys])
        if 0 < j < len(xs) - 1:  # jitter interior points only; keep boundary on the outline
            inner = np.abs(ys) < w / 2 - 1e-9
            col[inner] += rng.uniform(-jitter, jitter, (inner.sum(), 2)) * h
        pts.append(col)
    X = np.vstack(pts)
    tri = Delaunay(X).simplices
    c = X[tri].mean(1)
    keep = np.abs(c[:, 1]) < 0.5 * width_fn(c[:, 0]) - 1e-9
    tri = tri[keep]
    return _clean(X, tri)


def _clean(X, T, min_rel_area=1e-3):
    a = _signed_area(X, T)
    T = np.where((a < 0)[:, None], T[:, [0, 2, 1]], T)
    a = np.abs(a)
    T = T[a > min_rel_area * np.median(a)]
    used = np.unique(T)
    remap = -np.ones(len(X), int)
    remap[used] = np.arange(len(used))
    return X[used], remap[T]


def _signed_area(X, T):
    p0, p1, p2 = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]
    return 0.5 * ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1]))


def dogbone(h_gauge=0.5, h_grip=2.0, seed=0):
    g = DOGBONE
    a, d = g["grip"], g["L"] - g["grip"]

    def h_fn(x):  # fine over taper+gauge, blended to coarse in the grips
        dist = max(a - x, x - d, 0.0)
        return min(h_grip, h_gauge + dist * (h_grip - h_gauge) / 6.0)

    return strip(g["L"], dogbone_width, h_fn, seed)


def rectangle(L, W, h, seed=0):
    return strip(L, lambda x: np.full_like(np.asarray(x, float), W), lambda x: h, seed)


def sent(L=30.0, W=15.0, a=4.5, h=0.5, h_far=None, band=6.0, nw=0.3, seed=0, tip_radius=None, lattice=None,
         lattice_offset=None, rows=None):
    """Single-edge-notch tension strip: load along x, slit of width nw from the y=-W/2 edge at x=L/2
    up to y=-W/2+a. Fine size h within |x-L/2|<band, graded to h_far outside.
    tip_radius: blunt U-notch (slit width 2r ending in a semicircle centred at y = -W/2+a-r).
    lattice: angle (deg) of a uniform right-triangle grid of spacing h (see lattice_points) used instead of
    the jittered columns, rotated about the notch apex; band, h_far and seed are then ignored.
    lattice_offset: (a, b), shift of that grid by a e1 + b e2 (cell vectors, see lattice_points); None = a grid point
    at the notch apex.
    rows: position of the columns relative to the slit line, see strip (sharp slit, jittered columns only)."""
    if tip_radius is not None:
        return _sent_blunt(L, W, a, h, h_far, band, tip_radius, seed, lattice, lattice_offset)
    h_far = h_far or 3 * h
    xc, tip = L / 2, -W / 2 + a

    def h_fn(x):
        dist = max(abs(x - xc) - band, 0.0)
        return min(h_far, h + dist * (h_far - h) / 4.0)

    if lattice is None:
        X, _ = strip(L, lambda x: np.full_like(np.asarray(x, float), W), h_fn, seed, rows=rows)
    else:
        X, h_fn = lattice_points(L, W, h, lattice, (xc, tip), offset=lattice_offset), lambda x: h
    hx = np.array([h_fn(v) for v in X[:, 0]])
    keep = ~((np.abs(X[:, 0] - xc) < nw / 2 + 0.3 * hx) & (X[:, 1] < tip + 0.3 * hx))
    ys = np.linspace(-W / 2, tip, max(2, int(round(a / h)) + 1))
    face = np.vstack([np.column_stack([np.full_like(ys, xc - nw / 2), ys]),
                      np.column_stack([np.full_like(ys, xc + nw / 2), ys])])
    X = np.vstack([X[keep], face])
    # The slit faces are not enforced as edges, so on some fine jittered meshes the free slit ends up to 0.1 mm past `a`.
    T = Delaunay(X).simplices
    c = X[T].mean(1)
    inside = (np.abs(c[:, 0] - xc) < nw / 2) & (c[:, 1] < tip)
    # drop any triangle with an edge bridging the slit below the tip
    P = X[T]
    bridge = np.zeros(len(T), bool)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        p, q = P[:, i], P[:, j]
        cross = ((p[:, 0] <= xc - nw / 2 + 1e-9) & (q[:, 0] >= xc + nw / 2 - 1e-9)) | \
                ((q[:, 0] <= xc - nw / 2 + 1e-9) & (p[:, 0] >= xc + nw / 2 - 1e-9))
        yx = p[:, 1] + (xc - p[:, 0]) * (q[:, 1] - p[:, 1]) / np.where(q[:, 0] != p[:, 0], q[:, 0] - p[:, 0], 1.0)
        bridge |= cross & (yx < tip - 1e-9)
    return _clean(X, T[~inside & ~bridge])


def trouser(L=40.0, W=10.0, a=10.0, h=0.4, h_far=None, band=2.5, nw=0.3, seed=0, lattice=None, lattice_offset=None,
            rows=None):
    """In-plane trouser-tear strip: slit of width nw along y=0 from x=0 to x=a; fine band |y|<band.
    Built from `sent` in a swapped frame (x,y) = (y'+L/2, x'-W/2), then re-oriented CCW.
    lattice: as in `sent` (grid about the slit tip); edge families at -lattice, 45 - lattice and 90 - lattice deg from
    the slit line, so lattice = 0 puts one family along the slit. lattice_offset, rows: as in `sent`."""
    Xs, Ts = sent(L=W, W=L, a=a, h=h, h_far=h_far, band=band, nw=nw, seed=seed, lattice=lattice,
                  lattice_offset=lattice_offset, rows=rows)
    X = np.column_stack([Xs[:, 1] + L / 2, Xs[:, 0] - W / 2])
    return _clean(X, Ts)


def _sent_blunt(L, W, a, h, h_far, band, r, seed, lattice=None, lattice_offset=None):
    h_far = h_far or 3 * h
    xc, yc = L / 2, -W / 2 + a - r  # semicircle centre; the notch reaches y = -W/2 + a

    def h_fn(x):
        dist = max(abs(x - xc) - band, 0.0)
        return min(h_far, h + dist * (h_far - h) / 4.0)

    def inside(P, pad=0.0):
        x, y = P[:, 0], P[:, 1]
        slot = (np.abs(x - xc) < r + pad) & (y < yc)
        cap = (x - xc) ** 2 + (y - yc) ** 2 < (r + pad) ** 2
        return slot | cap

    if lattice is None:
        X, _ = strip(L, lambda x: np.full_like(np.asarray(x, float), W), h_fn, seed)
    else:
        X = lattice_points(L, W, h, lattice, (xc, yc + r), offset=lattice_offset)
    X = X[~inside(X, pad=0.3 * h)]
    hl = min(h, r * np.pi / 6)  # at least ~6 segments on the semicircle
    ys = np.linspace(-W / 2, yc, max(2, int(np.ceil((yc + W / 2) / hl)) + 1))
    th = np.linspace(np.pi, 0.0, max(7, int(np.ceil(np.pi * r / hl)) + 1))
    bnd = np.vstack([np.column_stack([np.full_like(ys, xc - r), ys]), np.column_stack([np.full_like(ys, xc + r), ys]),
                     np.column_stack([xc + r * np.cos(th), yc + r * np.sin(th)])])
    X = np.vstack([X, bnd])
    T = Delaunay(X).simplices
    return _clean(X, T[~inside(X[T].mean(1))])


def lattice_points(L, W, h, angle_deg, origin, pad=0.4, shear=0.01, offset=None):
    """Square lattice of spacing h rotated by angle_deg about origin, clipped to [0, L] x [-W/2, W/2] with points
    every ~h on the outline. Delaunay splits each cell into two right triangles with legs at angle_deg and
    angle_deg + 90 and the hypotenuse at angle_deg + 45; a 1% symmetric shear fixes that diagonal (a square cell
    is cocircular, so the split would otherwise be arbitrary) and tilts the legs by +-0.3 deg. offset: (a, b), grid
    points at origin + (i + a) e1 + (j + b) e2 instead of origin + i e1 + j e2 (e1, e2 the sheared cell vectors)."""
    t = np.deg2rad(angle_deg)
    u, v = h * np.array([np.cos(t), np.sin(t)]), h * np.array([-np.sin(t), np.cos(t)])
    e1, e2 = u - 0.5 * shear * v, v - 0.5 * shear * u   # e1.e2 < 0: e1 + e2 is the shorter (Delaunay) diagonal
    n = int(np.ceil(np.hypot(L, W) / h)) + 2
    i, j = (k.reshape(-1, 1) for k in np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1)))
    P = np.asarray(origin, float) + i * e1 + j * e2
    if offset is not None:
        P = P + offset[0] * e1 + offset[1] * e2
    P = P[(P[:, 0] > pad * h) & (P[:, 0] < L - pad * h) & (np.abs(P[:, 1]) < W / 2 - pad * h)]
    xs = np.linspace(0.0, L, int(round(L / h)) + 1)
    ys = np.linspace(-W / 2, W / 2, int(round(W / h)) + 1)[1:-1]
    rim = np.vstack([np.column_stack([xs, np.full_like(xs, -W / 2)]), np.column_stack([xs, np.full_like(xs, W / 2)]),
                     np.column_stack([np.zeros_like(ys), ys]), np.column_stack([np.full_like(ys, L), ys])])
    return np.vstack([P, rim])
