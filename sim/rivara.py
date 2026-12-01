"""Conforming longest-edge (Rivara) bisection of a CCW triangle mesh that carries simulation state.

Edges are compared in material coordinates X. The new node sits at the edge midpoint in both X and x, so the
P1 deformation is reproduced exactly: every child has its parent's F, and splitting adds no elastic energy.
Indices are stable: old nodes keep their index, old element i keeps one of its children at slot i, and new
nodes and elements are appended in creation order.
"""
from collections import namedtuple

import numpy as np
from numba import njit

from sim.mesh import _signed_area

Refinement = namedtuple("Refinement", "X x v T elem node parent edge_nodes n_split n_closure")


@njit(cache=True)
def _longest(X, T, t):
    """Local index k of the longest edge (T[t,k], T[t,k+1]) of triangle t.

    Ties go to the larger (lo, hi) node pair: a strict total order on edges that all triangles sharing an edge
    agree on, so longest-edge paths strictly increase and cannot cycle.
    """
    best, bl, blo, bhi = 0, -1.0, -1, -1
    for k in range(3):
        a, b = T[t, k], T[t, (k + 1) % 3]
        l2 = (X[a, 0] - X[b, 0]) ** 2 + (X[a, 1] - X[b, 1]) ** 2
        lo, hi = min(a, b), max(a, b)
        if l2 > bl or (l2 == bl and (lo > blo or (lo == blo and hi > bhi))):
            best, bl, blo, bhi = k, l2, lo, hi
    return best


@njit(cache=True)
def _bisect(X, T, tw, L, t, p, t2):
    """Split t = (a,b,c) across its longest edge (a,b) at node p into t = (a,p,c) and t2 = (p,b,c).

    Edge 0 of both children (the two halves of (a,b)) is left unpaired for the caller to join.
    """
    k = L[t]
    a, b, c = T[t, k], T[t, (k + 1) % 3], T[t, (k + 2) % 3]
    hb, hc = tw[3 * t + (k + 1) % 3], tw[3 * t + (k + 2) % 3]  # twins of (b,c) and (c,a)
    T[t, 0], T[t, 1], T[t, 2] = a, p, c
    T[t2, 0], T[t2, 1], T[t2, 2] = p, b, c
    tw[3 * t], tw[3 * t + 1], tw[3 * t + 2] = -1, 3 * t2 + 2, hc
    tw[3 * t2], tw[3 * t2 + 1], tw[3 * t2 + 2] = -1, hb, 3 * t + 1
    if hc >= 0:
        tw[hc] = 3 * t + 2
    if hb >= 0:
        tw[hb] = 3 * t2 + 1
    L[t] = _longest(X, T, t)
    L[t2] = _longest(X, T, t2)


@njit(cache=True)
def _refine_core(X0, T0, tw0, marked, cap_n, cap_m):
    n, m = X0.shape[0], T0.shape[0]
    X = np.empty((cap_n, 2))
    X[:n] = X0
    T = np.empty((cap_m, 3), np.int64)
    T[:m] = T0
    tw = np.full(3 * cap_m, -1, np.int64)
    tw[:3 * m] = tw0
    L = np.empty(cap_m, np.int64)
    for t in range(m):
        L[t] = _longest(X, T, t)
    parent = np.empty(cap_m, np.int64)
    parent[:m] = np.arange(m)
    is_marked = np.zeros(cap_m, np.bool_)  # cleared when that triangle is split; children start unmarked
    is_marked[marked] = True
    edge_nodes = np.empty((cap_n - n, 2), np.int64)
    stack = np.empty(cap_m, np.int64)  # longest-edge propagation path
    nn, nm, n_split, n_closure = n, m, 0, 0
    for t0 in marked:
        sp = 0
        while is_marked[t0]:
            if sp == 0:
                stack[0], sp = t0, 1
            t = stack[sp - 1]
            h = tw[3 * t + L[t]]
            if h >= 0 and L[h // 3] != h % 3:  # neighbour's longest edge is another one: refine it first
                stack[sp], sp = h // 3, sp + 1
                continue
            if nn == cap_n or nm + 2 > cap_m:
                return X, T, parent, edge_nodes, -1, -1, 0, 0
            a, b = T[t, L[t]], T[t, (L[t] + 1) % 3]
            X[nn] = 0.5 * (X[a] + X[b])
            edge_nodes[nn - n, 0], edge_nodes[nn - n, 1] = a, b
            u = h // 3
            for i in range(1 if h < 0 else 2):
                s = t if i == 0 else u
                n_split += 1
                if not is_marked[s]:
                    n_closure += 1
                is_marked[s] = False
                parent[nm] = parent[s]
                _bisect(X, T, tw, L, s, nn, nm)
                nm += 1
            if h >= 0:  # t=(a,p,..) meets u2=(p,a,..); t2=(p,b,..) meets u=(b,p,..)
                t2, u2 = nm - 2, nm - 1
                tw[3 * t], tw[3 * u2], tw[3 * t2], tw[3 * u] = 3 * u2, 3 * t, 3 * u, 3 * t2
            nn += 1
            sp -= 1  # the predecessor on the path now borders a child of t; re-check it
    return X, T, parent, edge_nodes, nn, nm, n_split, n_closure


@njit(cache=True)
def _midfill(S, edge_nodes, n):
    for i in range(edge_nodes.shape[0]):  # in creation order, so endpoints that are new nodes are already filled
        S[n + i] = 0.5 * (S[edge_nodes[i, 0]] + S[edge_nodes[i, 1]])


def _twins(T, n):
    """Half-edge 3t+k = (T[t,k], T[t,k+1]) -> index of the opposite half-edge, -1 on the boundary."""
    a, b = T.ravel(), T[:, [1, 2, 0]].ravel()
    key = np.minimum(a, b) * n + np.maximum(a, b)
    o = np.argsort(key)
    ks = key[o]
    s = np.flatnonzero(ks[1:] == ks[:-1])
    if (ks[2:] == ks[:-2]).any() or (a[o[s]] != b[o[s + 1]]).any():
        raise ValueError("mesh must be edge-manifold with consistent CCW orientation")
    tw = np.full(3 * len(T), -1, np.int64)
    tw[o[s]], tw[o[s + 1]] = o[s + 1], o[s]
    return tw


def refine(X, x, v, T, marked, elem=None, node=None):
    """Bisect every marked triangle across its longest material edge, propagating until conforming.

    X, x, v: (n,2) material coords, current positions, velocities. T: (m,3) CCW.
    marked: bool mask (m,) or integer element indices.
    elem: dict name -> (m, ...) array; children copy their parent's row (dtype kept).
    node: dict name -> (n, ...) array; a new node gets the average of its edge's two endpoints, like x and v
          (returned as float64). Averaging is exact for any field that is linear in X along the edge.
    Returns Refinement(X, x, v, T, elem, node, parent, edge_nodes, n_split, n_closure):
      parent (m_new,) original element index of each output element, edge_nodes (n_new-n, 2) endpoints of the
      edge each new node bisected, n_split triangle bisections, n_closure those of triangles not in `marked`
      (n_split - n_closure == number of marked triangles).
    """
    X = np.ascontiguousarray(X, float)
    T = np.ascontiguousarray(T, np.int64)
    n, m = len(X), len(T)
    marked = np.asarray(marked)
    idx = np.flatnonzero(marked) if marked.dtype == bool else np.unique(marked).astype(np.int64)
    tw = _twins(T, n)
    cap = 4 * len(idx) + 16
    while True:
        Xb, Tb, par, en, nn, nm, n_split, n_closure = _refine_core(X, T, tw, idx, n + cap, m + 2 * cap)
        if nn >= 0:
            break
        cap *= 2  # shortcut: restart with double room; only costs time when closure is unusually long
    parent, en = par[:nm], en[:nn - n]
    node = node or {}
    cols = [np.asarray(x, float), np.asarray(v, float)] + [np.asarray(a, float).reshape(n, -1) for a in node.values()]
    S = np.empty((nn, sum(c.shape[1] for c in cols)))
    S[:n] = np.hstack(cols)
    _midfill(S, en, n)
    parts = np.split(S, np.cumsum([c.shape[1] for c in cols])[:-1], axis=1)
    node_out = {k: p.reshape((nn,) + np.shape(a)[1:]) for (k, a), p in zip(node.items(), parts[2:])}
    elem_out = {k: np.asarray(a)[parent] for k, a in (elem or {}).items()}
    return Refinement(Xb[:nn].copy(), parts[0], parts[1], Tb[:nm].copy(), elem_out, node_out, parent, en,
                      n_split, n_closure)


def lumped_mass(X, T, rho):
    """rho * material area / 3 to each vertex (rho scalar or per element). Eroded elements count too: erosion keeps mass."""
    a = _signed_area(X, T) * rho / 3.0
    return np.bincount(T.ravel(), np.repeat(a, 3), len(X))


def relump(ref, rho, m_old, fixed_old):
    """Re-lump masses after `refine` and keep total momentum sum_i m_i v_i (all nodes) exactly unchanged.

    Midpoint velocities already conserve it for rho*A/3 lumping: a bisected triangle's A/3 * (v_a+v_b+v_c) is
    unchanged when v_p = (v_a+v_b)/2. So the correction only absorbs roundoff, or an m_old that was not
    rho*A/3. It is one uniform velocity shift over the free nodes whose mass changed (the refined patch): the
    smallest kinetic-energy change that stays local, so refining at a crack tip never nudges the far field.
    A midpoint is fixed only if both edge ends are fixed: grips stay rigid, and a free-fixed edge gives a free node.
    Fixed nodes keep their (prescribed) velocity. Returns masses m, velocities v, inverse masses w (0 if fixed).
    """
    n0 = len(m_old)
    m = lumped_mass(ref.X, ref.T, rho)
    fixed = list(np.asarray(fixed_old, bool))
    for a, b in ref.edge_nodes.tolist():
        fixed.append(fixed[a] and fixed[b])
    fixed = np.array(fixed, bool)
    v = ref.v.copy()
    dP = m_old @ v[:n0] - m @ v  # old nodes kept their velocities, so v[:n0] is the pre-refinement field
    patch = ~fixed & np.r_[m[:n0] != m_old, np.ones(len(m) - n0, bool)]
    if not patch.any():
        patch = ~fixed
    if patch.any():
        v[patch] += dP / m[patch].sum()
    return m, v, np.where(fixed, 0.0, 1.0 / m)


def edge_lengths_material(X, T):
    """(m,3) material length of local edge k = (T[k], T[k+1])."""
    return np.linalg.norm(X[T[:, [1, 2, 0]]] - X[T], axis=2)


def size_along(X, T, n):
    """Projected element width along unit direction n ((2,) or per element (m,2)): max_a X_a.n - min_a X_a.n."""
    p = np.einsum("mkd,md->mk", X[T], np.broadcast_to(n, (len(T), 2)))
    return p.max(1) - p.min(1)
