"""Compiled backward Euler for interactive rates: the incremental potential of sim/fem_implicit.py (scheme "be"; same
elements, lumped masses, energy, frozen damage factors, one damage update after the step), solved by Newton with the analytic
element tangents of sim/fem_explicit.py and a banded Cholesky factorisation in Numba. No sparse-matrix library in the loop.

Differences from fem_implicit: when the stiffness is not positive definite a multiple of the mass matrix is added until it is
(fem_implicit projects the element matrices), and step(iters=k) can repeat solve and damage update at fixed time, up to k times, until
the damage stops changing (as the quasi-static solver), instead of updating it once. tests/test_fem_fast.py compares the two. st.newton, st.n_fail (steps that did not converge) and st.n_shift count what happened.
"""
import numpy as np
import scipy.sparse as sp
from numba import njit
from scipy.sparse.csgraph import reverse_cuthill_mckee

from sim.fem_explicit import _mat, _tangent_ws
from sim.xpbd import _term, element_F


@njit(cache=True)
def _energy(x, xhat, w, mass, eq, T, Dm_inv, area, A, s_m, s_f, alive, mu, k1, k2, kap, g):
    """Phi = w/2 |x - xhat|_M^2 + U and its gradient g on the free DOFs (eq: DOF -> equation, -1 fixed); (inf, 0) when a live
    element is inverted. Returns (Phi, sum of the absolute elastic and inertia forces)."""
    F, P, Q = np.empty((2, 2)), np.empty((2, 2)), np.empty((2, 2))
    g[:] = 0.0
    U = scale = 0.0
    for e in range(T.shape[0]):
        if not alive[e]:
            continue
        i0, i1, i2 = T[e, 0], T[e, 1], T[e, 2]
        D = Dm_inv[e]
        for r in range(2):
            d1, d2 = x[i1, r] - x[i0, r], x[i2, r] - x[i0, r]
            F[r, 0], F[r, 1] = d1 * D[0, 0] + d2 * D[1, 0], d1 * D[0, 1] + d2 * D[1, 1]
        if F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0] <= 0.0:
            return np.inf, 0.0
        Q[:] = 0.0
        for k in range(3):
            s = s_m[e] if k == 0 else s_f[e, k - 1]
            if s != 0.0:
                psi, _ = _term(F, A[e], k, mu, k1, k2, kap, P)
                U += s * area[e] * psi
                for r in range(2):
                    for c in range(2):
                        Q[r, c] += s * P[r, c]
        for r in range(2):
            g1 = area[e] * (Q[r, 0] * D[0, 0] + Q[r, 1] * D[0, 1])
            g2 = area[e] * (Q[r, 0] * D[1, 0] + Q[r, 1] * D[1, 1])
            scale += abs(g1) + abs(g2) + abs(g1 + g2)
            for n, v in ((i0, -g1 - g2), (i1, g1), (i2, g2)):
                if eq[n, r] >= 0:
                    g[eq[n, r]] += v
    for n in range(x.shape[0]):
        for r in range(2):
            if eq[n, r] >= 0:
                d = x[n, r] - xhat[n, r]
                U += 0.5 * w * mass[n] * d * d
                g[eq[n, r]] += w * mass[n] * d
                scale += abs(w * mass[n] * d)
    return U, scale


@njit(cache=True, fastmath=True)
def _factor(K, n, b):
    """Banded Cholesky in place; K[j, k] = K_(j+k, j), k = 0..b. False if a pivot is not positive."""
    for j in range(n):
        p = K[j, 0]
        if not p > 0.0:
            return False
        p = 1.0 / np.sqrt(p)
        for k in range(b + 1):
            K[j, k] *= p
        for k in range(1, min(b, n - 1 - j) + 1):
            c = K[j, k]
            if c != 0.0:
                for l in range(b + 1 - k):
                    K[j + k, l] -= c * K[j, k + l]
    return True


@njit(cache=True, fastmath=True)
def _back(K, n, b, r):
    """Solve L L^T y = r in place."""
    for j in range(n):
        r[j] *= 1.0 / K[j, 0]
        for k in range(1, min(b, n - 1 - j) + 1):
            r[j + k] -= K[j, k] * r[j]
    for j in range(n - 1, -1, -1):
        s = r[j]
        for k in range(1, min(b, n - 1 - j) + 1):
            s -= K[j, k] * r[j + k]
        r[j] = s / K[j, 0]


@njit(cache=True)
def _stiffness(x, w, mass, eq, T, Dm_inv, area, A, s_m, s_f, alive, mu, k1, k2, kap, K):
    F, G = np.empty((2, 2)), np.empty((3, 2))
    H, H1, W = np.empty((4, 4)), np.empty((4, 4)), np.empty((5, 4))
    K[:] = 0.0
    for e in range(T.shape[0]):
        if not alive[e]:
            continue
        D = Dm_inv[e]
        i0, i1, i2 = T[e, 0], T[e, 1], T[e, 2]
        for r in range(2):
            d1, d2 = x[i1, r] - x[i0, r], x[i2, r] - x[i0, r]
            F[r, 0], F[r, 1] = d1 * D[0, 0] + d2 * D[1, 0], d1 * D[0, 1] + d2 * D[1, 1]
        _tangent_ws(F, A[e], s_m[e], s_f[e, 0], s_f[e, 1], mu, k1, k2, kap, H, False, W, H1)
        for j in range(2):
            G[1, j], G[2, j] = D[0, j], D[1, j]
            G[0, j] = -D[0, j] - D[1, j]
        for a in range(3):
            for i in range(2):
                p = eq[T[e, a], i]
                if p < 0:
                    continue
                for c in range(3):
                    for k in range(2):
                        q = eq[T[e, c], k]
                        if q < 0 or q > p:
                            continue
                        v = 0.0
                        for j in range(2):
                            for l in range(2):
                                v += G[a, j] * H[2 * i + j, 2 * k + l] * G[c, l]
                        K[q, p - q] += area[e] * v
    for n in range(x.shape[0]):
        for r in range(2):
            if eq[n, r] >= 0:
                K[eq[n, r], 0] += w * mass[n]


@njit(cache=True)
def _step(xo, vo, x, v, warm, x_end, dt, mass, eq, T, Dm_inv, area, A, s_m, s_f, alive, mu, k1, k2, kap, K, g, gn, dx, tol, maxit):
    """One backward-Euler step from (xo, vo) into (x, v); warm: x holds the start of the iteration (the solution for the previous
    damage). Returns (Newton iterations, converged, mass shifts used)."""
    n, b, w = K.shape[0], K.shape[1] - 1, 1.0 / (dt * dt)
    xhat = xo + dt * vo
    s = 1.0
    while True:                                   # start: prediction, damped until no element is inverted
        if not warm:
            for i in range(x.shape[0]):
                for r in range(2):
                    x[i, r] = x_end[i, r] if eq[i, r] < 0 else xo[i, r] + s * (xhat[i, r] - xo[i, r])
        e, fs = _energy(x, xhat, w, mass, eq, T, Dm_inv, area, A, s_m, s_f, alive, mu, k1, k2, kap, g)
        if np.isfinite(e) or s == 0.0 or warm:
            break
        s = 0.5 * s if s > 0.2 else 0.0
    ok, it, shifts = False, 0, 0
    xt = x.copy()
    while np.isfinite(e):
        if np.abs(g).max() <= tol * fs + 1e-10:   # N/mm; the floor ends the iteration of an unloaded, torn sheet
            ok = True
            break
        if it == maxit:
            break
        it += 1
        shift = 0.0
        while True:
            _stiffness(x, w * (1.0 + shift), mass, eq, T, Dm_inv, area, A, s_m, s_f, alive, mu, k1, k2, kap, K)
            if _factor(K, n, b):
                break
            shift = 10.0 * shift + 1.0            # in units of the mass term
            shifts += 1
        for i in range(n):
            dx[i] = -g[i]
        _back(K, n, b, dx)
        slope, t, found = 0.0, 1.0, False
        for i in range(n):
            slope += g[i] * dx[i]
        gmax = np.abs(g).max()
        while t > 1e-6:
            for i in range(x.shape[0]):
                for r in range(2):
                    xt[i, r] = x[i, r] + t * dx[eq[i, r]] if eq[i, r] >= 0 else x[i, r]
            en, fn = _energy(xt, xhat, w, mass, eq, T, Dm_inv, area, A, s_m, s_f, alive, mu, k1, k2, kap, gn)
            if np.isfinite(en) and (en <= e + 1e-4 * t * slope or (abs(en - e) <= 1e-12 * abs(e) and np.abs(gn).max() < gmax)):
                found = True
                break
            t *= 0.5
        if not found:
            break
        x[:], e, fs, g[:] = xt, en, fn, gn
    for i in range(x.shape[0]):
        for r in range(2):
            v[i, r] = (x[i, r] - xo[i, r]) / dt
    return it, ok, shifts


class FastBE:
    """Stepper on a sim/xpbd.make_state state (as fem_implicit.Implicit)."""

    def __init__(self, st, pmat, tol=1e-7, maxit=30):
        self.st, self.mat, self.tol, self.maxit = st, _mat(pmat), tol, maxit
        nn = len(st.x)
        i = np.repeat(st.T, 3, axis=1).ravel()
        j = np.tile(st.T, (1, 3)).ravel()
        order = np.asarray(reverse_cuthill_mckee(sp.csr_matrix((np.ones(len(i)), (i, j)), shape=(nn, nn)), symmetric_mode=True))
        fixed = st.fixed if st.fixed.ndim == 2 else np.repeat(st.fixed[:, None], 2, 1)
        self.eq = np.full((nn, 2), -1)
        free = ~fixed[order].ravel()
        dof = (2 * order[:, None] + np.arange(2)).ravel()[free]
        self.eq.ravel()[dof] = np.arange(len(dof))
        q = self.eq[st.T].reshape(len(st.T), 6)
        lo = np.where(q >= 0, q, len(dof)).min(1)
        b = int(np.max(np.where(q.max(1) >= 0, q.max(1) - lo, 0)))
        n = len(dof)
        self.K, self.g, self.gn, self.dx = np.zeros((n, b + 1)), np.zeros(n), np.zeros(n), np.zeros(n)
        st.t, st.steps, st.newton, st.n_fail, st.n_shift, st.solves, st.n_cap = 0.0, 0, 0, 0, 0, 0, 0

    def step(self, dmg, dt, x_end, update=True, iters=1):
        """One step; returns (Newton iterations, all solves converged)."""
        st, xo, vo, x_end = self.st, self.st.x.copy(), self.st.v.copy(), np.ascontiguousarray(x_end, float)
        it, ok = 0, True
        for k in range(iters):
            self.fac = dmg.factors()                       # damage of this solve (for reactions at the end of the step)
            n, c, sh = _step(xo, vo, st.x, st.v, k > 0, x_end, dt, st.mass, self.eq, st.T, st.Dm_inv, st.area, st.A, *self.fac,
                             *self.mat, self.K, self.g, self.gn, self.dx, self.tol, self.maxit)
            it, ok, st.n_shift, st.solves = it + n, ok and c, st.n_shift + sh, st.solves + 1
            if not update:
                break
            d0 = dmg.d_f.copy()
            if dmg.update(element_F(st), st.area, dt) == 0 and np.abs(dmg.d_f - d0).max() < 1e-3:
                break
        else:
            st.n_cap += 1                                  # the damage was still changing after iters solves
        st.t += dt
        st.steps += 1
        st.newton += it
        st.n_fail += not ok
        return it, ok
