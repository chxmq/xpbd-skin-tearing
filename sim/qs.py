"""Quasi-static reference solver: projected Newton on the discrete membrane energy.

Element Hessians come from central differences of the analytic element gradient (6 DOFs/element,
vectorised over elements) and are projected to PSD; a backtracking line search keeps J > 0.
Same discrete energy as the XPBD solver, so it serves as the convergence reference (E1) and the
Newton baseline (E3). Damage is staggered: solve with frozen damage, update, repeat.
"""
import os

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from .material import energy_parts

# QS_STRICT=1: a staggered update that erodes elements never counts as converged, and a run never stops inside an
# unconverged load step. Off by default: the stored results were made without it.
STRICT = os.environ.get("QS_STRICT") == "1"


def may_stop(converged):
    """Whether a driver may apply its stop rule after this load step."""
    return converged or not STRICT


def strict_dir(out):
    """Output folder: strict runs never mix with the stored ones."""
    return out / "strict" if STRICT and out.name != "strict" else out


class QS:
    def __init__(self, X, T, A, pmat):
        self.X, self.T, self.A, self.p = X, T, A, pmat
        Dm = np.stack([X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]], axis=2)
        self.Dm_inv = np.linalg.inv(Dm)
        self.area = 0.5 * np.abs(np.linalg.det(Dm))
        dofs = np.stack([2 * T, 2 * T + 1], axis=2).reshape(-1, 6)  # [x0,y0,x1,y1,x2,y2]
        self.dofs = dofs
        self.rows = np.repeat(dofs, 6, axis=1).ravel()
        self.cols = np.tile(dofs, (1, 6)).ravel()

    # ---- element-level energy and gradient ----
    def _F(self, xl):  # xl (m,6)
        Ds = np.stack([xl[:, 2:4] - xl[:, 0:2], xl[:, 4:6] - xl[:, 0:2]], axis=2)
        return Ds @ self.Dm_inv

    def _eg(self, xl, s_m, s_f, alive):
        F = self._F(xl)
        F[~alive] = np.eye(2)  # an eroded element may collapse (J = 0); its terms are multiplied by zero below
        pm, pf, dm, df, J, _ = energy_parts(F, self.A, self.p)
        e = self.area * (s_m * pm + (s_f * pf).sum(1)) * alive
        Pk = s_m[:, None, None] * dm + (s_f[:, :, None, None] * df).sum(1)
        H = (self.area * alive)[:, None, None] * (Pk @ self.Dm_inv.transpose(0, 2, 1))
        g = np.empty_like(xl)
        g[:, 2:4], g[:, 4:6] = H[:, :, 0], H[:, :, 1]
        g[:, 0:2] = -g[:, 2:4] - g[:, 4:6]
        bad = alive & (J <= 0)
        return e, g, bad

    def energy_grad(self, x, s_m, s_f, alive):
        xl = x.ravel()[self.dofs]
        e, g, bad = self._eg(xl, s_m, s_f, alive)
        G = np.zeros(x.size)
        np.add.at(G, self.dofs.ravel(), g.ravel())
        return (np.inf if bad.any() else e.sum()), G

    def hessian(self, x, s_m, s_f, alive, delta=1e-6, project=True):
        xl = x.ravel()[self.dofs]
        m = len(xl)
        Ke = np.empty((m, 6, 6))
        for k in range(6):
            xp, xm = xl.copy(), xl.copy()
            xp[:, k] += delta; xm[:, k] -= delta
            Ke[:, :, k] = (self._eg(xp, s_m, s_f, alive)[1] - self._eg(xm, s_m, s_f, alive)[1]) / (2 * delta)
        Ke = 0.5 * (Ke + Ke.transpose(0, 2, 1))
        if project:  # PSD projection (robust far from equilibrium, slows the final convergence)
            w, V = np.linalg.eigh(Ke)
            Ke = (V * np.maximum(w, 0.0)[:, None, :]) @ V.transpose(0, 2, 1)
        n = x.size
        return sp.csr_matrix((Ke.ravel(), (self.rows, self.cols)), shape=(n, n))

    # ---- Newton solve with Dirichlet DOFs ----
    def solve(self, x, fixed, s_m, s_f, alive, tol=1e-7, maxit=40):
        """Newton with exact (FD) Hessian; falls back to the PSD-projected Hessian when the exact one
        does not give a descent direction. Converged when the free-DOF force residual is below
        tol * (total internal force magnitude). x: (n,2) with fixed DOFs at their targets."""
        x = x.copy()
        # nodes no longer attached to any live element are frozen (orphans after erosion)
        live = alive & ((s_m > 1e-9) | (s_f > 1e-9).any(1))
        attached = np.zeros(len(x), bool)
        attached[self.T[live].ravel()] = True
        free = ~fixed & np.repeat(attached, 2)
        e, g = self.energy_grad(x, s_m, s_f, alive)
        if not free.any():  # nothing to solve, e.g. every element eroded
            return x, 0, bool(np.isfinite(e))
        for it in range(maxit):
            fscale = max(np.abs(g).sum(), 1e-12)
            res = np.abs(g[free]).max()
            if res < tol * fscale and np.isfinite(e):  # e = inf: a live element is inverted
                return x, it, True
            dx = np.zeros(x.size)
            for project in (False, True):
                K = self.hessian(x, s_m, s_f, alive, project=project)[free][:, free]
                K = K + sp.identity(K.shape[0]) * 1e-9 * K.diagonal().max()  # tiny shift: nearly-failed elements
                dx[free] = -spsolve(K.tocsc(), g[free])
                if np.all(np.isfinite(dx)) and g @ dx < 0:
                    break
            t = 1.0
            while t > 1e-6:
                xn = (x.ravel() + t * dx).reshape(x.shape)
                en, gn = self.energy_grad(xn, s_m, s_f, alive)
                # Armijo on energy; near convergence energy differences hit round-off, so also
                # accept a step that reduces the force residual while energy is unchanged to 1e-12.
                if en <= e + 1e-4 * t * (g @ dx) or (abs(en - e) <= 1e-12 * abs(e) and np.abs(gn[free]).max() < res):
                    break
                t *= 0.5
            if t <= 1e-6:
                return x, it, False
            x, e, g = xn, en, gn
        return x, maxit, bool(np.isfinite(e) and np.abs(g[free]).max() < tol * max(np.abs(g).sum(), 1e-12))

    def element_F(self, x):
        return self._F(x.ravel()[self.dofs])

    def internal_force(self, x, s_m, s_f, alive):
        return self.energy_grad(x, s_m, s_f, alive)[1].reshape(-1, 2)
