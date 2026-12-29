"""Implicit dynamic finite elements for the GOH membrane: backward Euler and the trapezoidal rule as incremental
potentials, solved by Newton.

Same discretisation as sim/fem_explicit.py and sim/xpbd.py: linear triangles, lumped masses rho * area / 3 per node
(xpbd.make_state), energy U(x; d) = sum_e area_e (s_m psi_m + sum_i s_f,i psi_f,i) and its gradient from sim/qs.QS,
damage factors from sim/damage_nb. One step n -> n + 1 of size dt, fixed DOFs at their targets at t_{n+1}, damage d_n
frozen during the step; the free DOFs minimise
    Phi(x) = w/2 |x - xhat|_M^2 + U(x; d_n)
  backward Euler ("be"):  w = 1/dt^2,  xhat = x_n + dt v_n,                    v_{n+1} = (x_{n+1} - x_n) / dt
  trapezoidal ("trap", Newmark beta = 1/4, gamma = 1/2):  w = 4/dt^2,  xhat = x_n + dt v_n + dt^2/4 a_n,
        a* = w (x_{n+1} - xhat) = f(x_{n+1}; d_n) / m at convergence,  v_{n+1} = v_n + dt/2 (a_n + a*)
then d_{n+1} is updated from F(x_{n+1}) (damage_nb, the routine the explicit and XPBD solvers call after each step),
and for "trap" a_{n+1} = f(x_{n+1}; d_{n+1}) / m is re-evaluated with the updated damage (as the explicit solver
re-evaluates its forces), never carried over from a*.
Backward Euler removes energy (numerical damping that grows with dt omega); the trapezoidal rule conserves it for a
linear system and only approximately for the exponential fibres.

Newton: element energy and gradient of sim/qs.QS; element Hessians area B^T AA B from the analytic tangent
AA = d2 psi / dF dF of the damaged element (sim/fem_explicit.tangent, slack fibres without stiffness), symmetrised,
PSD-projected and assembled as QS.hessian (whose finite differences, step 1e-6 mm, smear the tension-only kink of the
fibres when the displacements of a step are of that size, as near rest), plus the diagonal inertia term w M; exact
Hessian first, the PSD-projected one when the exact one gives no descent direction; backtracking Armijo line search
as QS.solve. U is +inf when a live element has J <= 0, so an accepted state never
holds an inverted live element (unlike XPBD, which counts skipped inverted elements, inversion is excluded here by
construction; trial points rejected for it are counted instead). Converged when
    max |dPhi/dx| over free DOFs < tol * (sum |dU/dx| + sum |w M (x - xhat)|).
Start: x_n + s (xhat - x_n) on the free DOFs, fixed DOFs at their targets, for the first s in 1, 1/2, 1/4, 1/8, 0 that
gives a finite energy. A step that does not converge in maxit iterations, or whose line search stalls, keeps its last
(valid) iterate, is counted in st.n_fail, and the run continues; no adaptive sub-stepping (default refine = 0).
Option refine = k > 0: such a step is solved again from its start as two half steps (fixed DOFs at the mid-point
target 0.5 (x_n + x_end), same scheme and Newton), and each half that fails is halved again, down to dt / 2^k; damage
stays frozen over the whole step and is updated once at its end, so the damage-update times do not change. The step
then counts as non-converged only if a part at depth k still fails (residual: the largest of those); st.n_refined
counts the halved steps and st.refine_log holds (end time, residual of the first solve, converged after halving).

External work per step, consistent with each scheme's discrete energy identity: backward Euler R_{n+1} . (y_{n+1} - y_n),
trapezoidal (R_n + R_{n+1})/2 . (y_{n+1} - y_n), R = dU/dx on the fixed DOFs (the support reaction).
"""
import numpy as np
import scipy.sparse as sp
from numba import njit
from scipy.sparse.linalg import spsolve

from sim.fem_explicit import _tangent_ws
from sim.qs import QS
from sim.xpbd import element_F

TOL = 1e-7
MAXIT = 50
SCHEMES = ("be", "trap")


@njit(cache=True)
def _element_K(x, T, Dm_inv, area, A, s_m, s_f, alive, mu, k1, k2, kap, Ke):
    """Ke (m,6,6) = area B^T AA B, DOFs (x0, y0, x1, y1, x2, y2); zero for eroded elements."""
    F, G = np.empty((2, 2)), np.empty((3, 2))
    H, H1, W, B = np.empty((4, 4)), np.empty((4, 4)), np.empty((5, 4)), np.zeros((4, 6))
    for e in range(T.shape[0]):
        Ke[e] = 0.0
        if not alive[e]:
            continue
        i0, i1, i2 = T[e, 0], T[e, 1], T[e, 2]
        D = Dm_inv[e]
        for r in range(2):
            d1, d2 = x[i1, r] - x[i0, r], x[i2, r] - x[i0, r]
            F[r, 0] = d1 * D[0, 0] + d2 * D[1, 0]
            F[r, 1] = d1 * D[0, 1] + d2 * D[1, 1]
        _tangent_ws(F, A[e], s_m[e], s_f[e, 0], s_f[e, 1], mu, k1, k2, kap, H, False, W, H1)
        for j in range(2):  # grad N_a: node 0 = -(rows 0 + 1 of Dm_inv), nodes 1, 2 = its rows
            G[1, j], G[2, j] = D[0, j], D[1, j]
            G[0, j] = -D[0, j] - D[1, j]
        for a in range(3):  # dF_ij / dx_(a,i) = G[a, j], F flattened 2 i + j
            for i in range(2):
                for j in range(2):
                    B[2 * i + j, 2 * a + i] = G[a, j]
        for p in range(6):
            for q in range(6):
                v = 0.0
                for k in range(4):
                    for l in range(4):
                        v += B[k, p] * H[k, l] * B[l, q]
                Ke[e, p, q] = area[e] * v


class Implicit:
    """Implicit stepper on a sim/xpbd.make_state state `st` (positions, velocities, masses, fixed DOFs are shared).
    dmg: a damage_nb.DamageNB (its factors give the starting acceleration of the trapezoidal rule)."""

    def __init__(self, st, pmat, dmg, scheme="be", tol=TOL, maxit=MAXIT, refine=0):
        assert scheme in SCHEMES
        self.st, self.pmat, self.scheme, self.tol, self.maxit, self.refine = st, pmat, scheme, tol, maxit, refine
        self.qs = QS(st.X, st.T, st.A, pmat)
        self.m2 = np.repeat(st.mass, 2)
        self.free = ~st.fixed.ravel()
        n = st.x.size  # CSR pattern of the assembled stiffness; element entries are summed into it with bincount
        ukey, self._inv = np.unique(self.qs.rows.astype(np.int64) * n + self.qs.cols, return_inverse=True)
        r, self._indices = np.divmod(ukey, n)
        self._indptr = np.searchsorted(r, np.arange(n + 1))
        st.acc = np.zeros_like(st.x)
        st.t, st.steps, st.newton, st.newton_max, st.n_fail, st.n_rejected, st.n_projected = 0.0, 0, 0, 0, 0, 0, 0
        st.res_fail_max, st.n_inverted, st.Wd, st.fail_log = 0.0, 0, 0.0, []
        st.n_refined, st.refine_log = 0, []
        g = self.qs.energy_grad(st.x, *dmg.factors())[1]
        st.gU = g
        if scheme == "trap":
            st.acc[:] = self._acc(g)

    def hessian(self, x, s_m, s_f, alive, project=True):
        """Assembled stiffness d2U/dx2 (2n x 2n, CSR), optionally PSD-projected per element (as QS.hessian)."""
        st, p = self.st, self.pmat
        Ke = np.empty((len(st.T), 6, 6))
        _element_K(np.ascontiguousarray(x), st.T, st.Dm_inv, st.area, st.A, np.ascontiguousarray(s_m, float),
                   np.ascontiguousarray(s_f, float), np.ascontiguousarray(alive), p["mu"], p["k1"], p["k2"],
                   p["kappa"], Ke)
        Ke = 0.5 * (Ke + Ke.transpose(0, 2, 1))
        if project:
            w, V = np.linalg.eigh(Ke)
            Ke = (V * np.maximum(w, 0.0)[:, None, :]) @ V.transpose(0, 2, 1)
        data = np.bincount(self._inv, Ke.ravel(), minlength=len(self._indices))
        return sp.csr_matrix((data, self._indices, self._indptr), shape=(x.size, x.size))

    def _acc(self, g):
        return np.where(self.free, -g / self.m2, 0.0).reshape(-1, 2)

    def phi(self, x, xhat, mw, fac):
        """(Phi, dPhi/dx, dU/dx, force scale) at x (n,2)."""
        with np.errstate(all="ignore"):
            e, g = self.qs.energy_grad(x, *fac)
        d = x.ravel() - xhat
        gi = mw * d
        return e + 0.5 * gi @ d, g + gi, g, np.abs(g).sum() + np.abs(gi).sum()

    def minimise(self, x, xhat, w, fac):
        """Newton on Phi from x (n,2; fixed DOFs at their targets, finite energy). Returns (x, iterations, converged,
        relative residual, dU/dx at x)."""
        free, st = self.free, self.st
        mw = np.where(free, w * self.m2, 0.0)
        xhat = xhat.ravel()
        Mf = sp.diags(mw[free])
        e, G, g, fs = self.phi(x, xhat, mw, fac)
        for it in range(self.maxit + 1):
            res = np.abs(G[free]).max() / max(fs, 1e-300)
            if res < self.tol:
                return x, it, True, res, g
            if it == self.maxit:
                break
            dx = np.zeros(x.size)
            for project in (False, True):
                K = self.hessian(x, *fac, project=project)[free][:, free] + Mf
                dx[free] = -spsolve(K.tocsc(), G[free])
                if np.all(np.isfinite(dx)) and G @ dx < 0:
                    break
            st.n_projected += project
            t, ok = 1.0, False
            while t > 1e-6:
                xn = (x.ravel() + t * dx).reshape(x.shape)
                en, Gn, gn, fsn = self.phi(xn, xhat, mw, fac)
                if not np.isfinite(en):
                    st.n_rejected += 1
                elif en <= e + 1e-4 * t * (G @ dx) or (abs(en - e) <= 1e-12 * abs(e)
                                                       and np.abs(Gn[free]).max() < np.abs(G[free]).max()):
                    ok = True
                    break
                t *= 0.5
            if not ok:
                return x, it, False, res, g
            x, e, G, g, fs = xn, en, Gn, gn, fsn
        return x, self.maxit, False, res, g

    def _advance(self, fac, dt, x_end, depth=0):
        """Solve one step of size dt with frozen damage factors fac from the current state and store x, v, the work
        and dU/dx (st.gU); a failed solve with depth < refine is replaced by two half steps (see module docstring).
        Returns (Newton iterations, converged, relative residual)."""
        st, free = self.st, self.free
        x_n, v_n = st.x.copy(), st.v.copy()
        if self.scheme == "be":
            w, xhat = 1.0 / dt ** 2, x_n + dt * v_n
        else:
            w, xhat = 4.0 / dt ** 2, x_n + dt * v_n + 0.25 * dt ** 2 * st.acc
        fx = st.fixed
        for s in (1.0, 0.5, 0.25, 0.125, 0.0):
            x0 = np.where(fx, x_end, x_n + s * (xhat - x_n))
            if np.isfinite(self.qs.energy_grad(x0, *fac)[0]):
                x, it, ok, res, g = self.minimise(x0, xhat, w, fac)
                break
        else:
            if depth == self.refine:
                raise RuntimeError("no admissible starting point: the fixed DOFs invert an element")
            it, ok, res = 0, False, np.inf   # half steps may still be admissible
        if not ok and depth < self.refine:
            parts = [self._advance(fac, 0.5 * dt, x_m, depth + 1) for x_m in (0.5 * (x_n + x_end), x_end)]
            conv = parts[0][1] and parts[1][1]
            if depth == 0:
                st.n_refined += 1
                st.refine_log.append((st.t + dt, float(res), conv))  # (end time, first-solve residual, converged)
            return it + parts[0][0] + parts[1][0], conv, 0.0 if conv else max(q[2] for q in parts if not q[1])
        st.x[:] = x
        R_old = st.gU
        if self.scheme == "be":
            st.v[:] = (x - x_n) / dt
            dW = (np.where(~free, g, 0.0) * (x - x_n).ravel()).sum()
        else:
            a_star = np.where(fx, 0.0, w * (x - xhat.reshape(x.shape)))
            st.v[:] = np.where(fx, (x_end - x_n) / dt, v_n + 0.5 * dt * (st.acc + a_star))
            dW = (np.where(~free, 0.5 * (g + R_old), 0.0) * (x - x_n).ravel()).sum()
        st.Wd += dW
        st.gU = g
        if self.scheme == "trap" and depth:  # start acceleration of the next half step (damage frozen)
            st.acc[:] = self._acc(g)
        return it, ok, res

    def step(self, dmg, dt, x_end, update=True):
        """One step of size dt; fixed DOFs end at x_end (n,2). update: damage update from the end-of-step positions.
        Returns (Newton iterations, converged); the iterations of a halved step include its first solve and all
        parts."""
        st = self.st
        it, ok, res = self._advance(dmg.factors(), dt, x_end)
        x = st.x
        F = element_F(st)
        J = F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0]
        st.n_inverted += int((dmg.alive & (J <= 0)).sum())  # zero by construction (see module docstring)
        if update:
            dmg.update(F, st.area, dt)
            st.gU = self.qs.energy_grad(x, *dmg.factors())[1]
        if self.scheme == "trap":
            st.acc[:] = self._acc(st.gU)
        st.t += dt
        st.steps += 1
        st.newton += it
        st.newton_max = max(st.newton_max, it)
        if not ok:
            st.n_fail += 1
            st.res_fail_max = max(st.res_fail_max, float(res))
            st.fail_log.append((st.t, float(res), it))  # (end time of the step, relative residual, iterations)
        return it, ok


def energies(st, dmg, sol):
    """(U, K) per unit thickness; K over free DOFs only (as experiments/e3_xpbd.py)."""
    U = sol.qs.energy_grad(st.x, *dmg.factors())[0]
    return U, 0.5 * float((st.mass[:, None] * st.v ** 2 * ~st.fixed).sum())
