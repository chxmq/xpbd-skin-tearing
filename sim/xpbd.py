"""XPBD solver for the anisotropic incompressible GOH membrane ("small steps").

Each frame is split into n_sub substeps; each substep does one Gauss-Seidel sweep over the
constraints with lambdas reset to zero (Macklin et al. 2019). Per alive element there is one
energy constraint per term k in {matrix, fibre 0, fibre 1}:
    C_k = sqrt(2 psi_k(F)),  alpha_k = 1 / (area * s_k),
so 0.5 C_k^2 / alpha_k = area * s_k * psi_k reproduces sim/material.energy_parts exactly.
Everything is per unit thickness: masses rho*area/3 per node (t/mm), forces N/mm.

Two modes (same code, different parameters):
- verification: physical sim/material.GOH_SKIN, rho = 1.1e-9 t/mm^3, smooth boundary loading slow
  enough that kinetic energy < 1% of internal energy (check with `energies`). The error of the
  one-sweep fixed point scales with dt_sub / h: E1 measured ~1.5% at dt_sub = 8e-7 s * h[mm] and
  < 0.4% at 4e-7 s * h[mm] (uniaxial, stretch <= 1.5).
- interactive: fixed frame dt (e.g. 1/60 s) and an n_sub that fits the time budget. With physical
  skin stiffness this is NOT usable: dt_sub is 100x too large and the solve diverges (E1). Masses scaled by
  (dt_sub / (4e-7 s * h[mm]))^2 restore the error and the stability above; waves are then slower by the square
  root of that factor, so fast loading and running cracks are no longer quasi-static.

Option coupled=True (default off): the (up to) three constraints of an element are solved together,
d lambda = -(J W J^T + alpha_tilde)^-1 (c + alpha_tilde lambda), a 3x3 SPD solve per element. This is one
Gauss-Newton step on the element's incremental potential (Woodbury): it differs from a Newton block step
only by the curvature term sum_k lambda_k grad^2 C_k, which needs Hessians and can be indefinite.

Damage coupling: s_m (m,), s_f (m,2), alive (m,) are frozen during a call to
`step`. To update damage between substeps call `step(..., dt=dt_sub, n_sub=1)` in a loop and
read `element_F(state)` in between; per-call overhead is a few microseconds.
"""
from types import SimpleNamespace

import numpy as np
from numba import njit

from sim.material import energy_parts

PSI_EPS = 1e-14  # MPa; below this the gradient of sqrt(2 psi) is 0/0 (rest state)
S_MIN = 1e-6     # stiffness factors below this are treated as fully damaged


@njit(cache=True, inline="always")
def _term(F, a, k, mu, k1, k2, kap, P):
    """psi_k(F) and P = d psi_k / dF (written into P) for term k (0 matrix, 1/2 fibre family).
    Scalar port of material.energy_parts. Returns (psi, J); psi = 0 when J <= 0."""
    J = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
    P[:] = 0.0
    if J <= 0.0:
        return 0.0, J
    iJ3 = 1.0 / (J * J * J)
    I1 = F[0, 0] ** 2 + F[0, 1] ** 2 + F[1, 0] ** 2 + F[1, 1] ** 2 + 1.0 / (J * J)
    # dI1/dF = 2F - 2 F^-T / J^2, F^-T = cof(F) / J
    d00 = 2.0 * F[0, 0] - 2.0 * F[1, 1] * iJ3
    d01 = 2.0 * F[0, 1] + 2.0 * F[1, 0] * iJ3
    d10 = 2.0 * F[1, 0] + 2.0 * F[0, 1] * iJ3
    d11 = 2.0 * F[1, 1] - 2.0 * F[0, 0] * iJ3
    if k == 0:
        c = 0.5 * mu
        P[0, 0], P[0, 1], P[1, 0], P[1, 1] = c * d00, c * d01, c * d10, c * d11
        if k2 < 0.0:  # rubber: C2 = -k2, I2 = tr C / J^2 + J^2 (sim/material.py)
            j2, trC = J * J, I1 - 1.0 / (J * J)
            a, b = -2.0 * k2 / j2, -2.0 * k2 * (j2 - trC / j2) / J   # dI2/dF = 2 F / J^2 + 2 (J^2 - tr C / J^2) cof(F) / J
            P[0, 0] += a * F[0, 0] + b * F[1, 1]
            P[0, 1] += a * F[0, 1] - b * F[1, 0]
            P[1, 0] += a * F[1, 0] - b * F[0, 1]
            P[1, 1] += a * F[1, 1] + b * F[0, 0]
            return c * (I1 - 3.0) - k2 * (trC / j2 + j2 - 3.0), J
        return c * (I1 - 3.0), J
    a0, a1 = a[k - 1, 0], a[k - 1, 1]
    fa0 = F[0, 0] * a0 + F[0, 1] * a1
    fa1 = F[1, 0] * a0 + F[1, 1] * a1
    E = kap * I1 + (1.0 - 3.0 * kap) * (fa0 * fa0 + fa1 * fa1) - 1.0
    if E <= 0.0:  # tension-only fibres
        return 0.0, J
    ex = np.exp(min(k2 * E * E, 60.0))  # same cap as material.energy_parts (E > 21 only)
    c = mu * k1 * E * ex
    b = 2.0 * (1.0 - 3.0 * kap)
    P[0, 0] = c * (kap * d00 + b * fa0 * a0)
    P[0, 1] = c * (kap * d01 + b * fa0 * a1)
    P[1, 0] = c * (kap * d10 + b * fa1 * a0)
    P[1, 1] = c * (kap * d11 + b * fa1 * a1)
    return mu * k1 / (2.0 * k2) * (ex - 1.0), J


@njit(cache=True, inline="always")  # inlined + whole arrays: avoids per-call array views
def _constraint(x, T, Dm_inv, A, e, k, mu, k1, k2, kap, F, P, g):
    """C_k = sqrt(2 psi_k) of element e and its node gradients g (3,2). Returns (C, J);
    C = 0 (g not set) when J <= 0 or psi_k < PSI_EPS."""
    i0, i1, i2 = T[e, 0], T[e, 1], T[e, 2]
    D = Dm_inv[e]
    d1x, d1y = x[i1, 0] - x[i0, 0], x[i1, 1] - x[i0, 1]
    d2x, d2y = x[i2, 0] - x[i0, 0], x[i2, 1] - x[i0, 1]
    F[0, 0] = d1x * D[0, 0] + d2x * D[1, 0]
    F[0, 1] = d1x * D[0, 1] + d2x * D[1, 1]
    F[1, 0] = d1y * D[0, 0] + d2y * D[1, 0]
    F[1, 1] = d1y * D[0, 1] + d2y * D[1, 1]
    psi, J = _term(F, A[e], k, mu, k1, k2, kap, P)
    if J <= 0.0 or psi < PSI_EPS:
        return 0.0, J
    C = np.sqrt(2.0 * psi)
    for i in range(2):  # d psi/d Ds = P Dm_inv^T; columns are nodes 1 and 2
        g[1, i] = (P[i, 0] * D[0, 0] + P[i, 1] * D[0, 1]) / C
        g[2, i] = (P[i, 0] * D[1, 0] + P[i, 1] * D[1, 1]) / C
        g[0, i] = -g[1, i] - g[2, i]
    return C, J


@njit(cache=True)
def _substeps(x, v, w, T, Dm_inv, area, A, s_m, s_f, alive, mu, k1, k2, kap,
              dt, n, x_end, fixed, order, first, beta, omega, n_iter, lam):
    nn, m = x.shape[0], T.shape[0]
    x0 = x.copy()
    xp = np.empty_like(x)
    F, P, g = np.empty((2, 2)), np.empty((2, 2)), np.empty((3, 2))
    n_inv = 0
    for it in range(n):
        frac = (it + 1) / n
        xp[:] = x
        for i in range(nn):
            for d in range(2):
                if fixed[i, d]:
                    x[i, d] = x0[i, d] + frac * (x_end[i, d] - x0[i, d])
                else:
                    x[i, d] += dt * v[i, d]
        lam[:] = 0.0
        for itr in range(n_iter):
            fwd = (first + it + itr) % 2 == 0  # alternate sweep direction to reduce ordering bias
            for j in range(m):
                e = order[j] if fwd else order[m - 1 - j]
                if not alive[e]:
                    continue
                for k in range(3):
                    s = s_m[e] if k == 0 else s_f[e, k - 1]
                    if s < S_MIN:
                        continue
                    C, J = _constraint(x, T, Dm_inv, A, e, k, mu, k1, k2, kap, F, P, g)
                    if J <= 0.0:
                        n_inv += 1
                        break
                    if C == 0.0:
                        continue
                    den = 0.0
                    gdx = 0.0
                    for a in range(3):
                        i = T[e, a]
                        for d in range(2):
                            den += w[i, d] * g[a, d] ** 2
                            gdx += g[a, d] * (x[i, d] - xp[i, d])
                    at = 1.0 / (area[e] * s * dt * dt)   # alpha_tilde
                    gam = beta / (area[e] * s * dt)      # alpha_tilde * beta_tilde / dt (Macklin 2016)
                    dl = omega * (-C - at * lam[e, k] - gam * gdx) / ((1.0 + gam) * den + at)
                    if not np.isfinite(dl):  # overflow (exp/1/J^3) in a near-degenerate element
                        n_inv += 1
                        break
                    lam[e, k] += dl
                    for a in range(3):
                        i = T[e, a]
                        for d in range(2):
                            x[i, d] += w[i, d] * g[a, d] * dl
        for i in range(nn):
            for d in range(2):
                v[i, d] = (x[i, d] - xp[i, d]) / dt
    return n_inv


@njit(cache=True)
def _substeps_block(x, v, w, T, Dm_inv, area, A, s_m, s_f, alive, mu, k1, k2, kap,
                    dt, n, x_end, fixed, order, first, omega, n_iter, lam):
    """As _substeps (beta = 0), but the active constraints of each element are solved together:
    d lambda = -omega (J W J^T + alpha_tilde)^-1 (c + alpha_tilde lambda), J (na x 6), na <= 3 active
    (alive, s_k >= S_MIN, psi_k >= PSI_EPS). The matrix is SPD (alpha_tilde > 0), so Gaussian
    elimination without pivoting; with na = 1 it is the scalar update, operation for operation."""
    nn, m = x.shape[0], T.shape[0]
    x0 = x.copy()
    xp = np.empty_like(x)
    F, P = np.empty((2, 2)), np.empty((2, 2))
    g = np.empty((3, 3, 2))  # gradient of constraint k at node a
    act = np.empty(3, np.int64)
    S, r, at = np.empty((3, 3)), np.empty(3), np.empty(3)
    n_inv = 0
    for it in range(n):
        frac = (it + 1) / n
        xp[:] = x
        for i in range(nn):
            for d in range(2):
                if fixed[i, d]:
                    x[i, d] = x0[i, d] + frac * (x_end[i, d] - x0[i, d])
                else:
                    x[i, d] += dt * v[i, d]
        lam[:] = 0.0
        for itr in range(n_iter):
            fwd = (first + it + itr) % 2 == 0
            for j in range(m):
                e = order[j] if fwd else order[m - 1 - j]
                if not alive[e]:
                    continue
                na, bad = 0, False
                for k in range(3):
                    s = s_m[e] if k == 0 else s_f[e, k - 1]
                    if s < S_MIN:
                        continue
                    C, J = _constraint(x, T, Dm_inv, A, e, k, mu, k1, k2, kap, F, P, g[na])
                    if J <= 0.0:
                        bad = True
                        break
                    if C == 0.0:
                        continue
                    act[na] = k
                    at[na] = 1.0 / (area[e] * s * dt * dt)
                    r[na] = -C - at[na] * lam[e, k]
                    na += 1
                if bad:
                    n_inv += 1
                    continue
                if na == 0:
                    continue
                for p in range(na):  # S = J W J^T + diag(alpha_tilde)
                    for q in range(p, na):
                        sp = 0.0
                        for a in range(3):
                            i = T[e, a]
                            for d in range(2):
                                sp += w[i, d] * (g[p, a, d] * g[q, a, d])  # = w g^2 of the scalar code
                        S[p, q] = S[q, p] = sp
                    S[p, p] = S[p, p] + at[p]
                for p in range(na):  # forward elimination (SPD: no pivoting)
                    if not S[p, p] > 0.0:  # pivot >= alpha_tilde in exact arithmetic; lost to overflow/cancellation
                        bad = True
                        break
                    for q in range(p + 1, na):
                        f = S[q, p] / S[p, p]
                        for c in range(p, na):
                            S[q, c] -= f * S[p, c]
                        r[q] -= f * r[p]
                if bad:
                    n_inv += 1
                    continue
                for p in range(na - 1, -1, -1):  # back substitution
                    for q in range(p + 1, na):
                        r[p] -= S[p, q] * r[q]
                    r[p] = r[p] / S[p, p]
                for p in range(na):  # r becomes d lambda
                    r[p] = omega * r[p]
                    if not np.isfinite(r[p]):
                        bad = True
                if bad:  # overflow (exp/1/J^3) in a near-degenerate element
                    n_inv += 1
                    continue
                for p in range(na):
                    lam[e, act[p]] += r[p]
                    for a in range(3):
                        i = T[e, a]
                        for d in range(2):
                            x[i, d] += w[i, d] * g[p, a, d] * r[p]
        for i in range(nn):
            for d in range(2):
                v[i, d] = (x[i, d] - xp[i, d]) / dt
    return n_inv


def make_state(X, T, A, rho, fixed_mask, shuffle_seed=None):
    """Solver state. X (n,2) mm, T (m,3) CCW, A (m,2,2) fibre unit vectors, rho t/mm^3.
    fixed_mask (n,) or (n,2) bool: per node or per DOF (e.g. sliding grips fix x only).
    Fixed DOFs get zero inverse mass and follow `targets` in `step`.
    shuffle_seed: if given, each `step` call sweeps a fresh random element permutation."""
    X = np.ascontiguousarray(X, float)
    T = np.ascontiguousarray(T, np.int64)
    Dm = np.stack([X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]], axis=2)
    area = 0.5 * np.linalg.det(Dm)
    assert np.all(area > 0), "triangles must be CCW"
    mass = np.bincount(T.ravel(), np.repeat(rho * area / 3.0, 3), len(X))
    fixed = np.broadcast_to(np.asarray(fixed_mask, bool).reshape(len(X), -1), (len(X), 2)).copy()
    return SimpleNamespace(
        X=X, T=T, A=np.ascontiguousarray(A, float), Dm_inv=np.linalg.inv(Dm), area=area,
        mass=mass, fixed=fixed, w=np.where(fixed, 0.0, 1.0 / mass[:, None]),
        x=X.copy(), v=np.zeros_like(X), substeps=0, n_inverted=0,
        order=np.arange(len(T)), rng=None if shuffle_seed is None else np.random.default_rng(shuffle_seed))


def step(state, params, s_m, s_f, alive, dt, n_sub=1, targets=None, beta=0.0, omega=1.0, n_iter=1,
         coupled=False):
    """Advance `state` in place by dt with n_sub substeps (dt_sub = dt / n_sub).
    params: material dict (mu, k1, k2, kappa). targets (n,2): positions of the fixed DOFs at the
    end of the call, reached linearly over the substeps (None: hold). beta: XPBD stiffness-
    proportional damping (s), default 0. omega (under-relaxation of d lambda) and n_iter (Gauss-
    Seidel sweeps per substep, lambdas accumulated) exist for the E1 stability runs; defaults are
    the verified scheme. coupled: solve the constraints of each element together (_substeps_block;
    no damping). Returns the number of element updates skipped because
    J <= 0 or the update overflowed (also accumulated in state.n_inverted)."""
    st = state
    x_end = st.x.copy() if targets is None else np.ascontiguousarray(targets, float)
    order = st.order if st.rng is None else st.rng.permutation(len(st.T))
    args = (st.x, st.v, st.w, st.T, st.Dm_inv, st.area, st.A,
            np.ascontiguousarray(s_m, float), np.ascontiguousarray(s_f, float),
            np.ascontiguousarray(alive, np.bool_), params["mu"], params["k1"],
            params["k2"], params["kappa"], dt / n_sub, n_sub, x_end, st.fixed, order, st.substeps)
    if coupled:
        assert beta == 0.0, "coupled solve has no damping term"
        n_inv = _substeps_block(*args, omega, n_iter, np.zeros((len(st.T), 3)))
    else:
        n_inv = _substeps(*args, beta, omega, n_iter, np.zeros((len(st.T), 3)))
    st.substeps += n_sub
    st.n_inverted += n_inv
    return n_inv


def element_F(state):
    """Deformation gradients (m,2,2) at the current positions."""
    x, T = state.x, state.T
    Ds = np.stack([x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]]], axis=2)
    return Ds @ state.Dm_inv


def _elastic(state, params, s_m, s_f, alive):
    ok = np.flatnonzero(alive)  # eroded elements may be inverted; never evaluate them
    s_m, s_f = np.asarray(s_m, float)[ok], np.asarray(s_f, float)[ok]
    psi_m, psi_f, dpsi_m, dpsi_f, _, _ = energy_parts(element_F(state)[ok], state.A[ok], params)
    U = state.area[ok] @ (s_m * psi_m + (s_f * psi_f).sum(1))
    P = s_m[:, None, None] * dpsi_m + np.einsum("ef,efij->eij", s_f, dpsi_f)
    H = state.area[ok, None, None] * P @ np.transpose(state.Dm_inv[ok], (0, 2, 1))  # dU/dDs
    grad = np.zeros_like(state.x)
    T = state.T[ok]
    for a, ga in ((1, H[:, :, 0]), (2, H[:, :, 1]), (0, -H[:, :, 0] - H[:, :, 1])):
        np.add.at(grad, T[:, a], ga)
    return U, grad


def reaction_force(state, params, s_m, s_f, alive, nodes):
    """Summed support reaction (N per unit thickness, (2,)) on `nodes`, from d psi/dF:
    R = sum_i dU/dx_i = minus the internal elastic force. Positive x on the right grip in tension."""
    return _elastic(state, params, s_m, s_f, alive)[1][nodes].sum(0)


def energies(state, params, s_m, s_f, alive):
    """(internal elastic energy, kinetic energy), per unit thickness (N mm / mm)."""
    U = _elastic(state, params, s_m, s_f, alive)[0]
    return U, 0.5 * state.mass @ (state.v ** 2).sum(1)
