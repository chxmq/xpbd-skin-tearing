"""Explicit dynamic finite elements (central difference in velocity-Verlet form) for the GOH membrane.

Same discretisation as sim/xpbd.py: linear triangles, lumped masses rho * area / 3 per node (xpbd.make_state),
energy from xpbd._term (= sim/material.energy_parts), damage factors s_m, s_f, alive from sim/damage_nb, fixed DOFs
prescribed and moved linearly to their targets over a call. No damping of any kind. One step n -> n + 1 of size dt,
damage frozen during the step and updated after it from the end-of-step positions (as XPBD after each substep):
    v += dt/2 f(x_n; d_n) / m,  x += dt v         (free DOFs; fixed DOFs set to their position at t_{n+1})
    v += dt/2 f(x_{n+1}; d_n) / m
    d_{n+1} from F(x_{n+1})                       (damage_nb._update)
so every step is velocity Verlet on one potential U(x; d_n) and the damage update lowers U at fixed x by exactly the
booked dissipation and eroded energy (energy error O(dt^2)). f(x_{n+1}; d_{n+1}) is re-evaluated only if the update
changed a factor. With f = -dU/dx, U = sum_e area_e (s_m psi_m + sum_i s_f,i psi_f,i). An element with J <= 0 gives no force (counted).

Stable time step, recomputed at every step from the current state (as production explicit codes do). With lumped
masses, u^T K u = sum_e u_e^T K_e u_e and u^T M u = sum_e (rho A_e / 3) |u_e|^2, so omega_max^2 <= max_e lam_max(K_e) /
(rho A_e / 3); K_e = A_e B^T AA_e B with B B^T = I (x) Gam_e gives lam_max(K_e) <= A_e lam(Gam_e) r(AA_e). Hence the CFL
form dt_crit = 2 / omega_max >= min_e l_e / c_e with
  c_e = sqrt(r(AA_e) / rho): AA_e = d2 psi / dF dF of the damaged element (4 x 4; slack fibres counted with their
        stiffness at E = 0+, so the tension-only kink at rest is covered), r(AA) = (tr AA^8)^(1/8) >= its spectral
        radius (at most 4^(1/8) = 1.19 x it); an upper bound on the element's wave speeds;
  l_e = 2 / sqrt(3 lam(Gam_e)), Gam_e = sum_a grad N_a grad N_a^T (0.94 x the altitude of an equilateral triangle).
dt = SF * dt_crit with SF = 0.8, from the state at the start of the step; the largest dt / dt_crit(end of step) is
kept (st.dt_ratio_max; above 1 would flag a step that may have been unstable).
"""
import numpy as np
from numba import njit

from sim.damage_nb import _element_F, _factors, _update
from sim.xpbd import _term

SF = 0.8     # safety factor on the element-bound critical step


@njit(cache=True)
def _tangent_ws(F, a, sm, s0, s1, mu, k1, k2, kap, H, bound, W, H1):
    """H (4,4) = d2 psi / dF dF of the damaged element, F flattened as (F00, F01, F10, F11). bound=True: slack
    fibres (E <= 0) count with their one-sided stiffness at E = 0+, so H bounds the tangent of every nearby state.
    W (5,4), H1 (4,4): workspaces."""
    f, cof, g1, gE, g4 = W[0], W[1], W[2], W[3], W[4]
    f[0], f[1], f[2], f[3] = F[0, 0], F[0, 1], F[1, 0], F[1, 1]
    J = f[0] * f[3] - f[1] * f[2]
    cof[0], cof[1], cof[2], cof[3] = f[3], -f[2], -f[1], f[0]  # dJ/dF
    I1 = f[0] ** 2 + f[1] ** 2 + f[2] ** 2 + f[3] ** 2 + 1.0 / (J * J)
    c3, c4 = 2.0 / J ** 3, 6.0 / J ** 4
    for p in range(4):  # d2 I1 = 2 Id + 6 J^-4 cof cof^T - 2 J^-3 d cof / dF
        g1[p] = 2.0 * f[p] - c3 * cof[p]
        for q in range(4):
            H1[p, q] = c4 * cof[p] * cof[q] + (2.0 if p == q else 0.0)
    H1[0, 3] -= c3
    H1[3, 0] -= c3
    H1[1, 2] += c3
    H1[2, 1] += c3
    for p in range(4):
        for q in range(4):
            H[p, q] = sm * 0.5 * mu * H1[p, q]
    if k2 < 0.0:  # rubber: + C2 d2 I2, I2 = t / J^2 + J^2, t = F : F (sim/material.py)
        t, j2 = I1 - 1.0 / (J * J), J * J
        for p in range(4):
            for q in range(4):
                H[p, q] -= sm * k2 * ((6.0 * t / (j2 * j2) + 2.0) * cof[p] * cof[q] - c3 * 2.0 * (f[p] * cof[q] + cof[p] * f[q])
                                      + (2.0 / j2 if p == q else 0.0))
        dc = -sm * k2 * (2.0 * J - 2.0 * t / (j2 * J))
        H[0, 3] += dc
        H[3, 0] += dc
        H[1, 2] -= dc
        H[2, 1] -= dc
    b = 1.0 - 3.0 * kap
    for fam in range(2):
        s = s0 if fam == 0 else s1
        a0, a1 = a[fam, 0], a[fam, 1]
        fa0, fa1 = f[0] * a0 + f[1] * a1, f[2] * a0 + f[3] * a1
        E = kap * I1 + b * (fa0 * fa0 + fa1 * fa1) - 1.0
        if s == 0.0 or (E < 0.0 and not bound):  # tension-only fibres
            continue
        E = max(E, 0.0)  # bound: a slack fibre counted with its stiffness at E = 0+ (it may tauten within the step)
        ex = np.exp(min(k2 * E * E, 60.0))
        d1, d2 = mu * k1 * E * ex, mu * k1 * (1.0 + 2.0 * k2 * E * E) * ex
        g4[0], g4[1], g4[2], g4[3] = 2 * fa0 * a0, 2 * fa0 * a1, 2 * fa1 * a0, 2 * fa1 * a1
        for p in range(4):
            gE[p] = kap * g1[p] + b * g4[p]
        for p in range(4):
            for q in range(4):
                h4 = 2.0 * a[fam, p % 2] * a[fam, q % 2] if p // 2 == q // 2 else 0.0  # d2 I4: 2 delta_ik a_j a_l
                H[p, q] += s * (d2 * gE[p] * gE[q] + d1 * (kap * H1[p, q] + b * h4))


@njit(cache=True)
def tangent(F, a, sm, s0, s1, mu, k1, k2, kap, bound=False):
    """Allocating wrapper of _tangent_ws (tests, assembly)."""
    H = np.empty((4, 4))
    _tangent_ws(F, a, sm, s0, s1, mu, k1, k2, kap, H, bound, np.empty((5, 4)), np.empty((4, 4)))
    return H


@njit(cache=True)
def _radius_bound(H, H2):
    """(tr H^8)^(1/8) >= spectral radius of the symmetric H (H2: workspace)."""
    for i in range(4):
        for j in range(4):
            s = 0.0
            for k in range(4):
                s += H[i, k] * H[k, j]
            H2[i, j] = s
    t = 0.0
    for i in range(4):
        for j in range(4):
            s = 0.0
            for k in range(4):
                s += H2[i, k] * H2[k, j]
            t += s * s  # sum of squares of H^4 = tr H^8
    return t ** 0.125


@njit(cache=True)
def _forces(x, T, Dm_inv, area, A, s_m, s_f, alive, mu, k1, k2, kap, f, lam_gam, rho):
    """f = -dU/dx (n,2), written in place. Returns (U, #alive elements skipped because J <= 0, dt_crit)."""
    f[:] = 0.0
    F, Pk, Pt = np.empty((2, 2)), np.empty((2, 2)), np.empty((2, 2))
    H, H1, H2, W = np.empty((4, 4)), np.empty((4, 4)), np.empty((4, 4)), np.empty((5, 4))
    U, n_inv, w2 = 0.0, 0, 0.0
    for e in range(T.shape[0]):
        if not alive[e]:
            continue
        i0, i1, i2 = T[e, 0], T[e, 1], T[e, 2]
        D = Dm_inv[e]
        for r in range(2):
            d1, d2 = x[i1, r] - x[i0, r], x[i2, r] - x[i0, r]
            F[r, 0] = d1 * D[0, 0] + d2 * D[1, 0]
            F[r, 1] = d1 * D[0, 1] + d2 * D[1, 1]
        Pt[:] = 0.0
        ue, bad = 0.0, False
        for k in range(3):
            s = s_m[e] if k == 0 else s_f[e, k - 1]
            psi, J = _term(F, A[e], k, mu, k1, k2, kap, Pk)
            if J <= 0.0:
                bad = True
                break
            ue += s * psi
            for i in range(2):
                for j in range(2):
                    Pt[i, j] += s * Pk[i, j]
        if bad:
            n_inv += 1
            continue
        U += area[e] * ue
        for i in range(2):  # dU/dx_a = area * P grad N_a
            g1 = area[e] * (Pt[i, 0] * D[0, 0] + Pt[i, 1] * D[0, 1])
            g2 = area[e] * (Pt[i, 0] * D[1, 0] + Pt[i, 1] * D[1, 1])
            f[i1, i] -= g1
            f[i2, i] -= g2
            f[i0, i] += g1 + g2
        _tangent_ws(F, A[e], s_m[e], s_f[e, 0], s_f[e, 1], mu, k1, k2, kap, H, True, W, H1)
        w2 = max(w2, 3.0 * lam_gam[e] * _radius_bound(H, H2) / rho)
    return U, n_inv, (2.0 / np.sqrt(w2) if w2 > 0.0 else np.inf)


@njit(cache=True)
def _advance(t_span, sf, dt_fixed, dtc, x, v, acc, minv, fixed, x_end, T, Dm_inv, area, A, mu, k1, k2, kap, lam_gam,
             rho, upd, X, zone, e0s, E0, c0, Gf, eps_er, es_min, regularise, es_local, instant, dd_max, band, budget,
             eps_b, tau_c, h_ref, d_f, on_f, mode, E_on, s_on, Y0, Es, chi, h, oversized, alive, D_f, off_f, dacc, scalar,
             psi_on, kappa, tau_u):
    """Velocity-Verlet steps over t_span; dt = sf * dt_crit of the current state (dt_fixed > 0: that step instead),
    shortened so that the steps end exactly at t_span. Fixed DOFs move linearly to x_end. upd: damage update after
    every step. dtc: dt_crit of the current state. Returns (steps, #inverted element evaluations, #eroded, dt_crit at
    the end, max dt / dt_crit(end of step), min dt, max dt)."""
    m = T.shape[0]
    s_m, s_f = np.empty(m), np.empty((m, 2))
    F = np.empty((m, 2, 2))
    f = np.empty_like(x)
    x0 = x.copy()
    _factors(d_f, alive, s_m, s_f, scalar)
    t, n, n_inv, n_er, ratio, dt_lo, dt_hi = 0.0, 0, 0, 0, 0.0, np.inf, 0.0
    while t_span - t > 1e-12 * t_span:
        step = dt_fixed if dt_fixed > 0.0 else sf * dtc
        if not 0.0 < step < np.inf:
            raise ValueError("explicit FEM diverged: no finite critical step; use a smaller sf")
        dt = (t_span - t) / np.ceil((t_span - t) / step - 1e-9)
        t += dt
        frac = min(t / t_span, 1.0)
        for i in range(x.shape[0]):
            for d in range(2):
                if fixed[i, d]:
                    x[i, d] = x0[i, d] + frac * (x_end[i, d] - x0[i, d])
                    v[i, d] = (x_end[i, d] - x0[i, d]) / t_span
                else:
                    v[i, d] += 0.5 * dt * acc[i, d]
                    x[i, d] += dt * v[i, d]
        # close the step with the damage it started with (damage frozen during a step, as in XPBD)
        _, ni, dtc = _forces(x, T, Dm_inv, area, A, s_m, s_f, alive, mu, k1, k2, kap, f, lam_gam, rho)
        n_inv += ni
        ratio = max(ratio, dt / dtc) if dtc > 0.0 else np.inf  # dtc = 0: overflow (diverged)
        for i in range(x.shape[0]):
            for d in range(2):
                acc[i, d] = f[i, d] * minv[i, d]
                if not fixed[i, d]:
                    v[i, d] += 0.5 * dt * acc[i, d]
        if upd:  # then update damage from the end-of-step positions; the next step starts with it
            _element_F(x, T, Dm_inv, F)
            d_before = dacc[0]
            ne = _update(F, area, dt, X, T, A, zone, e0s, mu, k1, k2, kap, E0, c0, Gf, eps_er, es_min,
                         regularise, es_local, instant, dd_max, band, budget, eps_b, tau_c, h_ref, d_f, on_f, mode,
                         E_on, s_on, Y0, Es, chi, h, oversized, alive, D_f, off_f, dacc, scalar, psi_on, kappa,
                         tau_u)
            n_er += ne
            if ne > 0 or dacc[0] != d_before:  # factors changed (d grows only where psi_f > 0)
                _factors(d_f, alive, s_m, s_f, scalar)
                _, _, dtc = _forces(x, T, Dm_inv, area, A, s_m, s_f, alive, mu, k1, k2, kap, f, lam_gam, rho)
                for i in range(x.shape[0]):
                    for d in range(2):
                        acc[i, d] = f[i, d] * minv[i, d]
        n += 1
        dt_lo, dt_hi = min(dt_lo, dt), max(dt_hi, dt)
    return n, n_inv, n_er, dtc, ratio, dt_lo, dt_hi


def _mat(p):
    return p["mu"], p["k1"], p["k2"], p["kappa"]


def prepare(st, rho, params, dmg):
    """Add the explicit-FEM fields to a sim/xpbd.make_state state (same masses, fixed DOFs, element data)."""
    G1, G2 = st.Dm_inv[:, 0, :], st.Dm_inv[:, 1, :]  # shape-function gradients of nodes 1, 2 (node 0: -G1 - G2)
    gam = np.einsum("ei,ej->eij", G1, G1) + np.einsum("ei,ej->eij", G2, G2) + np.einsum("ei,ej->eij", G1 + G2, G1 + G2)
    st.lam_gam = np.linalg.eigvalsh(gam)[:, 1].copy()
    st.rho, st.params = rho, params
    st.minv = st.w  # 1 / nodal mass, 0 on fixed DOFs
    st.acc = np.zeros_like(st.x)
    st.t, st.steps, st.n_inverted, st.dt_ratio_max = 0.0, 0, 0, 0.0
    st.dt_min, st.dt_max = np.inf, 0.0
    f = forces(st, dmg)[0]
    st.acc[:] = f * st.minv
    return st


def forces(st, dmg):
    """(f, U, #inverted, dt_crit) at the current state; also sets st.dt_crit_now."""
    s_m, s_f, alive = dmg.factors()
    f = np.empty_like(st.x)
    U, n_inv, dtc = _forces(st.x, st.T, st.Dm_inv, st.area, st.A, s_m, s_f, alive, *_mat(st.params), f,
                            st.lam_gam, st.rho)
    st.dt_crit_now = dtc
    return f, U, n_inv, dtc


def advance(st, dmg, t_span, targets=None, update=True, sf=SF, dt_fixed=0.0):
    """Advance by t_span (s); fixed DOFs move linearly to `targets` (n,2) (None: hold). update: damage update after
    every step (False: damage frozen). dt_fixed > 0: use that step instead of sf * dt_crit (stability checks).
    Returns the number of steps taken."""
    x_end = st.x.copy() if targets is None else np.ascontiguousarray(targets, float)
    a = dmg._args()  # (X, T, A, zone, e0s, mu, k1, k2, kap, E0, ...), the arguments of damage_nb._update
    n, ni, _, dtc, ratio, lo, hi = _advance(t_span, sf, dt_fixed, st.dt_crit_now, st.x, st.v, st.acc, st.minv,
                                            st.fixed, x_end, st.T, st.Dm_inv, st.area, st.A, *_mat(st.params),
                                            st.lam_gam, st.rho, update, a[0], *a[3:5], *a[9:])
    st.dt_crit_now = dtc
    st.n_inverted += ni
    st.dt_ratio_max = max(st.dt_ratio_max, ratio)
    st.dt_min, st.dt_max = min(st.dt_min, lo), max(st.dt_max, hi)
    st.t += t_span
    st.steps += n
    return n


def energies(st, dmg):
    """(U, K) per unit thickness; K over free DOFs only (as experiments/e3_xpbd.py)."""
    U = forces(st, dmg)[1]
    return U, 0.5 * float((st.mass[:, None] * st.v ** 2 * ~st.fixed).sum())
