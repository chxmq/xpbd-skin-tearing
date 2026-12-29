"""Numba port of sim/damage.Damage (same state, same update semantics) plus an XPBD-coupled stepper.

`DamageNB.update(F, area, dt)` reproduces `Damage.update` (tests/test_damage_nb.py checks d, alive,
dissipated and eroded to 1e-10), including the R1 (budget) and R2 (tau_c) options. `step_coupled` runs XPBD substeps with a damage update after each
one, all inside numba: damage is frozen during every Gauss-Seidel sweep and advanced from the
end-of-substep positions (staggered).
"""
import numpy as np
from numba import njit

from sim import xpbd


@njit(cache=True)
def _psi_f(E, mu, k1, k2):  # psi_f_of_E (uncapped exp, as in sim/damage.py)
    return mu * k1 / (2.0 * k2) * (np.exp(k2 * E * E) - 1.0)


@njit(cache=True)
def _s(E, mu, k1, k2):  # s_of_E (capped exp)
    return mu * k1 * E * np.exp(min(k2 * E * E, 60.0))


@njit(cache=True)
def _update_scalar(F, area, X, T, A, zone, mu, k1, k2, kap, Gf, es_min, d_f, on_f, Y0, s_on, Es, h, oversized, alive,
                   D_f, acc, psi_on, kappa, tau_u):
    """One sim.damage_scalar.ScalarDamage.update: d in column 0 of d_f, kappa = running max of psi0, tau_u per
    element. Returns #eroded."""
    tau0 = np.sqrt(2.0 * psi_on)
    n_er = 0
    for e in range(T.shape[0]):
        f00, f01, f10, f11 = F[e, 0, 0], F[e, 0, 1], F[e, 1, 0], F[e, 1, 1]
        J = f00 * f11 - f01 * f10
        if J == 0.0:  # collapsed: no energy defined, never updated
            continue
        c00 = f00 * f00 + f10 * f10
        c11 = f01 * f01 + f11 * f11
        c01 = f00 * f01 + f10 * f11
        I1 = c00 + c11 + 1.0 / (J * J)
        psi0 = 0.5 * mu * (I1 - 3.0)
        if k2 < 0.0:  # rubber: C2 (I2 - 3), C2 = -k2 (sim/material.py)
            psi0 -= k2 * ((c00 + c11) / (J * J) + J * J - 3.0)
        for i in range(2):
            a0, a1 = A[e, i, 0], A[e, i, 1]
            fa0, fa1 = f00 * a0 + f01 * a1, f10 * a0 + f11 * a1
            Ei = kap * I1 + (1.0 - 3.0 * kap) * (fa0 * fa0 + fa1 * fa1) - 1.0
            if Ei > 0.0:
                psi0 += mu * k1 / (2.0 * k2) * (np.exp(min(k2 * Ei * Ei, 60.0)) - 1.0)
        live = alive[e] and J > 0.0
        if live and zone[e] and not on_f[e, 0] and psi0 >= psi_on:
            # width along the max principal stretch direction (eigh column 1), as in _update
            lmax = 0.5 * (c00 + c11) + np.sqrt(0.25 * (c00 - c11) ** 2 + c01 * c01)
            if c00 >= c11:
                n0, n1 = lmax - c11, c01
            else:
                n0, n1 = c01, lmax - c00
            nrm = np.sqrt(n0 * n0 + n1 * n1)
            n0, n1 = (n0 / nrm, n1 / nrm) if nrm > 0.0 else (0.0, 1.0)
            pmin, pmax = np.inf, -np.inf
            for a in range(3):
                pr = X[T[e, a], 0] * n0 + X[T[e, a], 1] * n1
                pmin, pmax = min(pmin, pr), max(pmax, pr)
            hm = pmax - pmin
            tu = 2.0 * Gf / (hm * tau0)
            over = tu < (1.0 + es_min) * tau0
            tau_u[e] = (1.0 + es_min) * tau0 if over else tu
            h[e, 0], oversized[e, 0] = hm, over
            Y0[e, 0], s_on[e, 0], Es[e, 0] = 0.5 * tau0 * tau_u[e], 0.0, 0.0
            on_f[e, 0] = True
        if not (on_f[e, 0] and live):
            continue
        kappa[e] = max(kappa[e], psi0)
        tau = np.sqrt(2.0 * kappa[e])
        keep = tau0 * (tau_u[e] - tau) / ((tau_u[e] - tau0) * tau)
        d = max(1.0 - min(max(keep, 0.0), 1.0), d_f[e, 0])
        acc[0] += area[e] * psi0 * (d - d_f[e, 0])
        D_f[e, 0] += psi0 * (d - d_f[e, 0])
        d_f[e, 0] = d
        if d >= 1.0:
            acc[1] += area[e] * (1.0 - d) * psi0  # zero: d = 1 stores nothing
            alive[e] = False
            n_er += 1
    return n_er


# Ablation variants of the two crack bands (experiments/e3_ablation.py), bit flags. 0 is the fibre crack band (_update), ONE_VARIABLE
# the one-variable crack band through _update_variant (its own code is _update_scalar, see ScalarDamageNB).
SHARE = 2     # price per family: its share psi_f,i / sum psi_f of G at onset, not G/2. With WHOLE: G/2 for a lone taut family
ONE_D = 4     # both families take the larger of their two damage values
MATRIX = 8    # the matrix energy is damaged with the families (their mean damage); otherwise it stays until removal
LINEAR = 16   # linear softening in the energy norm sqrt(2 psi) of a channel, not exponential in the fibre strain
WHOLE = 32    # one damage variable (column 0) for both families, not one per family
ENERGY = 64   # onset by energy: psi >= psi_on (per family: psi_on / 2, taut), not the two fibre routes
FULL = 128    # removal at full damage, not when the stored energy falls below eps_er of the undamaged one
ONE_VARIABLE = WHOLE | MATRIX | LINEAR | ENERGY | FULL


@njit(cache=True)
def _update_variant(flags, F, area, X, T, A, zone, mu, k1, k2, kap, E0, c0, Gf, eps_er, es_min, d_f, on_f, mode, E_on, s_on,
                    Y0, Es, chi, h, oversized, alive, D_f, acc, psi_on):
    """_update with modelling choices switched (flags above). A channel is a family (psi_f,i, with MATRIX + psi_m / 2) or, with
    WHOLE, the element (column 0). State of a channel that softens in the energy norm (LINEAR or WHOLE): E_on = tau_0,
    Es = tau_u (linear) or tau_s (exponential), chi = largest channel energy. Returns #eroded."""
    share, one_d, matrix, linear = bool(flags & SHARE), bool(flags & ONE_D), bool(flags & MATRIX), bool(flags & LINEAR)
    whole, energy, full = bool(flags & WHOLE), bool(flags & ENERGY), bool(flags & FULL)
    norm, nc, n_er = linear or whole, 1 if whole else 2, 0
    E, psi_f, p, new_d = np.empty(2), np.empty(2), np.empty(2), np.empty(2)
    for e in range(T.shape[0]):
        if not alive[e]:
            continue
        f00, f01, f10, f11 = F[e, 0, 0], F[e, 0, 1], F[e, 1, 0], F[e, 1, 1]
        J = f00 * f11 - f01 * f10
        if J <= 0.0:
            continue
        c00 = f00 * f00 + f10 * f10
        c11 = f01 * f01 + f11 * f11
        c01 = f00 * f01 + f10 * f11
        I1 = c00 + c11 + 1.0 / (J * J)
        psi_m = 0.5 * mu * (I1 - 3.0)
        for i in range(2):
            a0, a1 = A[e, i, 0], A[e, i, 1]
            fa0, fa1 = f00 * a0 + f01 * a1, f10 * a0 + f11 * a1
            E[i] = kap * I1 + (1.0 - 3.0 * kap) * (fa0 * fa0 + fa1 * fa1) - 1.0
            psi_f[i] = mu * k1 / (2.0 * k2) * (np.exp(min(k2 * E[i] * E[i], 60.0)) - 1.0) if E[i] > 0.0 else 0.0
        psi0 = psi_m + psi_f[0] + psi_f[1]
        for i in range(2):  # energy that a channel releases with its damage
            p[i] = psi_f[i] + (0.5 * psi_m if matrix else 0.0)
        if whole:
            p[0], p[1] = p[0] + p[1], 0.0
        hm = -1.0
        for i in range(nc):
            if whole:
                rupt = psi0 >= psi_on if energy else max(E[0], E[1]) >= E0
                start = rupt or (not energy and I1 - 3.0 >= c0 and max(E[0], E[1]) > 0.0)
            else:
                rupt = p[i] >= 0.5 * psi_on and E[i] > 0.0 if energy else E[i] >= E0
                start = rupt or (not energy and I1 - 3.0 >= c0 and E[i] > 0.0)
            if on_f[e, i] or not (zone[e] and start):
                continue
            if hm < 0.0:  # width along the max principal stretch direction, as in _update
                lmax = 0.5 * (c00 + c11) + np.sqrt(0.25 * (c00 - c11) ** 2 + c01 * c01)
                if c00 >= c11:
                    n0, n1 = lmax - c11, c01
                else:
                    n0, n1 = c01, lmax - c00
                nrm = np.sqrt(n0 * n0 + n1 * n1)
                n0, n1 = (n0 / nrm, n1 / nrm) if nrm > 0.0 else (0.0, 1.0)
                pmin, pmax = np.inf, -np.inf
                for a in range(3):
                    pr = X[T[e, a], 0] * n0 + X[T[e, a], 1] * n1
                    pmin, pmax = min(pmin, pr), max(pmax, pr)
                hm = pmax - pmin
            sf = psi_f[0] + psi_f[1]
            if whole:
                g = 1.0 - 0.5 * abs(psi_f[0] - psi_f[1]) / sf if share and sf > 0.0 else 1.0
            else:
                g = psi_f[i] / sf if share else 0.5
            g *= Gf / hm                                    # energy per volume that this channel must dissipate
            if norm:
                y0 = min(p[i], psi_on if whole else 0.5 * psi_on) if energy else p[i]
                t0 = np.sqrt(2.0 * y0)
                es = 2.0 * g / t0 if linear else (g - y0) / t0
                lim = (1.0 + es_min) * t0 if linear else es_min * t0
                over = es < lim
                es = max(es, lim)
                E_on[e, i], s_on[e, i], chi[e, i] = t0, 0.0, p[i]
                Y0[e, i] = 0.5 * t0 * es if linear else y0 + t0 * es   # energy per volume at full damage
            else:
                Eon = min(E[i], E0) if rupt and not energy else E[i]
                y0, s0 = _psi_f(Eon, mu, k1, k2), _s(Eon, mu, k1, k2)
                es = (g - y0) / s0
                over = es < es_min
                es = max(es, es_min)
                E_on[e, i], s_on[e, i], Y0[e, i], chi[e, i] = Eon, s0, y0, Eon
            Es[e, i], h[e, i], oversized[e, i], mode[e, i], on_f[e, i] = es, hm, over, 1 if rupt else 2, True
        if not (on_f[e, 0] or on_f[e, 1]):
            continue
        new_d[0], new_d[1] = d_f[e, 0], d_f[e, 1]
        for i in range(nc):
            if on_f[e, i]:
                if norm:
                    chi[e, i] = max(chi[e, i], p[i])
                    tau, t0 = np.sqrt(2.0 * chi[e, i]), E_on[e, i]
                    if linear:
                        keep = t0 * (Es[e, i] - tau) / ((Es[e, i] - t0) * tau)
                    else:
                        keep = t0 / tau * np.exp(-(tau - t0) / Es[e, i])
                else:
                    chi[e, i] = max(chi[e, i], E[i])
                    keep = s_on[e, i] / _s(chi[e, i], mu, k1, k2) * np.exp(-(chi[e, i] - E_on[e, i]) / Es[e, i])
                new_d[i] = max(new_d[i], 1.0 - min(max(keep, 0.0), 1.0))
        if one_d:
            new_d[0] = new_d[1] = max(new_d[0], new_d[1])
        psi = psi0
        for i in range(nc):
            dd = new_d[i] - d_f[e, i]
            acc[0] += area[e] * p[i] * dd
            D_f[e, i] += p[i] * dd
            d_f[e, i] = new_d[i]
            psi -= new_d[i] * p[i]
        if full:
            er = True
            for i in range(nc):
                if not (d_f[e, i] >= 1.0 or (not whole and not on_f[e, i] and E[i] <= 0.0)):
                    er = False
        else:
            er = psi0 > 1e-12 and psi < eps_er * psi0
        if er:
            acc[1] += area[e] * max(psi, 0.0)
            alive[e] = False
            n_er += 1
    return n_er


@njit(cache=True)
def _update(F, area, dt, X, T, A, zone, e0s, mu, k1, k2, kap, E0, c0, Gf, eps_er, es_min, regularise,
            es_local, instant, dd_max, band, budget, eps_b, tau_c, h_ref, d_f, on_f, mode, E_on, s_on, Y0, Es, chi, h,
            oversized, alive, D_f, off_f, acc, scalar, psi_on, kappa, tau_u):
    """One Damage.update (dt: time since the last update, used by R2 only). acc = [dissipated, eroded] is
    accumulated in place. Returns #eroded. scalar: 1 the isotropic scalar crack band instead (_update_scalar), > 1 an ablation
    variant (_update_variant)."""
    if scalar == 1:
        return _update_scalar(F, area, X, T, A, zone, mu, k1, k2, kap, Gf, es_min, d_f, on_f, Y0, s_on, Es, h,
                              oversized, alive, D_f, acc, psi_on, kappa, tau_u)
    if scalar > 1:
        return _update_variant(scalar, F, area, X, T, A, zone, mu, k1, k2, kap, E0, c0, Gf, eps_er, es_min, d_f, on_f, mode,
                               E_on, s_on, Y0, Es, chi, h, oversized, alive, D_f, acc, psi_on)
    m = T.shape[0]
    n_er = 0
    cap = dd_max if tau_c <= 0.0 else min(dd_max, dt / tau_c)
    r1 = budget and not instant
    E = np.empty(2)
    psi_f = np.empty(2)
    for e in range(m):
        f00, f01, f10, f11 = F[e, 0, 0], F[e, 0, 1], F[e, 1, 0], F[e, 1, 1]
        J = f00 * f11 - f01 * f10
        if J == 0.0 or (J < 0.0 and alive[e]):  # collapsed or inverted: never updated (R2 would advance d)
            continue
        c00 = f00 * f00 + f10 * f10
        c11 = f01 * f01 + f11 * f11
        c01 = f00 * f01 + f10 * f11
        I1 = c00 + c11 + 1.0 / (J * J)
        psi_m = 0.5 * mu * (I1 - 3.0)
        for i in range(2):
            a0, a1 = A[e, i, 0], A[e, i, 1]
            fa0, fa1 = f00 * a0 + f01 * a1, f10 * a0 + f11 * a1
            E[i] = kap * I1 + (1.0 - 3.0 * kap) * (fa0 * fa0 + fa1 * fa1) - 1.0
            psi_f[i] = mu * k1 / (2.0 * k2) * (np.exp(min(k2 * E[i] * E[i], 60.0)) - 1.0) if E[i] > 0.0 else 0.0
        live = alive[e] and J > 0.0
        can = live and zone[e]
        hm = -1.0
        new0 = new1 = False
        for i in range(2):
            rupt = can and E[i] >= E0 * e0s[e]
            inter = can and I1 - 3.0 >= c0 * e0s[e] and E[i] > 0.0
            if on_f[e, i] or not (rupt or inter):
                continue
            if hm < 0.0:  # width along the max principal stretch direction (eigh column 1)
                lmax = 0.5 * (c00 + c11) + np.sqrt(0.25 * (c00 - c11) ** 2 + c01 * c01)
                if c00 >= c11:
                    n0, n1 = lmax - c11, c01
                else:
                    n0, n1 = c01, lmax - c00
                nrm = np.sqrt(n0 * n0 + n1 * n1)
                n0, n1 = (n0 / nrm, n1 / nrm) if nrm > 0.0 else (0.0, 1.0)
                pmin, pmax = np.inf, -np.inf
                for a in range(3):
                    pr = X[T[e, a], 0] * n0 + X[T[e, a], 1] * n1
                    pmin, pmax = min(pmin, pr), max(pmax, pr)
                hm = pmax - pmin
            Eon = min(E[i], E0 * e0s[e]) if rupt else E[i]  # rupture: return to the onset surface
            y0, s0 = _psi_f(Eon, mu, k1, k2), _s(Eon, mu, k1, k2)
            over = False
            if instant:
                es = es_min
            elif regularise:
                es = (0.5 * Gf / (band * hm) - y0) / s0
                over = es < es_min
                es = max(es, es_min)
            else:
                es = es_local
            E_on[e, i], s_on[e, i], Y0[e, i], Es[e, i], h[e, i] = Eon, s0, y0, es, hm
            oversized[e, i] = over
            chi[e, i] = Eon
            mode[e, i] = 1 if rupt else 2
            on_f[e, i] = True
            if i == 0:
                new0 = True
            else:
                new1 = True
        psi0 = psi_m + psi_f[0] + psi_f[1]
        psi = psi_m
        damaged = False
        for i in range(2):
            if on_f[e, i]:
                damaged = True
                if live:
                    chi[e, i] = max(chi[e, i], E[i])
                if instant:
                    d = 1.0
                else:
                    keep = s_on[e, i] / _s(chi[e, i], mu, k1, k2) * np.exp(-(chi[e, i] - E_on[e, i]) / Es[e, i])
                    d = 1.0 - min(max(keep, 0.0), 1.0)
                d = min(d, d_f[e, i] + cap)
                if d > d_f[e, i]:
                    if live:
                        acc[0] += area[e] * psi_f[i] * (d - d_f[e, i])
                        D_f[e, i] += psi_f[i] * (d - d_f[e, i])
                    d_f[e, i] = d
                if h_ref > 0.0 and (new0 if i == 0 else new1):
                    # 'local' baseline as in e3_pureshear.py: Es re-set from h_ref after the onset update
                    Es[e, i] = max((0.5 * Gf / (band * h_ref) - Y0[e, i]) / s_on[e, i], es_min)
                if r1 and live and not off_f[e, i] and D_f[e, i] >= (1.0 - eps_b) * (Y0[e, i] + s_on[e, i] * Es[e, i]):
                    acc[1] += area[e] * (1.0 - d_f[e, i]) * psi_f[i]  # R1: budget spent, family removed
                    d_f[e, i] = 1.0
                    off_f[e, i] = True
            psi += (1.0 - d_f[e, i]) * psi_f[i]
        if r1:  # element removed once no family can dissipate or carry load (see sim/damage.py)
            er = live and damaged
            for i in range(2):
                if not (off_f[e, i] or (not on_f[e, i] and E[i] <= 0.0)):
                    er = False
        else:
            er = live and damaged and psi0 > 1e-12 and (psi < eps_er * psi0 or instant)
        if er:
            acc[1] += area[e] * psi
            alive[e] = False
            n_er += 1
    return n_er


@njit(cache=True)
def _element_F(x, T, Dm_inv, F):
    for e in range(T.shape[0]):
        i0, i1, i2 = T[e, 0], T[e, 1], T[e, 2]
        for r in range(2):
            d1, d2 = x[i1, r] - x[i0, r], x[i2, r] - x[i0, r]
            F[e, r, 0] = d1 * Dm_inv[e, 0, 0] + d2 * Dm_inv[e, 1, 0]
            F[e, r, 1] = d1 * Dm_inv[e, 0, 1] + d2 * Dm_inv[e, 1, 1]


@njit(cache=True)
def _factors(d_f, alive, s_m, s_f, scalar):
    for e in range(alive.shape[0]):
        a = 1.0 if alive[e] else 0.0
        if scalar == 1:  # one d (column 0) on the total energy
            s_m[e] = s_f[e, 0] = s_f[e, 1] = (1.0 - d_f[e, 0]) * a
            continue
        s_m[e] = a
        if scalar & WHOLE:   # ablation: one damage variable (column 0)
            s_f[e, 0] = s_f[e, 1] = (1.0 - d_f[e, 0]) * a
            if scalar & MATRIX:
                s_m[e] = s_f[e, 0]
            continue
        if scalar & MATRIX:  # ablation: the matrix takes the mean damage of the families
            s_m[e] = (1.0 - 0.5 * (d_f[e, 0] + d_f[e, 1])) * a
        s_f[e, 0], s_f[e, 1] = (1.0 - d_f[e, 0]) * a, (1.0 - d_f[e, 1]) * a


class DamageNB:
    """sim.damage.Damage in Numba: same factors() and update(), without crack tracking (a tracker set on it has no effect).
    h_ref > 0 freezes the crack-band width at h_ref (the 'local' baseline of e3_pureshear.py)."""

    def __init__(self, X, T, A, pmat, pd, zone=None, e0_scale=None, h_ref=0.0, variant=0, psi_on=np.inf):
        """variant: ablation flags (SHARE ... FULL); psi_on is read with ENERGY only."""
        m = len(T)
        assert not variant or (e0_scale is None and h_ref == 0.0 and pd.regularise and not pd.instant and not pd.budget
                               and pd.tau_c <= 0 and pd.dd_max >= 1.0 and pd.band == 1.0), "ablation variants: crack band only"
        self.X, self.T = np.ascontiguousarray(X, float), np.ascontiguousarray(T, np.int64)
        self.A, self.pmat, self.pd, self.h_ref = np.ascontiguousarray(A, float), pmat, pd, h_ref
        self.zone = np.ones(m, bool) if zone is None else np.ascontiguousarray(zone, bool)
        self.e0_scale = np.ones(m) if e0_scale is None else np.ascontiguousarray(e0_scale, float)
        self.d_f = np.zeros((m, 2))
        self.on_f = np.zeros((m, 2), bool)
        self.mode = np.zeros((m, 2), np.int8)
        self.E_on, self.s_on, self.Y0, self.Es, self.h = (np.full((m, 2), np.nan) for _ in range(5))
        self.chi = np.zeros((m, 2))
        self.oversized = np.zeros((m, 2), bool)
        self.alive = np.ones(m, bool)
        self.D_f = np.zeros((m, 2))
        self.off_f = np.zeros((m, 2), bool)
        self.acc = np.zeros(2)  # [dissipated, eroded], N*mm per unit thickness
        self.scalar, self.psi_on = variant or False, float(psi_on)
        self.kappa, self.tau_u = np.zeros(m), np.zeros(m)  # ScalarDamageNB

    dissipated = property(lambda self: float(self.acc[0]))
    eroded = property(lambda self: float(self.acc[1]))

    def factors(self):
        s_m, s_f = np.empty(len(self.T)), np.empty((len(self.T), 2))
        _factors(self.d_f, self.alive, s_m, s_f, self.scalar)
        return s_m, s_f, self.alive

    def _args(self):
        pd, pm = self.pd, self.pmat
        return (self.X, self.T, self.A, self.zone, self.e0_scale, pm["mu"], pm["k1"], pm["k2"],
                pm["kappa"], pd.E0, pd.c0, pd.Gf, pd.eps_er, pd.es_min, pd.regularise, pd.es_local,
                pd.instant, pd.dd_max, pd.band, pd.budget, pd.eps_b, pd.tau_c, float(self.h_ref), self.d_f, self.on_f,
                self.mode, self.E_on, self.s_on, self.Y0, self.Es, self.chi, self.h, self.oversized, self.alive,
                self.D_f, self.off_f, self.acc, self.scalar, self.psi_on, self.kappa, self.tau_u)

    def update(self, F, area, dt=0.0):
        """Advance damage from end-of-substep F (m,2,2); dt (s) only for R2. Returns #newly eroded elements."""
        assert self.scalar is True or self.pd.tau_c <= 0 or dt > 0, "R2 needs the time step"
        return _update(np.ascontiguousarray(F, float), np.ascontiguousarray(area, float), float(dt), *self._args())


class ScalarDamageNB(DamageNB):
    """Numba port of sim.damage_scalar.ScalarDamage (same state and update; tests/test_damage_scalar_nb.py), usable
    wherever DamageNB is (step_coupled, sim/fem_explicit.py). psi_on (MPa): onset energy density; pd.Gf, pd.es_min as
    in ScalarDamage. e0_scale is not used; h_ref must be 0."""

    def __init__(self, X, T, A, pmat, pd, zone=None, e0_scale=None, h_ref=0.0, psi_on=np.inf):
        assert h_ref == 0.0, "no 'local' variant of the scalar model"
        super().__init__(X, T, A, pmat, pd, zone=zone)
        self.scalar, self.psi_on = True, float(psi_on)
        self.tau0 = np.sqrt(2.0 * self.psi_on)
        self.tau_u = np.full(len(self.T), np.nan)


@njit(cache=True)
def _coupled(n, x, v, w, Dm_inv, area, dt, x_end, fixed, order, first,
             X, T, A, zone, e0s, mu, k1, k2, kap, E0, c0, Gf, eps_er, es_min, regularise, es_local,
             instant, dd_max, band, budget, eps_b, tau_c, h_ref, d_f, on_f, mode, E_on, s_on, Y0, Es, chi, h, oversized,
             alive, D_f, off_f, acc, scalar, psi_on, kappa, tau_u, coupled, n_iter):
    m = T.shape[0]
    s_m, s_f = np.empty(m), np.empty((m, 2))
    F = np.empty((m, 2, 2))
    lam = np.zeros((m, 3))
    x0 = x.copy()
    tgt = x.copy()
    n_inv, n_er = 0, 0
    for it in range(n):
        frac = (it + 1) / n
        for i in range(x.shape[0]):
            for d in range(2):
                if fixed[i, d]:
                    tgt[i, d] = x0[i, d] + frac * (x_end[i, d] - x0[i, d])
        _factors(d_f, alive, s_m, s_f, scalar)
        if coupled:
            n_inv += xpbd._substeps_block(x, v, w, T, Dm_inv, area, A, s_m, s_f, alive, mu, k1, k2, kap, dt, 1,
                                          tgt, fixed, order, first + it, 1.0, n_iter, lam)
        else:
            n_inv += xpbd._substeps(x, v, w, T, Dm_inv, area, A, s_m, s_f, alive, mu, k1, k2, kap, dt, 1,
                                    tgt, fixed, order, first + it, 0.0, 1.0, n_iter, lam)
        _element_F(x, T, Dm_inv, F)
        n_er += _update(F, area, dt, X, T, A, zone, e0s, mu, k1, k2, kap, E0, c0, Gf, eps_er, es_min,
                        regularise, es_local, instant, dd_max, band, budget, eps_b, tau_c, h_ref, d_f, on_f, mode,
                        E_on, s_on, Y0, Es, chi, h, oversized, alive, D_f, off_f, acc, scalar, psi_on, kappa, tau_u)
    return n_inv, n_er


def step_coupled(state, dmg, dt, n_sub=1, targets=None, coupled=False, n_iter=1):
    """n_sub XPBD substeps of size dt / n_sub (verified scheme: 1 sweep, beta = 0), each followed
    by a damage update. Fixed DOFs move linearly to `targets` over the call. coupled: per-element
    3x3 solve (xpbd._substeps_block) instead of one constraint at a time. n_iter: Gauss-Seidel
    sweeps per substep (lambdas accumulated, alternating direction, as xpbd.step); 1 is the
    verified scheme. Returns (#skipped inverted element updates, #eroded)."""
    st = state
    assert st.T is dmg.T or np.array_equal(st.T, dmg.T)
    x_end = st.x.copy() if targets is None else np.ascontiguousarray(targets, float)
    n_inv, n_er = _coupled(n_sub, st.x, st.v, st.w, st.Dm_inv, st.area, dt / n_sub, x_end, st.fixed,
                           st.order, st.substeps, *dmg._args(), coupled, n_iter)
    st.substeps += n_sub
    st.n_inverted += n_inv
    return n_inv, n_er
