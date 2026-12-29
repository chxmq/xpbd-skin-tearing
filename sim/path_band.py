"""Path-band fracture: a tracked crack (sim/crack_tracking.py) that grows on an energy criterion, with a
direction-dependent toughness; each element on the path books the toughness times the length of the path in it.

A separate model built on Damage and CrackTracker; nothing here changes their behaviour. Its parts, each with its
own rule:
- Propagation (energy). The path grows by one element when the energy release rate at its tip reaches the toughness
  of the chosen direction: J_t * f(t*) >= G_c(t*), see Direction. J_t = J.t_prev is the domain form of the J integral
  along the current crack line, J_k = int ((F - I)^T P - psi I)_kj dq/dX_j dA over the live elements (material
  frame, damaged psi and P, reference area), with nodal weight q = 1 within r_in of the tip, falling linearly to 0
  at r_out (both in mm, independent of the mesh). For a homogeneous hyperelastic body in equilibrium it is path
  independent; on the pure-shear strip it equals W0(lambda) * H0 (Rivlin and Thomas).
- Direction. The stress S and C^-1 are averaged over intact elements within `radius` of the tip, as in
  CrackTracker.direction, giving the normal stress sigma_nn(t) on the plane with crack line t. The energy release
  rate for extension along t is approximated by G(t) = J_t f(t), f(t) = (sigma_nn(t) / sigma_1)^2, sigma_1 the
  largest normal stress, and the crack takes t* = argmax (G(t) - G_c(t)) over crack lines on a 0.25 deg grid, signed
  to continue the path (generalised maximum energy release rate; at G(t*) = G_c(t*) it has the same stationarity
  condition as argmax G / G_c). With an isotropic toughness t* is the CrackTracker direction (normal to the largest
  principal stress).
- Separation, default ("energy"). The entered element is removed at once and books G_c(t_e) L_e as dissipated, with L_e
  the length of the path segment in it and t_e its direction; its stored energy is added to `released`.
With separation="budget" (used by no script) these rules replace it:
- Softening (path elements only). The entered element starts softening at once from its current strain, every taut
  family with the law of sim/damage.py. Its budget is B_e = G_c(t_e) L_e minus the ledger debt (below), floored at 0,
  with L_e the length of the path segment in the element and t_e its direction; family i takes the share
  Y0_i / sum(Y0) of B_e (equal shares when both families carry the same energy, none for a slack family), so
  Es_i = (B_e Y0_i / (A_e sum Y0) - Y0_i) / s0_i (floored at es_min; counted as oversized). The effective band width
  A_e / L_e replaces the projected width. Elements off the path stay elastic.
- Separation. A path element is removed once its dissipated energy plus the energy it still stores (fibres and
  matrix) reaches (1 - eps_b) B_e; the stored part is booked as eroded. So each element books its budget, and an
  element cut only near a corner (small L_e) goes almost at once. An element with no taut family at entry has
  B_e = 0 and is removed in the next update. Only one path element softens at a time: the path grows only after the
  previous element has been removed, in the same update (its successor then starts from the strain it had before the
  removal, so the next solve continues the softening without a load increment). J is then evaluated without the
  removed element on the deformation of that update.
Ledger. debt = sum over removed path elements of (booked - G_c L_e); it is subtracted from the next budget, so the
booked energy of the path follows G_c times its length. With separation="budget" an element can overshoot a budget that
is already zero, so the debt is then not bounded by one element (no stored run uses it).
Toughness. G_c(t) = G_par (t.a)^2 + G_perp (1 - (t.a)^2), with a the Langer direction: G_par for a crack line along
it, G_perp across it.
"""
import numpy as np
from scipy.linalg import eigh

from .crack_tracking import CrackTracker
from .damage import Damage, psi_f_of_E, s_of_E
from .material import energy_parts


class PathTracker(CrackTracker):
    def __init__(self, X, T, root, t0, radius, langer, G_par, G_perp, r_in=1.0, r_out=2.2, vertex_tol=1e-3):
        super().__init__(X, T, root, t0, radius, vertex_tol=vertex_tol)
        self.a = np.array([np.cos(langer), np.sin(langer)])
        self.G_par, self.G_perp, self.r_in, self.r_out = G_par, G_perp, r_in, r_out
        self.A0 = 0.5 / np.abs(np.linalg.det(self.Minv))   # reference areas (Minv = Dm^-1)
        self.log = []          # per growth: path length, J_t, f(t*), G_c(t*), crack-line angle (deg from x)
        self.J_last = 0.0

    def gc(self, t):
        c2 = (np.asarray(t) @ self.a) ** 2
        return self.G_par * c2 + self.G_perp * (1.0 - c2)

    def j_vector(self, dmg, F):
        """Domain J integral (vector, material frame) at the current tip over the live elements."""
        r = np.linalg.norm(self.X - self.tip, axis=1)
        qe = np.clip((self.r_out - r) / (self.r_out - self.r_in), 0.0, 1.0)[self.T]
        e = np.nonzero(dmg.alive & (qe.max(1) > qe.min(1)))[0]
        gq = np.einsum("eji,ej->ei", self.Minv[e], qe[e, 1:] - qe[e, :1])   # grad q = Dm^-T [q1 - q0, q2 - q0]
        s_m, s_f, _ = dmg.factors()
        pm, pf, dm, df, _, _ = energy_parts(F[e], dmg.A[e], dmg.pmat)
        P = s_m[e, None, None] * dm + (s_f[e][:, :, None, None] * df).sum(1)
        psi = s_m[e] * pm + (s_f[e] * pf).sum(1)
        Sig = np.einsum("eik,eij->ekj", F[e] - np.eye(2), P) - psi[:, None, None] * np.eye(2)
        return np.einsum("e,ekj,ej->k", self.A0[e], Sig, gq)

    def aim(self, dmg, F, area, Jt):
        """Crack line t* = argmax (Jt f(t) - G_c(t)) and f(t*), f(t) = (sigma_nn(t) / sigma_1)^2."""
        if self.G_par == self.G_perp:
            return self.direction(dmg, F, area), 1.0
        near = dmg.alive & ~self.on & (np.linalg.norm(self.c - self.tip, axis=1) < self.radius)
        near &= F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0] > 0
        s_m, s_f, _ = dmg.factors()
        Fe = F[near]
        _, _, dm, df, _, _ = energy_parts(Fe, dmg.A[near], dmg.pmat)
        Pk = s_m[near, None, None] * dm + (s_f[near, :, None, None] * df).sum(1)
        Fi = np.linalg.inv(Fe)
        w = area[near] / area[near].sum()
        S = np.einsum("m,mij->ij", w, Fi @ Pk)
        S = 0.5 * (S + S.T)
        B = np.einsum("m,mij->ij", w, Fi @ Fi.transpose(0, 2, 1))
        phi = np.radians(np.arange(0.0, 180.0, 0.25))
        N = np.stack([np.cos(phi), np.sin(phi)], 1)
        snn = np.einsum("ki,ij,kj->k", N, S, N) / np.einsum("ki,ij,kj->k", N, B, N)
        t = np.stack([-N[:, 1], N[:, 0]], 1)
        t *= np.where(t @ self.t_prev >= 0, 1.0, -1.0)[:, None]
        f = (np.maximum(snn, 0.0) / eigh(S, B, eigvals_only=True)[-1]) ** 2
        k = int(np.argmax(Jt * f - self.gc(t)))
        return t[k], float(f[k])

    def advance(self, dmg, F, area):
        """Grow by one element if no path element is still softening and J_t f(t*) >= G_c(t*).
        Returns the entered element or None."""
        if not len(self.cand) or (self.on & dmg.alive).any():
            return None
        Jt = float(self.j_vector(dmg, F) @ self.t_prev)
        self.J_last = Jt
        if Jt < min(self.G_par, self.G_perp):
            return None
        t, f = self.aim(dmg, F, area, Jt)
        gc = float(self.gc(t))
        if Jt * f < gc:
            return None
        e = self.grow(t)
        self.log.append((float(sum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))), Jt, f, gc,
                         float(np.degrees(np.arctan2(t[1], t[0])))))
        return e


class PathBandDamage(Damage):
    """Fracture on the tracked path only (see module docstring). Of DamageParams only eps_b and es_min are read, and only
    with separation="budget"; the fracture energy is that of the tracker."""

    def __init__(self, X, T, A, pmat, pd, tracker, separation="energy"):
        super().__init__(X, T, A, pmat, pd)
        assert separation in ("energy", "budget")
        self.tracker, self.separation = tracker, separation
        self.released = 0.0            # "energy": stored energy of the removed path elements (part of the release)
        m = len(T)
        self.target = np.zeros(m)      # G_c(t_e) L_e of each entered element
        self.budget = np.zeros(m)      # B_e
        self.booked = np.zeros(m)      # dissipated + eroded energy of each element
        self.started = np.zeros(m, bool)
        self.removed_at = np.full(m, -1)   # update counter at removal
        self.debt = 0.0
        self.n_upd = 0
        self.n_no_taut = 0

    def _start(self, e, E, psi_f, area):
        tr = self.tracker
        seg = tr.points[-1] - tr.points[-2]
        L = float(np.linalg.norm(seg))
        self.target[e] = tr.gc(seg / L) * L
        self.budget[e] = max(self.target[e] - self.debt, 0.0)
        self.started[e] = True
        self.h[e] = area[e] / L
        taut = E[e] > 0
        if not taut.any():
            self.budget[e] = 0.0
            self.n_no_taut += 1
            return
        Y0 = psi_f[e] * taut
        for i in np.nonzero(taut)[0]:
            Eon = E[e, i]
            s0 = s_of_E(Eon, self.pmat)
            Es = (self.budget[e] * Y0[i] / (area[e] * Y0.sum()) - Y0[i]) / s0
            self.oversized[e, i] = Es < self.pd.es_min
            self.E_on[e, i], self.s_on[e, i], self.Y0[e, i] = Eon, s0, psi_f_of_E(Eon, self.pmat)
            self.Es[e, i], self.chi[e, i], self.mode[e, i] = max(Es, self.pd.es_min), Eon, 2
            self.on_f[e, i] = True

    def update(self, F, area, dt=0.0):
        """Grow the path and separate ("energy"), or soften the started path element, remove it once its budget is
        booked, then grow the path ("budget"). Returns #removed."""
        self.n_upd += 1
        if self.separation == "energy":
            e = self.tracker.advance(self, F, area)
            if e is None:
                return 0
            seg = self.tracker.points[-1] - self.tracker.points[-2]
            L = float(np.linalg.norm(seg))
            self.target[e] = self.booked[e] = self.tracker.gc(seg / L) * L
            self.dissipated += self.target[e]
            psi_m, psi_f, _, _, _, _ = energy_parts(F[e:e + 1], self.A[e:e + 1], self.pmat)
            self.released += float(area[e] * (psi_m[0] + psi_f[0].sum()))
            self.h[e] = area[e] / L
            self.started[e], self.alive[e], self.removed_at[e] = True, False, self.n_upd
            return 1
        psi_m, psi_f, _, _, J, E = energy_parts(F, self.A, self.pmat)
        live = self.alive & (J > 0)
        d_old = self.d_f.copy()
        self.chi = np.where(self.on_f & live[:, None], np.maximum(self.chi, E), self.chi)
        with np.errstate(invalid="ignore", divide="ignore"):
            keep = self.s_on / s_of_E(self.chi, self.pmat) * np.exp(-(self.chi - self.E_on) / self.Es)
        self.d_f = np.maximum(np.where(self.on_f, 1.0 - np.clip(keep, 0.0, 1.0), 0.0), d_old)
        inc = area[:, None] * live[:, None] * psi_f * (self.d_f - d_old)
        self.dissipated += float(inc.sum())
        self.D_f += live[:, None] * psi_f * (self.d_f - d_old)
        self.booked += inc.sum(1)
        stored = area * (psi_m + ((1.0 - self.d_f) * psi_f).sum(1))
        er = live & self.started & (self.booked + stored >= (1.0 - self.pd.eps_b) * self.budget)
        self.eroded += float(stored[er].sum())
        self.booked[er] += stored[er]
        self.debt += float((self.booked[er] - self.target[er]).sum())
        self.removed_at[er] = self.n_upd
        self.alive &= ~er
        e = self.tracker.advance(self, F, area)
        if e is not None:
            self._start(e, E, psi_f, area)
        return int(er.sum())
