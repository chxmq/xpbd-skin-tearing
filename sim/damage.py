"""Two-mode, fibre-resolved damage with crack-band regularisation (numpy reference version).

Modes per element:
  fibre rupture, family i: onset E_i >= E0, driving Y_i = psi_f_i (undamaged), degrades family i;
  matrix / inter-fibre:   onset I1 - 3 >= c0, driving Y_m = psi_m + sum_i (1-d_i) psi_f_i, degrades all.
Softening per mode: d = 1 - exp(-(kappa - Y0)/Ys), kappa = running max of Y after onset.
Dissipated energy density under monotone loading is exactly g = Y0 + Ys (integral of kappa d'(kappa)),
so the crack band rule h * g = G gives Ys = G/h - Y0 in closed form. Snap-back if h > G/Y0 ("oversized").
Fibre-mode G is split equally between the two families (a crack crossing both dissipates G).
"""
from dataclasses import dataclass
import numpy as np
from .material import energy_parts


@dataclass
class DamageParams:
    E0: float = np.inf      # fibre-rupture onset (GOH fibre strain E_i); inf disables the mode
    c0: float = np.inf      # matrix-mode onset (I1 - 3); inf disables the mode
    Gf: float = 2.0         # fibre-mode fracture energy, N/mm (= kJ/m^2)
    Gm: float = 2.0         # matrix-mode fracture energy, N/mm
    eps_er: float = 0.05    # erode when psi < eps_er * psi_0 (undamaged)
    ys_min_frac: float = 1e-3  # floor on Ys/Y0 for oversized elements (they over-dissipate; counted)
    regularise: bool = True    # False -> Ys fixed (local damage, mesh-dependent baseline)
    ys_local: float = 0.5      # Ys/Y0 used when regularise is False


def psi_f_of_E(E, p):
    return p["mu"] * p["k1"] / (2 * p["k2"]) * (np.exp(p["k2"] * E**2) - 1.0)


def projected_width(X, T, n):
    """Element extent along unit vectors n (m,2) in material coordinates."""
    proj = np.einsum("mad,md->ma", X[T], n)
    return proj.max(1) - proj.min(1)


class Damage:
    def __init__(self, X, T, A, pmat, pd: DamageParams, zone=None):
        m = len(T)
        self.zone = np.ones(m, bool) if zone is None else zone  # elements allowed to damage
        self.X, self.T, self.A, self.pmat, self.pd = X, T, A, pmat, pd
        self.d_f = np.zeros((m, 2)); self.d_m = np.zeros(m)
        self.kap_f = np.zeros((m, 2)); self.kap_m = np.zeros(m)
        self.on_f = np.zeros((m, 2), bool); self.on_m = np.zeros(m, bool)
        self.Y0_f = np.full((m, 2), np.nan); self.Ys_f = np.full((m, 2), np.nan)
        self.Y0_m = np.full(m, np.nan); self.Ys_m = np.full(m, np.nan)
        self.h_f = np.full((m, 2), np.nan); self.h_m = np.full(m, np.nan)
        self.oversized_f = np.zeros((m, 2), bool); self.oversized_m = np.zeros(m, bool)
        self.alive = np.ones(m, bool)
        self.dissipated = 0.0   # N*mm per unit thickness
        self.eroded = 0.0       # stored energy deleted with eroded elements

    def factors(self):
        s_m = (1.0 - self.d_m) * self.alive
        s_f = (1.0 - self.d_m)[:, None] * (1.0 - self.d_f) * self.alive[:, None]
        return s_m, s_f, self.alive

    def _ys(self, G, h, Y0):
        pd = self.pd
        if not pd.regularise:
            return np.full_like(h, pd.ys_local) * Y0, np.zeros(h.shape, bool)
        ys = G / h - Y0
        over = ys < pd.ys_min_frac * Y0
        return np.where(over, pd.ys_min_frac * Y0, ys), over

    def update(self, F, area):
        """Advance damage from end-of-substep deformation gradients F (m,2,2). Returns #newly eroded."""
        pd, pm = self.pd, self.pmat
        psi_m, psi_f, _, _, J, E = energy_parts(F, self.A, pm)
        C = np.einsum("mki,mkj->mij", F, F)
        I1 = np.einsum("mii->m", C) + 1.0 / J**2
        live = self.alive & (J > 0)
        can = live & self.zone

        # fibre rupture onset
        new_f = can[:, None] & ~self.on_f & (E >= pd.E0)
        if new_f.any():
            Y0 = psi_f_of_E(pd.E0, pm)
            for i in range(2):
                idx = np.nonzero(new_f[:, i])[0]
                h = projected_width(self.X, self.T[idx], self.A[idx, i])
                ys, over = self._ys(0.5 * pd.Gf, h, Y0)
                self.Y0_f[idx, i], self.Ys_f[idx, i], self.h_f[idx, i] = Y0, ys, h
                self.oversized_f[idx, i] = over
            self.on_f |= new_f
        # matrix-mode onset (crack normal = max principal stretch direction, material frame)
        Ym = psi_m + ((1.0 - self.d_f) * psi_f).sum(1)
        new_m = can & ~self.on_m & (I1 - 3.0 >= pd.c0)
        if new_m.any():
            idx = np.nonzero(new_m)[0]
            w, V = np.linalg.eigh(C[idx])
            n = V[:, :, 1]
            h = projected_width(self.X, self.T[idx], n)
            ys, over = self._ys(pd.Gm, h, Ym[idx])
            self.Y0_m[idx], self.Ys_m[idx], self.h_m[idx] = Ym[idx], ys, h
            self.oversized_m[idx] = over
            self.on_m |= new_m

        # softening (history variables only grow)
        d_f_old, d_m_old = self.d_f.copy(), self.d_m.copy()
        self.kap_f = np.where(self.on_f & live[:, None], np.maximum(self.kap_f, psi_f), self.kap_f)
        self.d_f = np.where(self.on_f, 1.0 - np.exp(-np.maximum(self.kap_f - self.Y0_f, 0.0) / self.Ys_f), 0.0)
        self.d_f = np.maximum(self.d_f, d_f_old)
        self.kap_m = np.where(self.on_m & live, np.maximum(self.kap_m, Ym), self.kap_m)
        self.d_m = np.where(self.on_m, 1.0 - np.exp(-np.maximum(self.kap_m - self.Y0_m, 0.0) / self.Ys_m), 0.0)
        self.d_m = np.maximum(self.d_m, d_m_old)

        # dissipation bookkeeping: driving force x damage increment (midpoint in d)
        dd_f, dd_m = self.d_f - d_f_old, self.d_m - d_m_old
        self.dissipated += float((area[:, None] * (1 - 0.5 * (self.d_m + d_m_old))[:, None] * psi_f * dd_f).sum()
                                 + (area * Ym * dd_m).sum())

        # erosion
        psi0 = psi_m + psi_f.sum(1)
        psi = (1 - self.d_m) * (psi_m + ((1 - self.d_f) * psi_f).sum(1))
        damaged = self.on_m | self.on_f.any(1)
        er = live & damaged & (psi0 > 1e-12) & (psi < pd.eps_er * psi0)
        self.eroded += float((area[er] * psi[er]).sum())
        self.alive &= ~er
        return int(er.sum())
