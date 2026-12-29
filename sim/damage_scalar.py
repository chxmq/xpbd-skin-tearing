"""Isotropic scalar damage with crack-band regularisation (conventional reference model).

One damage variable d per element acts on the total strain energy: psi = (1 - d) psi0(F), psi0 the undamaged energy of
the material (sim/material.energy_parts; with k1 = 0 the neo-Hookean matrix alone). Damage is driven by the energy norm
tau = sqrt(2 kappa), kappa = running max of psi0 (strain-energy damage of Simo and Ju 1987, as used by Oliver 1989).
Onset when psi0 >= psi_on (tau0 = sqrt(2 psi_on)). Linear softening in tau:
  (1 - d) tau = tau0 (tau_u - tau) / (tau_u - tau0)   for tau0 <= tau <= tau_u,   d = 1 for tau >= tau_u,
which is the linear stress-strain softening branch for a linear elastic material. Because d depends on kappa alone, the
energy dissipated per unit volume up to d = 1 under monotone loading is, for any psi0(F),
  g = int psi0 dd = tau0 tau_u / 2.
The crack-band rule g h = G gives tau_u = 2 G / (h tau0). h = element width projected on the crack normal (Oliver 1989),
the normal taken as the max principal stretch direction at onset in the material frame and fixed then (as in
sim/damage.py). Snap-back if h >= G / psi_on ("oversized"): tau_u is then floored at (1 + es_min) tau0 and the element
over-dissipates (counted).
An element is removed when d reaches 1. Its stored energy is then zero, so nothing is booked as eroded.
Dissipation increment psi0(F) dd at the current state, as in sim/damage.py: the energy a staggered damage update removes
at fixed deformation.
Same interface as sim.damage.Damage (factors, update, dissipated, eroded, alive and the per-element arrays read by the
E3 scripts). Column 0 of the per-family arrays holds the element values (d_f, on_f, D_f, h, oversized; Y0 = g with
s_on = Es = 0, so Y0 + s_on Es = g); column 1 is unused (d = 0, never started).
"""
import numpy as np

from .damage import Damage, DamageParams, projected_width, regular_F
from .material import energy_parts


class ScalarDamage(Damage):
    def __init__(self, X, T, A, pmat, pd: DamageParams, zone=None, e0_scale=None, psi_on=np.inf):
        """pd.Gf is the fracture energy G (N/mm), pd.es_min the relative floor of tau_u - tau0; psi_on (MPa) the onset
        energy density. The other DamageParams fields and e0_scale are not used."""
        super().__init__(X, T, A, pmat, pd, zone=zone)
        self.psi_on = float(psi_on)
        self.tau0 = np.sqrt(2.0 * self.psi_on)
        self.tau_u = np.full(len(T), np.nan)
        self.kappa = np.zeros(len(T))

    def factors(self):
        s = (1.0 - self.d_f[:, 0]) * self.alive
        return s, np.repeat(s[:, None], 2, axis=1), self.alive

    def update(self, F, area, dt=0.0):
        """Advance damage from the deformation gradients F (m,2,2). Returns the number of elements removed."""
        F, bad = regular_F(F)
        psi_m, psi_f, _, _, J, _ = energy_parts(F, self.A, self.pmat)
        psi0 = psi_m + psi_f.sum(1)
        live = self.alive & (J > 0) & ~bad  # inverted elements are never updated, as in Damage
        on = self.on_f[:, 0]
        new = live & self.zone & ~on & (psi0 >= self.psi_on)
        if new.any():
            el = np.nonzero(new)[0]
            C = np.einsum("mki,mkj->mij", F[el], F[el])
            h = projected_width(self.X, self.T[el], np.linalg.eigh(C)[1][:, :, 1])
            tau_u = 2.0 * self.pd.Gf / (h * self.tau0)
            over = tau_u < (1.0 + self.pd.es_min) * self.tau0
            self.tau_u[el] = np.where(over, (1.0 + self.pd.es_min) * self.tau0, tau_u)
            self.h[el, 0], self.oversized[el, 0] = h, over
            self.Y0[el, 0], self.s_on[el, 0], self.Es[el, 0] = 0.5 * self.tau0 * self.tau_u[el], 0.0, 0.0
            self.on_f[el, 0] = True
            on = self.on_f[:, 0]
        self.kappa = np.where(on & live, np.maximum(self.kappa, psi0), self.kappa)
        tau = np.sqrt(2.0 * self.kappa)
        with np.errstate(invalid="ignore", divide="ignore"):
            keep = self.tau0 * (self.tau_u - tau) / ((self.tau_u - self.tau0) * tau)
        d_old = self.d_f[:, 0].copy()
        d = np.maximum(np.where(on, 1.0 - np.clip(keep, 0.0, 1.0), 0.0), d_old)
        dd = (d - d_old) * live
        self.dissipated += float((area * psi0 * dd).sum())
        self.D_f[:, 0] += psi0 * dd
        self.d_f[:, 0] = np.where(live, d, d_old)
        er = live & (self.d_f[:, 0] >= 1.0)
        self.eroded += float((area[er] * (1.0 - self.d_f[er, 0]) * psi0[er]).sum())  # zero: d = 1 stores nothing
        self.alive &= ~er
        return int(er.sum())
