"""Fibre-resolved damage with crack-band regularisation (numpy reference version).

Each fibre family i of an element softens from its own onset:
  onset when E_i >= E0 (fibre rupture) or when the element's inter-fibre criterion I1 - 3 >= c0 is met
  (then every taut family starts softening from its current strain).
Strain-driven exponential softening of the effective fibre stress s(E) = d psi_f / dE:
  (1 - d_i) s0(chi) = s0(E_on) exp(-(chi - E_on)/Es),  chi = running max of E_i after onset,
so the fibre stress drops immediately after onset for any element size (the GOH fibre stiffens, so an
energy-driven law would harden after onset on fine meshes and spread damage instead of localising).
Dissipated energy per unit volume under monotone loading is exactly
  g = psi_f(E_on) + s0(E_on) * Es          (work = int_0^E_on s0 dE + int s0(E_on) e^{-x/Es} dx)
and the crack-band rule h*g = G_i gives Es = (G_i/h - Y0)/s0(E_on). Snap-back if h > G_i/Y0 ("oversized").
G is split equally between the two families (a crack crossing both dissipates G). h = projected element
width along the crack normal, taken as the max principal stretch direction at onset (material frame).
The matrix term is never damaged; it is removed by erosion (psi < eps_er * psi_0), and booked as eroded.

Options (default off; with them off the model is the one above):
R1 (budget=True), per-family erosion with an energy budget. D_i = int psi_f,i dd_i is tracked per family (per unit
volume, like g_i). Family i is removed (d_i := 1, constraint gone) once (g_i - D_i) < eps_b g_i, g_i = Y0_i + s0_i Es_i
(Es as set at onset, floored for oversized elements); its stored (1 - d_i) psi_f,i is booked as eroded. This
replaces the eps_er test: the element (the undamaged matrix) is removed, its stored energy booked as eroded, once every
started family is removed and every never-started family is slack (E_i <= 0). The matrix carries no fracture energy
(G is split over the families), so it is kept only while a family can still dissipate or carry load. A started family
that is slack keeps the element (its residual budget can still be spent on reloading); a never-started taut family
keeps it too (intact fibres bridge the crack). Inverted elements (J <= 0) are never updated.
R2 (tau_c > 0), bounded damage rate (delay-damage type): d may grow by at most dt / tau_c per update, dt the physical
time since the last update (XPBD substep). Combined with dd_max by the smaller of the two caps.
Crack tracking (Damage.tracker, a sim.crack_tracking.CrackTracker; None = off): only elements on the tracked path
(with tip_zone also those near its tip) may start to damage, and their crack normal for h is the path normal instead of
the max principal stretch direction; with its ring trigger, an element the crack enters starts at once from its current
strain (as the inter-fibre route).
"""
from dataclasses import dataclass
import numpy as np
from .material import energy_parts


# default onset parameters of the tear runs: E2 fit (goh_Middle, FM) with 85 mm free length. E3_ONSET=e2 and E4_ONSET=e2 take the
# fit with 68 mm from results/e2_calibration.json instead.
ONSET_E3_E6 = dict(E0=0.35376711964787894, c0=0.8042332548913427)


@dataclass
class DamageParams:
    E0: float = np.inf      # fibre-rupture onset (GOH fibre strain E_i); inf disables
    c0: float = np.inf      # inter-fibre onset (I1 - 3); inf disables
    Gf: float = 2.0         # fracture energy, N/mm (= kJ/m^2), split equally over the two families
    eps_er: float = 0.05    # erode when psi < eps_er * psi_0 (undamaged, same deformation)
    es_min: float = 1e-4    # floor on Es for oversized elements (they over-dissipate; counted)
    regularise: bool = True # False -> fixed Es (local damage, mesh-dependent baseline)
    es_local: float = 0.05  # Es used when regularise is False
    instant: bool = False   # True -> element erodes at onset (naive threshold baseline)
    dd_max: float = 1.0     # max damage increment per update (1 = off); <1 lets the strain field re-equilibrate
    band: float = 1.0       # crack-band thickness factor beta: eroded bands on P1 triangles are ~beta projected widths thick
    budget: bool = False    # R1: per-family removal when the dissipation budget g_i is spent (replaces eps_er erosion)
    eps_b: float = 0.01     # R1: a family is removed when its residual budget (g_i - D_i) < eps_b * g_i
    tau_c: float = 0.0      # R2: damage-rate time scale (s); d grows by at most dt / tau_c per update; 0 = off


def psi_f_of_E(E, p):
    return p["mu"] * p["k1"] / (2 * p["k2"]) * (np.exp(p["k2"] * E**2) - 1.0)


def s_of_E(E, p):
    return p["mu"] * p["k1"] * E * np.exp(np.minimum(p["k2"] * E**2, 60.0))


def projected_width(X, T, n):
    """Element extent along unit vectors n (m,2) in material coordinates."""
    proj = np.einsum("mad,md->ma", X[T], n)
    return proj.max(1) - proj.min(1)


def regular_F(F):
    """F with collapsed elements (det F = 0) replaced by the identity, so 1/J stays finite, and their mask."""
    bad = F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0] == 0.0
    return (np.where(bad[:, None, None], np.eye(2), F) if bad.any() else F), bad


class Damage:
    def __init__(self, X, T, A, pmat, pd: DamageParams, zone=None, e0_scale=None):
        m = len(T)
        self.e0_scale = np.ones(m) if e0_scale is None else e0_scale  # factor on E0 and c0 per element (variant "levine")
        self.X, self.T, self.A, self.pmat, self.pd = X, T, A, pmat, pd
        self.zone = np.ones(m, bool) if zone is None else zone  # elements allowed to damage
        self.d_f = np.zeros((m, 2))
        self.on_f = np.zeros((m, 2), bool)
        self.mode = np.zeros((m, 2), np.int8)  # 1 fibre rupture, 2 inter-fibre
        self.E_on = np.full((m, 2), np.nan); self.s_on = np.full((m, 2), np.nan)
        self.Y0 = np.full((m, 2), np.nan); self.Es = np.full((m, 2), np.nan)
        self.chi = np.zeros((m, 2)); self.h = np.full((m, 2), np.nan)
        self.oversized = np.zeros((m, 2), bool)
        self.alive = np.ones(m, bool)
        self.D_f = np.zeros((m, 2))            # dissipated energy per unit volume, per family (R1 budget)
        self.off_f = np.zeros((m, 2), bool)    # family removed because its budget was spent (R1)
        self.dissipated = 0.0   # N*mm per unit thickness
        self.eroded = 0.0       # stored energy deleted with eroded elements
        self.tracker = None     # optional crack tracker (sim/crack_tracking.py); None = off

    # read by experiments/e2_calibration.py
    @property
    def oversized_f(self):
        return self.oversized

    @property
    def oversized_m(self):
        return np.zeros(len(self.T), bool)

    def factors(self):
        s_m = self.alive.astype(float)
        s_f = (1.0 - self.d_f) * self.alive[:, None]
        return s_m, s_f, self.alive

    def update(self, F, area, dt=0.0):
        """Advance damage from end-of-substep deformation gradients F (m,2,2); dt (s) is the time since the last
        update, used only by R2 (tau_c > 0). Returns #newly eroded."""
        pd, pm = self.pd, self.pmat
        F, bad = regular_F(F)
        psi_m, psi_f, _, _, J, E = energy_parts(F, self.A, pm)
        C = np.einsum("mki,mkj->mij", F, F)
        I1 = np.einsum("mii->m", C) + 1.0 / J**2
        live = self.alive & (J > 0) & ~bad
        can = live & self.zone
        if self.tracker is not None:  # grows the tracked path; returns the elements that may start
            can = can & self.tracker.advance(self, F, E, I1, area, can)

        rupt = can[:, None] & (E >= pd.E0 * self.e0_scale[:, None])
        inter = (can & (I1 - 3.0 >= pd.c0 * self.e0_scale))[:, None] & (E > 0)
        if self.tracker is not None:  # an element the tracked crack just entered starts like the inter-fibre route
            inter |= (can & self.tracker.entered)[:, None] & (E > 0)
        new = ~self.on_f & (rupt | inter)
        if new.any():
            el = np.nonzero(new.any(1))[0]
            n = np.linalg.eigh(C[el])[1][:, :, 1] if self.tracker is None else self.tracker.normal[el]  # max principal stretch direction, or the tracked normal
            h_el = projected_width(self.X, self.T[el], n)
            hm = np.full(len(self.T), np.nan); hm[el] = h_el
            for i in range(2):
                idx = np.nonzero(new[:, i])[0]
                # return to the onset surface: a strain that jumped past E0 within one update started
                # softening at E0 (rupture route); inter-fibre onsets start from the current strain (< E0)
                Eon = np.where(rupt[idx, i], np.minimum(E[idx, i], pd.E0 * self.e0_scale[idx]), E[idx, i])
                Y0, s0, h = psi_f_of_E(Eon, pm), s_of_E(Eon, pm), hm[idx]
                if pd.instant:
                    Es, over = np.full_like(Eon, pd.es_min), np.zeros(len(idx), bool)
                elif pd.regularise:
                    Es = (0.5 * pd.Gf / (pd.band * h) - Y0) / s0
                    over = Es < pd.es_min
                    Es = np.where(over, pd.es_min, Es)
                else:
                    Es, over = np.full_like(Eon, pd.es_local), np.zeros(len(idx), bool)
                self.E_on[idx, i], self.s_on[idx, i], self.Y0[idx, i] = Eon, s0, Y0
                self.Es[idx, i], self.h[idx, i], self.oversized[idx, i] = Es, h, over
                self.chi[idx, i] = Eon
                self.mode[idx, i] = np.where(rupt[idx, i], 1, 2)
            self.on_f |= new

        d_old = self.d_f.copy()
        self.chi = np.where(self.on_f & live[:, None], np.maximum(self.chi, E), self.chi)
        with np.errstate(invalid="ignore", divide="ignore"):
            keep = self.s_on / s_of_E(self.chi, pm) * np.exp(-(self.chi - self.E_on) / self.Es)
        d = np.where(self.on_f, 1.0 - np.clip(keep, 0.0, 1.0), 0.0)
        if pd.instant:
            d = np.where(self.on_f, 1.0, 0.0)
        if pd.tau_c > 0:
            assert dt > 0, "R2 needs the time step"
            cap = min(pd.dd_max, dt / pd.tau_c)
        else:
            cap = pd.dd_max
        self.d_f = np.maximum(np.minimum(d, d_old + cap), d_old)
        held = bad | (self.alive & (J <= 0))  # collapsed or inverted: never updated (R2 would advance d)
        self.d_f[held] = d_old[held]
        dd = self.d_f - d_old
        self.dissipated += float((area[:, None] * live[:, None] * psi_f * dd).sum())
        self.D_f += live[:, None] * psi_f * dd

        psi0 = psi_m + psi_f.sum(1)
        damaged = self.on_f.any(1)
        r1 = pd.budget and not pd.instant  # instant variants erode at onset; they have no softening budget
        if r1:
            with np.errstate(invalid="ignore"):  # g is nan before onset
                spent = self.on_f & ~self.off_f & live[:, None] & \
                    (self.D_f >= (1.0 - pd.eps_b) * (self.Y0 + self.s_on * self.Es))
            self.eroded += float((area[:, None] * spent * (1.0 - self.d_f) * psi_f).sum())
            self.d_f[spent] = 1.0
            self.off_f |= spent
        psi = psi_m + ((1 - self.d_f) * psi_f).sum(1)
        if r1:
            er = live & damaged & (self.off_f | (~self.on_f & (E <= 0.0))).all(1)
        else:
            er = live & damaged & (psi0 > 1e-12) & ((psi < pd.eps_er * psi0) | (pd.instant & damaged))
        self.eroded += float((area[er] * psi[er]).sum())
        self.alive &= ~er
        return int(er.sum())
