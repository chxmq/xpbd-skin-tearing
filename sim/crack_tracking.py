"""Crack tracking for the crack-band damage model (sim/damage.py); off unless a tracker is attached (Damage.tracker).

Local tracking in the spirit of Cervera and Chiumenti (2006): one crack grows from a prescribed root point on the
notch, and only elements crossed by the tracked crack may start to damage. Every other element stays elastic
(tip_zone, below, adds elements near the tip).

Path. A polyline in the material frame, straight inside each element. It enters an element at a point on the element
boundary (the root, or the previous exit point) and leaves where a ray in the current crack direction meets the
boundary; the next candidate element is the neighbour across that exit edge. The polyline is placed by geometry
alone, so it crosses elements at any angle, whatever the mesh lines. It never passes through a vertex: an exit point
within `vertex_tol` (fraction of the edge length) of a vertex is moved along its edge to that distance. A path through
a vertex would leave the elements around the vertex on both sides of the crack joined at that node, so eroding the
crossed elements would not separate the body; with the shift, every vertex lies on one side of the path, every
uncrossed element lies on one side, and eroding the crossed strip separates the two sides.

Growth. The crack advances by one element when the growth trigger fires: the direction is computed at the current
tip, the candidate that the ray enters is added to the path, and the tip moves to its exit point. At most one element
per damage update, so each segment's direction comes from a field equilibrated with all earlier segments. Triggers:
- ring=None ("own"): the candidate element itself meets the onset criterion of the damage model (fibre rupture
  E_i >= E0, or the inter-fibre route I1 - 3 >= c0 with a taut family). The entered element starts to damage when its
  own criterion is met. The crack can stall: the candidate is set by geometry, and where the path passes close to a
  vertex it may be an element cut only near a corner, whose P1 strain stays below onset while intact elements at the
  tip are far past it.
- ring = r (mm, "ring"): any intact element (live, damage zone, not on the path) with its centroid within r of the
  tip and not behind it ((c - tip).t >= 0) meets the onset criterion: the material at the tip has failed. The entered
  element then starts to soften at once from its current strain (`entered`, used by Damage.update like the
  inter-fibre route: every taut family starts), with its crack-band softening for the same G.
- tip_zone (with ring): elements near the tip may also start to damage, each by its own onset criterion, with the
  crack normal at the tip (normal to the last segment) for h. Without it, the intact elements next to the tip, where
  the P1 strain concentrates, cannot soften and the crack stalls behind them. Damage stays within one ring radius of
  the tracked path; the path still sets the direction.
  - True or "ahead": the zone is the ring itself (within r ahead of the tip). It leaves out the elements beside the
    tip, which at a notch are the overloaded ones, and eroded zone elements can leave the tracked tip behind the
    physical crack front, where nothing may soften.
  - "disc": the zone is every element within r of the tip (ahead, beside or behind), and the path also grows when an
    element within r ahead has already started to damage or been eroded (the tip has failed even if no live element
    there is at onset any more).

Direction (Rankine). Crack faces form normal to the largest principal Cauchy stress. The stress is averaged over the
intact live elements (not on the path) whose centroids lie within `radius` of the tip; the average smooths the
element-to-element scatter of P1 stresses near the tip. With N the material crack normal, the current normal is
n ~ F^-T N and n.sigma.n = (N.S.N) / (N.C^-1.N) (sigma = F S F^T, incompressible), so N maximises that ratio of the
area-weighted averages of the second Piola-Kirchhoff stress S and of C^-1: the generalised eigenproblem S N = mu C^-1 N.
The crack line is T = N rotated by 90 deg, signed to continue the previous segment (at the root: along t0).
The fibres enter only through the stress they carry. The damage model's fracture energy does not depend on the crack
direction (G is split equally over the families), and its inter-fibre route (I1) has no preferred plane, so a rule
that steers the crack along or across a family would add a directional toughness the model does not have.

Crack band. A tracked element's crack normal is the path normal N in that element (not the principal stretch
direction at onset), so h_e is its projected width along N. Softening and erosion are unchanged; only elements that
may start can be eroded. Known limit (both triggers): an element the path cuts only near a corner can stay uneroded for a long
time (its strain stays small and the matrix term never softens), holding the crack shut while the load rises.
"""
import numpy as np
from scipy.linalg import eigh

from .material import energy_parts


def neighbours(T):
    """(m,3): element across the edge opposite local vertex k, -1 on the boundary."""
    nb = -np.ones((len(T), 3), int)
    seen = {}
    for e, tri in enumerate(T):
        for k in range(3):
            key = tuple(sorted((tri[(k + 1) % 3], tri[(k + 2) % 3])))
            if key in seen:
                f, j = seen.pop(key)
                nb[e, k], nb[f, j] = f, e
            else:
                seen[key] = (e, k)
    return nb


class CrackTracker:
    def __init__(self, X, T, root, t0, radius, vertex_tol=1e-3, ring=None, tip_zone=False):
        assert not tip_zone or ring is not None, "the tip zone is the ring"
        self.X, self.T, self.radius, self.vtol, self.ring = np.asarray(X, float), np.asarray(T), radius, vertex_tol, ring
        self.tip_zone = tip_zone
        m = len(T)
        self.nb = neighbours(self.T)
        self.c = self.X[self.T].mean(1)
        P = self.X[self.T]
        self.Minv = np.linalg.inv(np.stack([P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]], axis=2))  # barycentric map
        self.on = np.zeros(m, bool)                 # elements crossed by the path (allowed to damage)
        self.normal = np.full((m, 2), np.nan)       # material crack normal per crossed element
        self.tip = np.asarray(root, float)
        self.t_prev = np.asarray(t0, float) / np.linalg.norm(t0)
        self.points, self.elems, self.dirs = [self.tip.copy()], [], []
        lam = self.bary(np.arange(m), self.tip)
        self.cand = np.nonzero((lam > -1e-9).all(1))[0]  # elements whose closure holds the root
        assert len(self.cand), "root is not on the mesh"
        self.n_clamped = 0                          # steps where the ray entered no candidate (direction clamped)
        self.entered = np.zeros(m, bool)            # ring trigger: element entered in this update (starts at once)
        self.n_forced = 0                           # ring trigger: entered elements below their own onset criterion

    def bary(self, e, P):
        lam12 = np.einsum("...ij,...j->...i", self.Minv[e], np.asarray(P) - self.X[self.T[e, 0]])
        return np.concatenate([1.0 - lam12.sum(-1, keepdims=True), lam12], -1)

    def dbary(self, e, t):
        d12 = self.Minv[e] @ t
        return np.array([-d12.sum(), d12[0], d12[1]])

    def direction(self, dmg, F, area):
        near = dmg.alive & ~self.on & (np.linalg.norm(self.c - self.tip, axis=1) < self.radius)
        near &= F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0] > 0
        s_m, s_f, _ = dmg.factors()
        Fe = F[near]
        _, _, dm, df, _, _ = energy_parts(Fe, dmg.A[near], dmg.pmat)
        Pk = s_m[near, None, None] * dm + (s_f[near, :, None, None] * df).sum(1)
        Fi = np.linalg.inv(Fe)
        w = area[near] / area[near].sum()
        S = np.einsum("m,mij->ij", w, Fi @ Pk)
        B = np.einsum("m,mij->ij", w, Fi @ Fi.transpose(0, 2, 1))
        N = eigh(0.5 * (S + S.T), B)[1][:, -1]
        t = np.array([-N[1], N[0]]) / np.hypot(*N)
        return t if t @ self.t_prev >= 0 else -t

    def _enter(self, t):
        """Candidate the ray from the tip along t enters (most interior one), or (None, best candidate)."""
        best, score = None, -np.inf
        for e in self.cand:
            lam, dl = self.bary(e, self.tip), self.dbary(e, t)
            zero = lam < 1e-9
            sc = dl[zero].min() if zero.any() else np.inf
            if sc > score:
                best, score = e, sc
        return (best, None) if score > -1e-12 else (None, best)

    def _clamp(self, e, t):
        """Ray enters no candidate: turn t the least amount that enters e (5 deg inside the edge the tip is on);
        at a vertex root, aim at the centroid of e."""
        lam = self.bary(e, self.tip)
        zero = np.nonzero(lam < 1e-9)[0]
        if len(zero) != 1:
            d = self.c[e] - self.tip
            return d / np.linalg.norm(d)
        k = zero[0]
        a, b = self.X[self.T[e, (k + 1) % 3]], self.X[self.T[e, (k + 2) % 3]]
        te = (b - a) / np.linalg.norm(b - a)
        te = te if te @ t >= 0 else -te
        nu = self.c[e] - a
        nu = nu - (nu @ te) * te
        nu /= np.linalg.norm(nu)
        return np.cos(np.radians(5.0)) * te + np.sin(np.radians(5.0)) * nu

    def grow(self, t):
        """Extend the path through one element along t (unit, material frame). Returns the element."""
        e, fallback = self._enter(t)
        if e is None:
            self.n_clamped += 1
            e, t = fallback, self._clamp(fallback, t)
        lam, dl = self.bary(e, self.tip), self.dbary(e, t)
        out = (dl < -1e-12) & (lam > 1e-9)
        s = np.where(out, lam / np.where(out, -dl, 1.0), np.inf)
        k = int(np.argmin(s))
        lq = lam + s[k] * dl
        lq[k] = 0.0
        j = (k + 1) % 3 if lq[(k + 1) % 3] < lq[(k + 2) % 3] else (k + 2) % 3   # the smaller one on the exit edge
        if lq[j] < self.vtol:  # exit near the vertex opposite j: keep vtol of the edge length away from it
            i = 3 - k - j
            lq[i], lq[j] = 1.0 - self.vtol, self.vtol
        q = lq @ self.X[self.T[e]]
        seg = q - self.tip
        self.on[e] = True
        self.normal[e] = np.array([-seg[1], seg[0]]) / np.linalg.norm(seg)
        self.elems.append(int(e)); self.dirs.append(seg / np.linalg.norm(seg)); self.points.append(q)
        self.tip, self.t_prev = q, seg / np.linalg.norm(seg)
        f = self.nb[e, k]
        self.cand = np.array([f] if f >= 0 and not self.on[f] else [], int)
        return int(e)

    def advance(self, dmg, F, E, I1, area, can):
        """Hook for Damage.update (before onset): grow by one element if a candidate meets the onset criterion.
        Returns the mask of elements allowed to damage."""
        self.entered[:] = False
        allowed = self.on
        if len(self.cand):
            if self.ring is None:
                look = self.cand
            else:
                d = self.c - self.tip
                near = ~self.on & (np.linalg.norm(d, axis=1) < self.ring)
                look = np.nonzero(near & (d @ self.t_prev >= 0))[0]
            if self.tip_zone:
                zone = np.nonzero(near)[0] if self.tip_zone == "disc" else look
                self.normal[zone] = (-self.t_prev[1], self.t_prev[0])
                allowed = self.on.copy()
                allowed[zone] = True
            pd, e0 = dmg.pd, dmg.e0_scale
            onset = can & ((E >= pd.E0 * e0[:, None]).any(1) | ((I1 - 3.0 >= pd.c0 * e0) & (E > 0).any(1)))
            hit = onset[look].any()
            if self.tip_zone == "disc":
                hit = hit or dmg.on_f[look].any() or not dmg.alive[look].all()
            t = self.direction(dmg, F, area) if hit else None
            if hit and self.ring is None and len(look) > 1:  # vertex root: the entered element itself must be at onset
                e, fallback = self._enter(t)
                hit = onset[fallback if e is None else e]
            if hit:
                e = self.grow(t)
                self.entered[e] = self.ring is not None
                self.n_forced += int(self.ring is not None and not onset[e])
                allowed[e] = True
        return allowed
