"""GOH skin model (Ni Annaidh et al. 2012b) as an incompressible plane-stress membrane.

Units: mm, MPa (N/mm^2), energy density MJ/m^3 == MPa.
psi(F) = (1-d_m)*mu/2 (I1-3) + sum_i (1-d_i) * mu*k1/(2 k2) (exp(k2 E_i^2) - 1) [E_i > 0]
with I1 = tr C + 1/det C (lambda3^2 = 1/det C), E_i = kappa*I1 + (1-3kappa)*I4_i - 1.
This is Eq. (6) of arXiv:1203.4733 written per fibre family (two families -> mu*k1/k2 total).
"""
import numpy as np
from scipy.optimize import brentq

# arXiv:1203.4733, abstract + Table 2 (verified from the PDF text).
GOH_SKIN = dict(mu=0.2014, k1=243.6, k2=0.1327, kappa=0.1404, gamma=np.deg2rad(41.0))


def fibre_dirs(langer_angle, gamma, n=1):
    """Two fibre families at langer_angle +/- gamma (radians, from the x/load axis)."""
    a = np.array([[np.cos(langer_angle + gamma), np.sin(langer_angle + gamma)],
                  [np.cos(langer_angle - gamma), np.sin(langer_angle - gamma)]])
    return np.broadcast_to(a, (n, 2, 2)).copy()  # (n_elem, family, xy)


def energy_parts(F, A, p):
    """Per-element undamaged energy densities and their F-gradients.

    F: (n,2,2), A: (n,2,2) fibre unit vectors in the reference frame.
    Returns psi_m (n,), psi_f (n,2), dpsi_m (n,2,2), dpsi_f (n,2,2,2), J (n,).
    """
    mu, k1, k2, kap = p["mu"], p["k1"], p["k2"], p["kappa"]
    J = F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0]
    Finv_T = np.empty_like(F)
    Finv_T[:, 0, 0] = F[:, 1, 1] / J
    Finv_T[:, 1, 1] = F[:, 0, 0] / J
    Finv_T[:, 0, 1] = -F[:, 1, 0] / J
    Finv_T[:, 1, 0] = -F[:, 0, 1] / J
    trC = np.einsum("nij,nij->n", F, F)
    I1 = trC + 1.0 / J**2
    dI1 = 2.0 * F - 2.0 * Finv_T / J[:, None, None] ** 2
    psi_m = 0.5 * mu * (I1 - 3.0)
    dpsi_m = 0.5 * mu * dI1
    Fa = np.einsum("nij,nfj->nfi", F, A)  # (n,2,2): F a_f
    I4 = np.einsum("nfi,nfi->nf", Fa, Fa)
    E = kap * I1[:, None] + (1.0 - 3.0 * kap) * I4 - 1.0
    on = E > 0.0
    ex = np.exp(np.minimum(k2 * E**2, 60.0))  # cap only reached at E > 21 (unphysical); avoids overflow in line searches
    psi_f = np.where(on, mu * k1 / (2.0 * k2) * (ex - 1.0), 0.0)
    coef = np.where(on, mu * k1 * E * ex, 0.0)  # d psi_f / dE
    dI4 = 2.0 * np.einsum("nfi,nfj->nfij", Fa, A)
    dpsi_f = coef[:, :, None, None] * (kap * dI1[:, None] + (1.0 - 3.0 * kap) * dI4)
    return psi_m, psi_f, dpsi_m, dpsi_f, J, E


# ---------- closed-form uniaxial response, Eqs. (9)-(11) and (16) of arXiv:1203.4733 ----------
# Independent of energy_parts: used to verify it.

def _alpha(l1, l2, p, g):
    kap = p["kappa"]
    return kap * (l1**2 + l2**2 + l1**-2 * l2**-2) + (1 - 3 * kap) * (l1**2 * np.cos(g)**2 + l2**2 * np.sin(g)**2) - 1


def analytic_uniaxial(l1, p, g):
    """Symmetric two-family specimen (fibres at +/-g to the load axis), uniaxial tension.
    Returns (lambda2, Cauchy sigma11, nominal stress P11 = sigma11/lambda1)."""
    mu, k1, k2, kap = p["mu"], p["k1"], p["k2"], p["kappa"]

    def eq11(l2):
        a = max(_alpha(l1, l2, p, g), 0.0)  # tension-only fibres, as in energy_parts
        return (l2**2 - l1**-2 * l2**-2) + 4 * k1 * a * np.exp(k2 * a**2) * (
            kap * (l2**2 - l1**-2 * l2**-2) + (1 - 3 * kap) * l2**2 * np.sin(g)**2)

    # eq11 can have spurious roots on the compressed-fibre branch; take the largest root.
    grid = np.linspace(0.2, 1.0 + 1e-9, 2001)
    v = np.array([eq11(x) for x in grid])
    i = np.nonzero(np.sign(v[:-1]) != np.sign(v[1:]))[0][-1]
    l2 = brentq(eq11, grid[i], grid[i + 1])
    a = _alpha(l1, l2, p, g)
    s11 = mu * (l1**2 - l1**-2 * l2**-2) + 4 * mu * k1 * max(a, 0.0) * np.exp(k2 * a**2) * (
        kap * (l1**2 - l1**-2 * l2**-2) + (1 - 3 * kap) * l1**2 * np.cos(g)**2)
    return l2, s11, s11 / l1


def analytic_E1(p, g):
    """Infinitesimal Young modulus along the load axis, Eq. (16)."""
    k1, kap = p["k1"], p["kappa"]
    c, s = np.cos(g), np.sin(g)
    return p["mu"] * (3 + 8 * k1 * (1 - 3 * kap)**2 * (1 - 3 * c**2 * s**2)) / (1 + 2 * k1 * (1 - 3 * kap)**2 * s**4)
