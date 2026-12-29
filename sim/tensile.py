"""Displacement-controlled tensile test on a strip/dog-bone with the quasi-static Newton solver."""
import numpy as np
from .material import fibre_dirs
from .qs import QS
from .damage import Damage
from .mesh import DOGBONE


# default clamps leave 68 mm free: "The length of the unclamped specimen was 68 mm" (Ni Annaidh et al. 2012, arXiv:1203.4733, Sec. 2.5)
def run_tensile(X, T, langer_angle, pmat, pdmg=None, grips="clamped", clamp_len=(DOGBONE["L"] - 68.0) / 2,
                gauge=(DOGBONE["grip"] + DOGBONE["taper"], DOGBONE["grip"] + DOGBONE["taper"] + DOGBONE["gauge"]),
                w0=DOGBONE["w_gauge"], d_lam=0.0025, lam_max=1.8, stop_drop=0.5, max_stag=40, verbose=False, p_stop=np.inf,
                damage_zone=(DOGBONE["grip"], DOGBONE["L"] - DOGBONE["grip"]), e0_scale=None):
    L = X[:, 0].max()
    m = len(T)
    A = fibre_dirs(langer_angle, pmat["gamma"], m)
    qs = QS(X, T, A, pmat)
    cx = X[T].mean(1)[:, 0]
    dzone = (cx > damage_zone[0]) & (cx < damage_zone[1])
    dmg = Damage(X, T, A, pmat, pdmg, zone=dzone, e0_scale=e0_scale) if pdmg is not None else None
    left, right = X[:, 0] < clamp_len + 1e-9, X[:, 0] > L - clamp_len - 1e-9
    fixed = np.zeros((len(X), 2), bool)
    fixed[left | right, 0] = True
    if grips == "clamped":
        fixed[left | right, 1] = True
    else:  # sliding grips: pin one node in y to remove the rigid mode
        fixed[np.argmin(np.abs(X[:, 1]) + X[:, 0]), 1] = True
    fixed = fixed.ravel()
    h_mark = 0.6 * np.median(np.sqrt(2 * qs.area))
    ga = np.abs(X[:, 0] - gauge[0]) < h_mark
    gb = np.abs(X[:, 0] - gauge[1]) < h_mark
    L_gauge = X[gb, 0].mean() - X[ga, 0].mean()
    L_free = L - 2 * clamp_len
    zone = dzone

    x = X.copy()
    ones_f = np.ones((m, 2)); ones_m = np.ones(m); alive = np.ones(m, bool)
    rows, peak, u = [], 0.0, 0.0
    lam_g = 1.0
    first_on = None  # elements of the first damage update with an onset: row index, centroids, route per family
    while lam_g < lam_max:
        du = d_lam * L_gauge  # gauge strains faster than the clamp-to-clamp average; fine steps
        u += du
        x[~(left | right), 0] += du * (X[~(left | right), 0] - clamp_len) / L_free
        x[right, 0] = X[right, 0] + u
        for it in range(max_stag):
            s_m, s_f, alive = dmg.factors() if dmg else (ones_m, ones_f, alive)
            x, nit, ok = qs.solve(x, fixed, s_m, s_f, alive)
            if not ok and verbose:
                print("newton not converged at u=%.3f" % u)
            if dmg is None:
                break
            d_old = dmg.d_f.copy()
            n_er = dmg.update(qs.element_F(x), qs.area)
            if first_on is None and dmg.on_f.any():
                k = np.nonzero(dmg.on_f.any(1))[0]
                first_on = dict(row=len(rows), xy=X[T[k]].mean(1).tolist(), mode=dmg.mode[k].tolist())
            if n_er == 0 and np.abs(dmg.d_f - d_old).max() < 1e-3:
                break
        s_m, s_f, alive = dmg.factors() if dmg else (ones_m, ones_f, alive)
        f = qs.internal_force(x, s_m, s_f, alive)
        P = f[right, 0].sum() / w0
        lam_g = (x[gb, 0].mean() - x[ga, 0].mean()) / L_gauge
        F = qs.element_F(x)
        from .material import energy_parts
        _, _, _, _, J, E = energy_parts(F, A, pmat)
        C = np.einsum("mki,mkj->mij", F, F)
        I1 = np.einsum("mii->m", C) + 1.0 / J**2
        za = zone & alive
        rows.append(dict(u=u, lam_gauge=lam_g, lam_clamp=1 + u / L_free, P=P,
                         Emax=float(E[za].max()), I1m3max=float((I1[za] - 3).max()),
                         dissipated=dmg.dissipated if dmg else 0.0, eroded=dmg.eroded if dmg else 0.0,
                         n_dead=int((~alive).sum()), stag=it + 1))
        if verbose:
            r = rows[-1]
            print("lam=%.4f P=%.3f Emax=%.4f I1-3=%.4f dead=%d stag=%d" % (r["lam_gauge"], P, r["Emax"], r["I1m3max"], r["n_dead"], r["stag"]))
        peak = max(peak, P)
        if (dmg is not None and P < stop_drop * peak) or P > p_stop:
            break
    return rows, dict(x=x, dmg=dmg, A=A, qs=qs, first_onset=first_on)
