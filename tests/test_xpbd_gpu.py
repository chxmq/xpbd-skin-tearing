"""GPU XPBD (sim.xpbd_gpu) against sim.damage_nb.step_coupled swept in the same colored order, for the fibre crack
band and the one-variable crack band on three membranes, and the coloring itself. The comparison is skipped without
CuPy; with it a CUDA device is needed."""
import numpy as np
import pytest

from experiments import e3_scalar as S
from sim import mesh, xpbd, xpbd_gpu
from sim.damage import ONSET_E3_E6, DamageParams
from sim.damage_nb import DamageNB, ScalarDamageNB, step_coupled
from sim.material import GOH_SKIN, fibre_dirs, rubber

X, T = mesh.rectangle(4.0, 2.0, 0.4, seed=1)
A = fibre_dirs(np.pi / 2, GOH_SKIN["gamma"], len(T))
FIXED = (X[:, 1] < 1e-9) | (X[:, 1] > 2.0 - 1e-9)
PD = DamageParams(Gf=5.0, E0=ONSET_E3_E6["E0"], c0=ONSET_E3_E6["c0"])
LAWS = {"fiber": (GOH_SKIN, DamageNB, {}), "one": (GOH_SKIN, ScalarDamageNB, dict(psi_on=S.PSI_ON)), "scalar": (S.NH, ScalarDamageNB, dict(psi_on=S.PSI_ON)),
        "rubber": (rubber(9.0, 6.0), ScalarDamageNB, dict(psi_on=6.0))}


def test_colors_share_no_node():
    c = xpbd_gpu.colors(T)
    for k in range(c.max() + 1):
        t = T[c == k].ravel()
        assert len(np.unique(t)) == len(t)
    assert c.max() < 12


@pytest.mark.parametrize("law", list(LAWS))
def test_gpu_equals_cpu_in_the_same_order(law):
    pytest.importorskip("cupy")
    p, model, kw = LAWS[law]
    out = []
    for gpu in (False, True):
        dmg = model(X, T, A, p, PD, **kw)
        st = xpbd.make_state(X, T, A, 1.1e-9, FIXED)
        st.order = xpbd_gpu.color_order(T)
        for k in range(1, 61):
            tg = X.copy(); tg[:, 1] = 1.0 + (1.0 + 1.4 * k / 60) * (X[:, 1] - 1.0); tg[:, 0] += 0.2 * k / 60 * (X[:, 1] > 1.0)
            (xpbd_gpu.step_coupled if gpu else step_coupled)(st, dmg, 25 * 1.6e-7, 25, tg)
        out.append((st, dmg))
    (a, da), (b, db) = out
    assert (~da.alive).any() and da.alive.any() and a.n_inverted == b.n_inverted and a.substeps == b.substeps
    for k in ("alive", "on_f", "oversized"):
        assert np.array_equal(getattr(da, k), getattr(db, k)), k
    for k in ("d_f", "D_f", "h", "Y0", "Es"):
        assert np.allclose(getattr(da, k), getattr(db, k), rtol=1e-7, atol=1e-9, equal_nan=True), k
    assert np.allclose(a.x, b.x, atol=1e-8) and np.isclose(da.dissipated, db.dissipated, rtol=1e-8)
