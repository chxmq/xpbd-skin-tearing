"""GPU explicit FEM (sim.fem_gpu) against the CPU solver (sim.fem_explicit): a small sheet pulled until elements erode, for
the fibre crack band and the one-variable crack band on three membranes. Skipped without CuPy; with it a CUDA device is needed."""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from experiments import e3_scalar as S  # noqa: E402
from sim import fem_explicit as fem, fem_gpu, mesh, xpbd  # noqa: E402
from sim.damage import ONSET_E3_E6, DamageParams  # noqa: E402
from sim.damage_nb import DamageNB, ScalarDamageNB  # noqa: E402
from sim.material import GOH_SKIN, fibre_dirs, rubber  # noqa: E402

X, T = mesh.rectangle(4.0, 2.0, 0.4, seed=1)
A = fibre_dirs(np.pi / 2, GOH_SKIN["gamma"], len(T))
FIXED = (X[:, 1] < 1e-9) | (X[:, 1] > 2.0 - 1e-9)
PD = DamageParams(Gf=5.0, E0=ONSET_E3_E6["E0"], c0=ONSET_E3_E6["c0"])
LAWS = {"fiber": (GOH_SKIN, DamageNB, {}), "one": (GOH_SKIN, ScalarDamageNB, dict(psi_on=S.PSI_ON)),
        "scalar": (S.NH, ScalarDamageNB, dict(psi_on=S.PSI_ON)),
        "rubber": (rubber(9.0, 6.0), ScalarDamageNB, dict(psi_on=6.0))}


@pytest.mark.parametrize("law", list(LAWS))
def test_gpu_equals_cpu(law):
    p, model, kw = LAWS[law]
    out = []
    for adv in (fem.advance, fem_gpu.advance):
        dmg = model(X, T, A, p, PD, **kw)
        st = xpbd.make_state(X, T, A, 1.1e-9, FIXED)
        fem.prepare(st, 1.1e-9, p, dmg)
        for k in range(1, 41):                       # sheared pull, so that the state is not homogeneous
            lam = 1.0 + 1.4 * k / 40
            tg = X.copy(); tg[:, 1] = 1.0 + lam * (X[:, 1] - 1.0); tg[:, 0] += 0.2 * k / 40 * (X[:, 1] > 1.0)
            adv(st, dmg, 5e-6, tg, sf=0.4)
        out.append((st, dmg))
    (a, da), (b, db) = out
    assert (~da.alive).any() and da.alive.any() and da.dissipated > 0        # the pull exercised onset, softening and removal
    assert a.steps == b.steps and a.n_inverted == b.n_inverted
    for k in ("alive", "on_f", "oversized"):
        assert np.array_equal(getattr(da, k), getattr(db, k)), k
    for k in ("d_f", "D_f", "h", "Y0", "Es"):
        assert np.allclose(getattr(da, k), getattr(db, k), rtol=1e-8, atol=1e-10, equal_nan=True), k
    assert np.allclose(a.x, b.x, atol=1e-9) and np.allclose(a.v, b.v, rtol=1e-6, atol=1e-3)
    assert np.isclose(da.dissipated, db.dissipated, rtol=1e-9) and np.isclose(da.eroded, db.eroded, rtol=1e-8, atol=1e-12)
    assert np.isclose(a.dt_ratio_max, b.dt_ratio_max, rtol=1e-8) and np.isclose(a.dt_min, b.dt_min, rtol=1e-8)
