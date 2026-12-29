"""Ablation variants of the crack bands (sim.damage_nb._update_variant): with nothing changed the variant code is the
fibre crack band, with every choice changed it is the one-variable crack band; energy that one element dissipates."""
import numpy as np
import pytest

from experiments import e3_ablation as E
from experiments import e3_scalar as S
from sim import damage_nb as D
from sim import mesh, xpbd
from sim.damage import ONSET_E3_E6, DamageParams
from sim.material import GOH_SKIN, fibre_dirs

PD = DamageParams(Gf=5.0, E0=ONSET_E3_E6["E0"], c0=ONSET_E3_E6["c0"])
X, T = mesh.rectangle(4.0, 2.0, 0.4, seed=1)
A = fibre_dirs(np.pi / 2, GOH_SKIN["gamma"], len(T))
AREA = xpbd.make_state(X, T, A, 1.0, np.zeros(len(X), bool)).area


def pair(name):
    if name == "fiber":   # 256: no flag, but the run goes through _update_variant
        return D.DamageNB(X, T, A, GOH_SKIN, PD), D.DamageNB(X, T, A, GOH_SKIN, PD, variant=256, psi_on=S.PSI_ON)
    return D.ScalarDamageNB(X, T, A, GOH_SKIN, PD, psi_on=S.PSI_ON), D.DamageNB(X, T, A, GOH_SKIN, PD, variant=D.ONE_VARIABLE, psi_on=S.PSI_ON)


@pytest.mark.parametrize("name", ["fiber", "one"])
def test_variant_code_contains_both_crack_bands(name):
    ref, var = pair(name)
    rng, m = np.random.default_rng(3), len(T)
    F = np.repeat(np.eye(2)[None], m, 0)
    for _ in range(150):
        F = F + rng.normal(0, 0.008, (m, 2, 2)) + np.array([[-0.001, 0.0], [0.002, 0.006]])
        assert var.update(F, AREA) == ref.update(F, AREA)
        assert np.array_equal(var.alive, ref.alive) and np.array_equal(var.on_f, ref.on_f)
        assert np.allclose(var.d_f, ref.d_f, rtol=1e-12, atol=1e-13) and np.allclose(var.D_f, ref.D_f, rtol=1e-12, atol=1e-12)
        assert np.allclose(var.acc, ref.acc, rtol=1e-12, atol=1e-13)
        for a, b in zip(var.factors(), ref.factors()):
            assert np.allclose(a, b, atol=1e-12)
    assert (~ref.alive).any() and ref.alive.any() and ref.oversized.sum() == var.oversized.sum()


# energy (dissipated + removed with the element) times element width over G: both families taut and equal, one family alone
PRICE = dict(fiber=(0.96, 0.51), share=(0.96, 0.89), shared_d=(0.96, 0.49), matrix=(0.95, 0.51), linear=(0.99, 0.52),
             one=(1.0, 1.0), one_share=(1.0, 0.5), one_early=(0.997, 0.997), families=(1.0, 1.0), whole=(0.95, 0.88), one_onset_share=(1.0, 0.5),
             families_onset=(1.0, 1.0))


@pytest.mark.parametrize("arm", list(PRICE))
def test_price_of_one_element(arm):
    x1, t1, a1 = np.array([[0, 0], [0.4, 0], [0, 0.4]], float), np.array([[0, 1, 2]]), np.array([0.08])
    got = []
    for ang in (90.0, 90.0 + 41.0):                        # Langer direction, or one fibre family, along the stretch
        f = fibre_dirs(np.radians(ang), GOH_SKIN["gamma"], 1)
        d = D.ScalarDamageNB(x1, t1, f, GOH_SKIN, PD, psi_on=S.PSI_ON) if arm == "one" else \
            D.DamageNB(x1, t1, f, GOH_SKIN, PD, variant=E.VARIANT.get(arm, 0), psi_on=S.PSI_ON)
        for s in np.linspace(1, 6, 40000):                 # pure shear
            if d.update(np.array([[[1.0, 0.0], [0.0, s]]]), a1):
                break
        assert not d.alive[0]
        got.append((d.dissipated + d.eroded) / a1[0] * np.nanmax(d.h) / PD.Gf)
    assert np.allclose(got, PRICE[arm], atol=0.02), got
