"""Edge cases of the damage laws, the solvers and the run scripts."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim.crack_tracking import CrackTracker  # noqa: E402
from sim.damage import Damage, DamageParams  # noqa: E402
from sim.damage_nb import DamageNB, ScalarDamageNB  # noqa: E402
from sim.damage_scalar import ScalarDamage  # noqa: E402
from sim.material import GOH_SKIN as P, analytic_E1, analytic_uniaxial, energy_parts, fibre_dirs  # noqa: E402
from sim.qs import QS  # noqa: E402

X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
T = np.array([[0, 1, 2], [1, 3, 2]])
A, AREA = fibre_dirs(0.0, P["gamma"], 2), np.array([0.5, 0.5])
STRETCH, FLAT = np.diag([1.5, 1.0]), np.diag([1.5, 0.0])


@pytest.mark.parametrize("cls, kw", [(Damage, {}), (DamageNB, {}), (ScalarDamage, dict(psi_on=0.01)), (ScalarDamageNB, dict(psi_on=0.01))])
def test_collapsed_eroded_element_is_ignored(cls, kw):
    d = cls(X, T, A, P, DamageParams(E0=0.1, c0=np.inf, Gf=1.0), **kw)
    d.alive[0] = False
    d.update(np.stack([FLAT, STRETCH]), AREA)
    assert np.isfinite(d.dissipated) and d.dissipated > 0 and np.isfinite(d.d_f).all() and d.d_f[0].max() == 0


@pytest.mark.parametrize("cls", [Damage, DamageNB])
def test_rate_limited_damage_waits_while_inverted(cls):
    d = cls(X, T, A, P, DamageParams(E0=0.1, c0=np.inf, Gf=1.0, tau_c=1.0))
    F = lambda s: np.repeat(np.diag([s, 1.0])[None], 2, 0)  # noqa: E731
    d.update(F(1.5), AREA, 0.1)
    before = d.d_f.copy()
    assert before.max() == pytest.approx(0.1)
    d.update(F(-1.0), AREA, 0.1)
    assert (d.d_f == before).all()


def test_scalar_numba_update_needs_no_time_step():
    ScalarDamageNB(X, T, A, P, DamageParams(tau_c=1.0), psi_on=0.01).update(np.stack([STRETCH, STRETCH]), AREA)


def test_newton_status():
    q, one = QS(X, T, A, P), (np.ones(2), np.ones((2, 2)))
    none, live = np.zeros(8, bool), np.ones(2, bool)
    assert not q.solve(X * [-1.0, 1.0], ~none, *one, live)[2]          # inverted: infinite energy
    assert not q.solve(X * [-1.0, 1.0], none, *one, live)[2]
    x, it, ok = q.solve(X, none, *one, ~live)                          # everything eroded: nothing to solve
    assert ok and it == 0 and (x == X).all()
    flat = X.copy()
    flat[0] = 0.5                                                      # element 0 collapses onto its opposite edge
    e, g = q.energy_grad(flat, *one, np.array([False, True]))
    assert np.isfinite(e) and np.isfinite(g).all()


def test_integer_deformation_gradient():
    F = np.array([[[2, 0], [0, 1]]])
    for a, b in zip(energy_parts(F, A[:1], P), energy_parts(F.astype(float), A[:1], P)):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("deg", [41, 49, 60, 90])
def test_small_strain_modulus_with_slack_fibres(deg):
    g, e = np.radians(deg), 1e-5
    assert analytic_uniaxial(1 + e, P, g)[2] / e == pytest.approx(analytic_E1(P, g), rel=5e-3)


def test_tracked_crack_enters_only_an_element_at_onset():
    """Root on a vertex shared by a fan: another candidate at onset must not start the one the ray enters."""
    ang = np.radians([-90, -30, 30, 90])
    Xf = np.vstack([[0.0, 0.0], np.column_stack([np.cos(ang), np.sin(ang)])])
    Tf = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]])
    d = Damage(Xf, Tf, fibre_dirs(np.pi / 2, P["gamma"], 3), P, DamageParams(E0=0.2, c0=np.inf, Gf=1.0))
    d.tracker = CrackTracker(Xf, Tf, (0.0, 0.0), (1.0, 0.0), 5.0)
    area = np.full(3, np.sqrt(3) / 4)
    F = np.repeat(np.diag([1.0, 1.1])[None], 3, 0)
    F[0] = np.diag([1.0, 1.25])                                        # only the lowest triangle is at onset
    E = energy_parts(F, d.A, P)[5]
    assert E[0].max() > 0.2 > E[1].max()
    d.update(F, area)
    assert not d.tracker.elems and not d.on_f.any()
    F[1] = np.diag([1.0, 1.3])
    d.update(F, area)
    assert d.tracker.elems == [1] and d.on_f[1].any()


def test_scalar_material_does_not_leak(monkeypatch):
    from experiments import e3_scalar as S
    seen = []
    for k in ("OUT", "GOH_SKIN", "Damage"):
        monkeypatch.setattr(S.PS, k, getattr(S.PS, k))
    monkeypatch.setattr(S.PS, "run", lambda job: seen.append((S.PS.GOH_SKIN["k1"], S.PS.Damage)))
    S.one("scalar", 0.6, 0)
    S.one("cbr1", 0.6, 0)
    assert seen[0][0] == 0.0 and seen[1] == (P["k1"], Damage)


def test_elastic_window_uses_the_profile_spacing_and_offset_mesh():
    from experiments import e3_rivlin_thomas as RT
    a = [11.0, 11.25, 11.5, 11.75, 12.0]
    assert RT.window_from([{"1.2": dict(a=a, ratio=[1.0] * 5)}]) == (11.0, 12.0)
    r = json.load(open(ROOT / "results/e3_mesh_rotation/offsets/e3_ps_cb_h0.6_r0_o1_G5.json"))
    Xm, Tm = RT._mesh(r)
    c, dead = Xm[Tm].mean(1), np.array(r["dead_xy"])
    assert len(Tm) == r["m"] and max(np.abs(c - q).max(1).min() for q in dead) < 1e-7


def test_implicit_run_with_nan_dissipation_counts_as_diverged():
    from experiments import e3_implicit as I
    r = json.load(open(next((ROOT / "results/e3_implicit").glob("size_*/e3i_be_cb_h0.6_s0_*.json"))))
    assert not I.summarise(r)["diverged"]
    r["rows"][-1]["D"] = float("nan")
    assert I.summarise(r)["diverged"]


def test_strict_run_stops_only_after_a_converged_step(tmp_path):
    """Stored scalar run h = 0.6, seed 2 ends inside an unconverged load step; QS_STRICT=1 finishes it."""
    code = ("import sys, json; from pathlib import Path; from experiments import e3_scalar as S\n"
            "assert S.PS.OUT.name == 'strict'\n"
            f"S.OUT = Path({str(tmp_path)!r}); S.one('scalar', 0.6, 2)")
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("E3_")}, "QS_STRICT": "1"}
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, check=True, timeout=600)
    stored = json.load(open(ROOT / "results/e3_scalar/scalar/e3_ps_scalar_h0.6_s2_G5.json"))["rows"]
    path = next(tmp_path.rglob("e3_ps_scalar_h0.6_s2_G5.json"))
    assert path.parent == tmp_path / "scalar" / "strict"               # never on top of a stored run
    strict = json.load(open(path))["rows"]
    assert stored[-1]["stag"] == 80 > strict[-1]["stag"] and len(strict) > len(stored)
    for a, b in zip(stored, strict):   # up to that step the runs are the same (to round-off between machines)
        assert a["stag"] == b["stag"] and a["F"] == pytest.approx(b["F"], rel=1e-6)


def test_implicit_step_is_halved_when_the_full_step_has_no_admissible_start():
    """The moving end passes the free middle nodes in one step (every start inverts), not in two."""
    from sim import fem_implicit, xpbd
    Xs = np.array([[0.0, 0], [0.5, 0], [1.0, 0], [0.0, 1], [0.5, 1], [1.0, 1]])
    Ts = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]])
    A4 = fibre_dirs(0.0, P["gamma"], 4)
    fixed = np.zeros((6, 2), bool)
    fixed[[0, 3, 2, 5]] = True
    end = Xs.copy()
    end[[2, 5], 0] = 0.45
    for refine in (0, 1):
        st = xpbd.make_state(Xs, Ts, A4, 1e-9, fixed)
        d = DamageNB(Xs, Ts, A4, P, DamageParams(E0=np.inf, c0=np.inf))
        sol = fem_implicit.Implicit(st, P, d, "be", refine=refine)
        if refine == 0:
            with pytest.raises(RuntimeError, match="no admissible starting point"):
                sol.step(d, 1e-2, end, update=False)
        else:
            assert sol.step(d, 1e-2, end, update=False)[1] and st.n_refined == 1 and st.x[1, 0] < 0.45
