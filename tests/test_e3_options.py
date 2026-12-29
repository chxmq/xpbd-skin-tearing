"""Opt-in options of the E3 scripts and the mesh generator: lattice offsets, onset switch, extra seeds, front tracing,
loading window, E4 fracture-energy override. Defaults must not change."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sim.mesh import _signed_area, lattice_points, sent, trouser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
L, W, A, NW, H = 30.0, 15.0, 4.5, 0.3, 0.45


def edges(T):
    e = np.sort(np.c_[T.ravel(), T[:, [1, 2, 0]].ravel()], axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    assert cnt.max() <= 2
    return u, cnt


def test_lattice_offset_zero_is_default():
    for rot in (0, 30, 60):
        X0, T0 = sent(L, W, A, h=H, band=7.0, lattice=rot)
        X1, T1 = sent(L, W, A, h=H, band=7.0, lattice=rot, lattice_offset=(0.0, 0.0))
        assert np.array_equal(X0, X1) and np.array_equal(T0, T1)
    P0 = lattice_points(L, W, H, 30, (15.0, -3.0))
    assert np.array_equal(P0, lattice_points(L, W, H, 30, (15.0, -3.0), offset=None))


@pytest.mark.parametrize("rot", [0, 30, 60])
@pytest.mark.parametrize("off", [(0.1667, 0.512), (0.5, 0.262), (0.8333, 0.0856)])
def test_lattice_offset_meshes_conform(rot, off):
    X, T = trouser(40.0, 5.0, 8.0, h=0.4, band=1.5, lattice=rot, lattice_offset=off)   # E3 strip
    a = _signed_area(X, T)
    assert (a > 0).all() and abs(a.sum() - (40.0 * 5.0 - 0.3 * 8.0)) < 1e-6
    edges(T)
    X, T = sent(L, W, A, h=H, band=7.0, lattice=rot, lattice_offset=off)
    a = _signed_area(X, T)
    assert (a > 0).all() and abs(a.sum() - (L * W - NW * A)) < 1e-6


@pytest.mark.parametrize("rot", [0, 30])
def test_lattice_offset_shifts_the_grid(rot):
    off, o = (0.3, 0.7), np.array([15.0, -3.0])
    P = lattice_points(L, W, H, rot, o, offset=off)
    t, s = np.deg2rad(rot), 0.01
    u, v = H * np.array([np.cos(t), np.sin(t)]), H * np.array([-np.sin(t), np.cos(t)])
    B = np.column_stack([u - 0.5 * s * v, v - 0.5 * s * u])
    far = (P[:, 0] > 1) & (P[:, 0] < L - 1) & (np.abs(P[:, 1]) < W / 2 - 1)
    ij = np.linalg.solve(B, (P[far] - o).T).T   # grid coordinates
    assert np.allclose(ij - np.round(ij - off), off, atol=1e-9)


def env_run(code, **env):
    e = dict(os.environ, **env)
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT / "experiments", env=e, capture_output=True, text=True,
                         check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_onset_switch_seeds_and_offsets():
    fit = json.load(open(ROOT / "results" / "e2_calibration.json"))["goh_Middle"]
    fit = fit["fits"][fit["selected"]]
    code = ("import json, e3_pureshear as P, e3_tracking as T; print(json.dumps(dict(E0=P.E0, C0=P.C0, TE0=T.E0, "
            "TC0=T.C0, out=str(P.OUT.relative_to(P.RES)), seeds=P.SEEDS, off=P.OFFSETS, n=P.name('cb', 0.2, 0, 5.0, 30, 2))))")
    d = env_run(code)
    from sim.damage import ONSET_E3_E6
    assert (d["E0"], d["C0"], d["out"], d["seeds"], d["off"]) == (ONSET_E3_E6["E0"], ONSET_E3_E6["c0"], ".", [], [])
    d = env_run(code, E3_ONSET="e2", E3_SEEDS="3,4")
    assert (d["E0"], d["C0"], d["TE0"], d["TC0"]) == (fit["E0"], fit["c0"], fit["E0"], fit["c0"])
    assert d["out"] == "e3_onset_fm/e3_extra_seeds" and d["seeds"] == [3, 4]
    d = env_run(code, E3_MESH="lattice", E3_LAT_OFFSETS="1,2,3")
    assert d["out"] == "e3_mesh_rotation/offsets" and d["off"] == [1, 2, 3] and d["n"] == "e3_ps_cb_h0.2_r30_o2_G5.json"
    import e3_pureshear as P
    assert P.lattice_offset(0) == (0.0, 0.0)
    assert [P.lattice_offset(k)[0] for k in (1, 2, 3, 4)] == pytest.approx([1 / 6, 1 / 2, 5 / 6, 1 / 6])
    assert all(0 <= P.lattice_offset(k)[1] < 1 for k in range(1, 7))


def same_except(a, b, extra):
    skip = {"wall", "cpu", *extra}
    assert {k for k in a if k not in skip} == {k for k in b if k not in skip}
    for k in a:
        if k not in skip:
            v = [{q: x for q, x in r.items() if q not in extra} for r in a[k]] if k == "rows" else a[k]
            assert json.dumps(v) == json.dumps(b[k]), k   # text: nan == nan


TRACE_KEYS = {"x_on", "x_d50", "h_dead", "mode_dead", "oversized_dead", "n_onset", "modes_onset"}


def test_xpbd_trace_does_not_change_the_run(tmp_path, monkeypatch):
    import e3_xpbd as X3
    monkeypatch.setattr(X3, "OUT", tmp_path)
    job, name = ("cb", 0.6, 0, 5.0), "e3x_cb_h0.6_s0_G5.json"
    X3.run(job, T_load=1e-3)
    plain = json.load(open(tmp_path / name))
    X3.run(job, T_load=1e-3, trace=True)
    tr = json.load(open(tmp_path / name))
    same_except(tr, plain, TRACE_KEYS)
    assert plain["rows"][-1]["n_dead"] > 0   # the short run damages
    assert all(q["x_on"] >= q["x_d50"] >= X3.PS.A0 for q in tr["rows"])
    assert len(tr["h_dead"]) == plain["rows"][-1]["n_dead"]
    X3.run(job, T_load=1e-3, lam_end=1.2, tag="_le")
    r = json.load(open(tmp_path / "e3x_cb_h0.6_s0_G5_le.json"))
    assert r["lam_end"] == 1.2 and max(q["lam"] for q in r["rows"]) <= 1.2 + 1e-12


def test_fem_trace_and_loading_window(tmp_path):
    import e3_fem as F
    import e3_xpbd as X3
    kw = dict(out_dir=tmp_path, sf=0.4)
    a = F.run("cb", 0.6, 0, T_load=1e-3, tag="_a", **kw)
    b = F.run("cb", 0.6, 0, T_load=1e-3, tag="_b", trace=True, **kw)
    same_except(b, a, TRACE_KEYS)
    assert a["T_load"] == 1e-3 and a["lam_end"] == X3.LAM_END and a["rows"][-1]["n_dead"] > 0
    c = F.run("cb", 0.6, 0, T_load=1e-3, lam_end=1.2, tag="_c", **kw)
    assert max(q["lam"] for q in c["rows"]) <= 1.2 + 1e-12


def test_e4_tracking_fracture_energy_override(monkeypatch):
    import e4_tracking as E4T
    seen = []

    class Stop(Exception):
        pass

    def capture(**kw):
        seen.append(kw["Gf"])
        raise Stop

    monkeypatch.setattr(E4T, "DamageParams", capture)
    for G in (None, 7.5):
        with pytest.raises(Stop):
            E4T.run(("iso", 0, True, 0, 1.2, None), G=G)
    assert seen == [E4T.G_E4, 7.5]


def test_onset_switch_writes_to_its_own_folders():
    code = ("import json, e3_xpbd as X, e3_fem as F, e3_tracking as T, e4_tracking as E; "
            "print(json.dumps([str(m.OUT.relative_to(X.RES)) for m in (X, F, T, E)]))")
    assert env_run(code) == [".", "e3_fem", "e3_tracking", "e4_tracking"]
    assert env_run(code, E3_ONSET="e2", E4_ONSET="e2") == ["e3_onset_fm/xpbd", "e3_onset_fm/fem", "e3_onset_fm/e3_tracking",
                                                           "e3_onset_fm/e4_tracking"]


def test_mechanism_summary_refuses_the_onset_switch():
    e = dict(os.environ, E3_ONSET="e2")
    out = subprocess.run([sys.executable, "e3_mechanism.py"], cwd=ROOT / "experiments", env=e, capture_output=True, text=True)
    assert out.returncode != 0 and "unset E3_ONSET" in out.stderr
