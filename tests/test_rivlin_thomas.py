import json

import numpy as np
import pytest

from experiments import e3_pureshear as PS
from experiments import e3_rivlin_thomas as RT
from sim.material import GOH_SKIN, energy_parts, fibre_dirs


@pytest.mark.parametrize("langer", [np.pi / 2, 0.0, np.pi / 4, 1.1])
def test_closed_form_matches_material_energy(langer):
    A = fibre_dirs(langer, GOH_SKIN["gamma"], 1)
    for lam in (1.0, 1.05, 1.18, 1.25, 1.35):
        pm, pf, *_ = energy_parts(np.array([[[1.0, 0.0], [0.0, lam]]]), A, GOH_SKIN)
        assert RT.W_ps(lam, langer) == pytest.approx(pm[0] + pf[0].sum(), rel=1e-12, abs=1e-15)


def test_critical_stretch_gives_prescribed_G():
    for G in (2.0, 5.0, 10.0, 20.0):
        assert RT.G_rt(PS.lam_c(G)) == pytest.approx(G, rel=1e-9)


def _rows(tips, lams, share_booked, K_share=0.0):
    """Synthetic run in exact Rivlin-Thomas steady state: each row releases H W(lam) per unit advance, of which
    share_booked goes to D + Er and K_share to K."""
    rows, W, U, D, K = [], 100.0, 90.0, 0.0, 0.0
    for i, (a, lam) in enumerate(zip(tips, lams)):
        if i:
            g = RT.G_rt(lam) * (a - tips[i - 1])
            W += 1.0                       # clamp work stored in the ligament: W_ext - U unchanged by it
            U += 1.0 - g
            D += share_booked * g
            K += K_share * g
        rows.append(dict(lam=lam, tip=a, Wext=W, U=U, D=D, Er=0.0, K=K, n_dead=int(a > PS.A0), t=1e-4 * i))
    return rows


def test_window_split_quasi_static():
    tips = [8.0, 9.0, 12.5, 20.0, 31.0, 35.0]
    lams = [1.20, 1.21, 1.22, 1.22, 1.23, 1.23]
    r = dict(rows=[{k: v for k, v in q.items() if k not in ("K", "t")} for q in _rows(tips, lams, 0.6)],
             variant="cb", h=0.4, seed=0, G=5.0)
    s = RT.analyse(r, (11.0, 32.0))
    assert s["solver"] == "qs" and s["steady"] and not s["single_step"]
    assert (s["a_from"], s["a_to"], s["n_rows"]) == (9.0, 35.0, 4)
    da = np.diff(tips)[1:]
    assert s["G_RT"] == pytest.approx((RT.G_rt(np.array(lams[2:])) * da).sum() / da.sum())
    assert s["G_flux"] == pytest.approx(s["G_RT"]) and s["U_wake"] == pytest.approx(0.0, abs=1e-9)
    assert s["G_c_win"] == pytest.approx(0.6 * s["G_RT"]) and s["R_win"] == pytest.approx(0.4 * s["G_RT"])
    assert s["lam_in"] == 1.22 and s["lam_out"] == 1.23


def test_window_split_dynamic_and_single_step():
    tips, lams = [8.0, 10.0, 33.0, 36.0], [1.24, 1.25, 1.252, 1.253]
    r = dict(rows=_rows(tips, lams, 0.5, K_share=0.3), variant="cb", h=0.4, seed=0, G=5.0)
    s = RT.analyse(r, (11.0, 32.0))
    assert s["solver"] == "xpbd" and s["single_step"] and "dG_RT_win" not in s
    assert s["lam_ss"] == pytest.approx(0.5 * (1.25 + 1.252))       # dynamic rows: row midpoint
    assert s["K_win"] == pytest.approx(0.3 * RT.G_rt(1.252))
    assert s["speed"] == pytest.approx(23.0 / 1e-4 / 1e3)
    r["rows"] = r["rows"][:2]
    assert not RT.analyse(r, (11.0, 32.0))["steady"]


def test_window_from_profiles():
    a = list(np.arange(8.0, 36.01, 0.5))
    ok = [None if x < 9 else (1.0 if 11.5 <= x <= 31.0 else 0.9) for x in a]
    assert RT.window_from([{"1.2": dict(a=a, ratio=ok)}]) == (11.5, 31.0)


@pytest.mark.parametrize("h", [0.6, 0.4, 0.2])
def test_row_cut_separates_the_strip(h):
    X, T = RT._mesh(dict(h=h, rot=0))
    c = X[T].mean(1)
    row = RT.straight_cut(c, h, "row")
    assert RT.through_cut(X, T, row, 36.0)                                      # 36 mm: the last cut of elastic_profile
    assert row.sum() == pytest.approx(2 * (PS.L - 2.0 - PS.A0) / h, abs=2)      # one row: two elements per h
    assert not RT.through_cut(X, T, RT.straight_cut(c, h), 8.5)                 # y0 = 0 leaves the element at the notch tip
    row[np.argmin(np.hypot(c[:, 0] - 20.0, c[:, 1] + 0.06 - h / 2))] = False    # one element left in the row
    assert RT.through_cut(X, T, row, 19.0) and not RT.through_cut(X, T, row, 36.0)


def test_flux_all_counts_runs_once_with_their_closed_form(tmp_path, monkeypatch):
    from experiments.e3_scalar import NH
    goh = RT.G_rt

    def put(name, lam, share, variant="cb"):   # steady growth that gives up `share` of the closed-form rate
        g = share * (RT.H * RT.W_ps(lam, p=NH) if variant == "scalar" else goh(lam))
        rows = [dict(lam=lam, tip=a, Wext=100.0, U=95.0 - g * (a - 8.0), D=0.0, Er=0.0, n_dead=1)
                for a in (8.0, 9.0, 20.0, 35.0)]
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(json.dumps(dict(rows=rows, variant=variant, h=0.4, G=5.0)))

    put("a/r30.json", 1.22, 1.0)
    put("a/r60.json", 1.22 + 1e-9, 1.0)      # mirror image: a run, but not a distinct one
    put("a/local/r30.json", 1.3, 0.5)        # repeats a run of the folder above: left out
    put("a/local/r0.json", 1.25, 0.98)       # the only copy
    put("s/s0.json", 1.22, 1.0, "scalar")
    put("e/s0.json", 1.22, 0.93, "cbr1")
    for k in ("ROOT", "RES", "OUT"):
        monkeypatch.setattr(RT, k, tmp_path)
    monkeypatch.setattr(RT, "FLUX_SETS", {"fiber": (11.0, "a/*.json", "a/local/*.json"), "scalar": (11.0, "s/*.json"),
                                          "cbr1": (11.0, "e/*.json")})
    out = RT.flux_all()
    assert out == json.loads((tmp_path / "flux_all.json").read_text()) and RT.G_rt is goh
    assert {k: (v["runs"], v["distinct"]) for k, v in out.items()} == {
        "fiber": (3, 2), "scalar": (1, 1), "cbr1": (1, 1), "all": (5, 4), "all except cbr1": (4, 3)}
    dev = [out[k]["max_dev_pct"] for k in ("fiber", "scalar", "cbr1", "all", "all except cbr1")]
    assert dev == pytest.approx([-2.0, 0.0, -7.0, -7.0, -2.0], abs=1e-9)
    assert out["fiber"]["mean_dev_pct"] == pytest.approx(-1.0) and out["all"]["max_dev_run"] == "e/s0.json"
