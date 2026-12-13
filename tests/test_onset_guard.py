"""Drivers that write under the names of the ONSET_E3_E6 runs refuse the E3_ONSET=e2 switch. They run in a copy of
the code, so a missing guard cannot touch the stored results."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def copy(tmp_path_factory):
    d = tmp_path_factory.mktemp("repo")
    for sub in ("sim", "experiments"):
        shutil.copytree(ROOT / sub, d / sub, ignore=shutil.ignore_patterns("__pycache__"))
    (d / "results").mkdir()
    shutil.copy(ROOT / "results" / "e2_calibration.json", d / "results")
    return d


@pytest.mark.parametrize("args", [["e3_eta_map.py"], ["e3_eta_map.py", "pz"], ["e3_remedies.py", "jobs", "screen"],
                                  ["e3_remedies.py", "one", "screen", "qs", "cbr1", "0.6", "0"],
                                  ["coupled_xpbd.py"], ["e3_implicit.py", "verify"], ["e3_implicit.py", "one", "e1i", "be", "0", "10"],
                                  ["e3_rivlin_thomas.py", "qs"]])
def test_driver_refuses_the_onset_switch(copy, args):
    out = subprocess.run([sys.executable, *args], cwd=copy / "experiments", env=dict(os.environ, E3_ONSET="e2"),
                         capture_output=True, text=True, timeout=120)
    assert out.returncode != 0 and "unset E3_ONSET" in out.stderr
    assert sorted(p.name for p in (copy / "results").iterdir()) == ["e2_calibration.json"]


def test_remedies_jobs_unchanged_without_the_switch():
    e = {k: v for k, v in os.environ.items() if k != "E3_ONSET"}
    out = subprocess.run([sys.executable, "e3_remedies.py", "jobs", "screen"], cwd=ROOT / "experiments", env=e,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and out.stdout.splitlines()[0].startswith("screen ")


def _implicit_consts(env):
    code = ("import json, sys; sys.path.insert(0, '.'); from experiments import e3_implicit as I; "
            "t, l = I.schedule(0.4, I.T_RUN, I.LAM_RUN); "
            "print(json.dumps([str(I.OUT.relative_to(I.ROOT)), I.G_RUN, I.T_RUN, I.LAM_RUN, t[-1], l[-1]]))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_implicit_onset_switch_matches_the_stored_corrected_runs():
    # G, T_load and lam_end as stored in every run of results/e3_onset_fm/xpbd/ and fem/
    out, G, T, lam, t_end, lam_end = _implicit_consts(dict(os.environ, E3_ONSET="e2"))
    assert out == "results/e3_onset_fm/implicit"
    assert G == 18.317510289616703 and T == 0.02 * 0.5 / 0.35 and lam == lam_end == 1.5 and t_end >= T


def test_implicit_default_loading_unchanged():
    e = {k: v for k, v in os.environ.items() if k != "E3_ONSET"}
    out, G, T, lam, t_end, lam_end = _implicit_consts(e)
    assert (out, G, T, lam, lam_end) == ("results/e3_implicit", 5.0, 0.02, 1.35, 1.35)
