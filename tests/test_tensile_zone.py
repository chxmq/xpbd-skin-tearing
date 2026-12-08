"""run_tensile: damage_zone limits where damage can start; first_onset records the first onsets."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.mesh import dogbone
from sim.material import GOH_SKIN
from sim.damage import DamageParams
from sim.tensile import run_tensile


def test_damage_zone_and_first_onset():
    X, T = dogbone(1.5, 3.0, 0)
    zone = (25.5, 89.5)
    rows, st = run_tensile(X, T, np.deg2rad(90), GOH_SKIN, DamageParams(E0=0.67, c0=0.72, Gf=2.0), d_lam=0.02,
                           lam_max=1.5, damage_zone=zone)
    fo, cx = st["first_onset"], X[T].mean(1)[:, 0]
    assert fo is not None and 0 <= fo["row"] < len(rows) and rows[fo["row"] - 1]["dissipated"] == 0.0
    xs = np.array(fo["xy"])[:, 0]
    assert ((xs > zone[0]) & (xs < zone[1])).all() and np.isin(np.array(fo["mode"]), (0, 1, 2)).all()
    outside = (cx <= zone[0]) | (cx >= zone[1])
    assert outside.any() and not st["dmg"].on_f[outside].any()
