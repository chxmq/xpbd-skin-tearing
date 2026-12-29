"""Position of the node rows of the tear strip relative to the notch line (option rows of sim.mesh)."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.e3_rows import nearest_row  # noqa: E402
from sim.mesh import _signed_area, trouser  # noqa: E402

STRIP = dict(L=40.0, W=5.0, a=8.0, band=1.5)


@pytest.mark.parametrize("h", [0.6, 0.4, 0.28])
def test_rows_are_where_the_option_puts_them(h):
    for rows, lo, hi in (("node", 0.0, 0.05), ("element", 0.45, 0.55)):
        X, T = trouser(h=h, seed=0, rows=rows, **STRIP)
        assert lo <= nearest_row(X, h) <= hi
        assert np.all(_signed_area(X, T) > 0)
        assert abs(_signed_area(X, T).sum() - (40.0 * 5.0 - 8.0 * 0.3)) < 0.02 * 200.0


def test_default_mesh_hash():
    """Hash of the default strip mesh (h = 0.6, seed 0)."""
    X, T = trouser(h=0.6, seed=0, **STRIP)
    assert len(T) == 982 and hashlib.sha256(np.round(X, 9).tobytes() + T.astype(np.int64).tobytes()).hexdigest()[:16] == "69e62b0c79fd0bec"
