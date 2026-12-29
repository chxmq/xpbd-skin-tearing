"""Energy release rate of experiments/e7_rubber.griffith at small strain against the edge crack of linear elasticity."""
from experiments import e7_rubber as R


def test_small_strain_edge_crack(monkeypatch):
    # one strip with a cut of a tenth of its width; at small strain G = pi 1.1215^2 c s^2 / E = 2 K' c W0
    monkeypatch.setattr(R, "TESTS", [("A", 6.0, 1.0, 0.6, 1.0)])
    monkeypatch.setitem(R.RUBBER, "A", (1.0, 0.9, 0.004))               # tiny T: critical at a stretch of about 1.01
    r = R.griffith(0, dict(R.DEFAULT, h=0.4))
    C1, C2 = R.KGF / 100, 0.9 * R.KGF / 100
    q = r["rows"][-1]
    W0 = R.simple_tension(q["lam"], C1, C2)[0]
    k = q["G"] / (2 * 6.0 * W0)                                          # K' of Rivlin and Thomas; pi 1.1215^2 = 3.95 for a half plane
    assert 3.6 < k < 4.2 and r["unconverged"] == 0
