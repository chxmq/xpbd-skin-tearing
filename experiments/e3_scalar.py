"""E3s: the quasi-static pure-shear tear test of e3_pureshear.py with a conventional isotropic crack band.

Material: incompressible plane-stress neo-Hookean membrane, psi0 = mu/2 (I1 - 3), i.e. sim.material.GOH_SKIN with the
fibres off (k1 = 0) and mu set so that H0 W0(lam_c) = G at the critical stretch lam_c of the fibre model for G = 5 N/mm:
  mu = 2 (G / H0) / (lam_c - 1 / lam_c)^2   (pure shear: I1 - 3 = (lam - 1/lam)^2).
The neo-Hookean problem depends on mu, G and psi_on only through G / (mu H0) and psi_on / mu, so this equals the GOH
matrix (mu = 0.2014 MPa) with G and psi_on scaled by the same factor; the clamp stretches stay those of the fibre runs.
Damage: sim.damage_scalar.ScalarDamage (energy onset, linear softening, h projected on the crack normal, removal at
d = 1) with psi_on = 2 psi_f(E0), the rupture-onset fibre energy density of both families. Then
h_crit = G / psi_on equals the fibre model's (G / 2) / psi_f(E0) (0.808 mm), so every mesh has the eta = h / h_crit of
the fibre runs.
Everything else is e3_pureshear.run: meshes (jittered seeds, lattices and lattice offsets), clamps, damage zone, load
steps, staggered loop and its cap, hold rule, stop rule and stored keys. Variant 'cbr1' is e3_pureshear.run unchanged
(fibre model with R1 per-family budget erosion), written here.
Usage: python experiments/e3_scalar.py one scalar|cbr1 h seed [rot [k]]
           -> results/e3_scalar/<variant>/e3_ps_<variant>_h<h>_s<seed>_G5.json (lattice: lattice/..._r<rot>[_o<k>]_G5.json)
       python experiments/e3_scalar.py report   -> results/e3_scalar/summary.json (per run: G_c/G booked, G_RT/G with
           the Rivlin-Thomas estimator of e3_rivlin_thomas.analyse and the W of the run's material)
"""
import functools
import glob
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import e3_pureshear as PS  # noqa: E402
from experiments import e3_rivlin_thomas as RT  # noqa: E402
from sim.damage import Damage, psi_f_of_E  # noqa: E402
from sim.damage_scalar import ScalarDamage  # noqa: E402
from sim.material import GOH_SKIN  # noqa: E402

assert not PS.ONSET_E2 and PS.STAG_CAP == 80 and PS.HOLD, "E3_ONSET, E3_STAG_CAP and E3_HOLD must be unset"
G = 5.0
OUT = ROOT / "results" / "e3_scalar"
LAM_C = PS.lam_c(G)                                   # fibre model
MU = 2.0 * G / PS.H0 / (LAM_C - 1.0 / LAM_C) ** 2
NH = dict(GOH_SKIN, mu=MU, k1=0.0)
PSI_ON = 2.0 * psi_f_of_E(PS.E0, GOH_SKIN)
H_CRIT = G / PSI_ON


def use_scalar():
    """Point e3_pureshear.run (and its W0, lam_c) at the neo-Hookean material and the scalar damage model."""
    PS.GOH_SKIN = NH
    PS.Damage = functools.partial(ScalarDamage, psi_on=PSI_ON)


def one(variant, h, seed, rot=None, k=None):
    assert variant in ("scalar", "cbr1")
    PS.GOH_SKIN, PS.Damage = GOH_SKIN, Damage  # undo an earlier use_scalar()
    if variant == "scalar":
        use_scalar()
    PS.OUT = OUT / variant / ("lattice" if rot is not None else "")
    job = (variant, h, seed, G) + (() if rot is None else (rot,)) + (() if k is None else (k,))
    return PS.run(job)


def report():
    """Per-run booked G_c/G and Rivlin-Thomas G_RT/G (window 11-33 mm) of every run in results/e3_scalar/."""
    goh_rt = RT.G_rt
    nh_rt = lambda lam: RT.H * RT.W_ps(lam, p=NH)  # noqa: E731
    out = {}
    for p in sorted(glob.glob(str(OUT / "*" / "**" / "e3_ps_*.json"), recursive=True)):
        r = json.load(open(p))
        RT.G_rt = nh_rt if r["variant"] == "scalar" else goh_rt
        try:
            a = RT.analyse(r)
        finally:
            RT.G_rt = goh_rt
        q = r["rows"][-1]
        out[str(Path(p).relative_to(OUT))] = dict(
            variant=r["variant"], h=r["h"], seed=r["seed"], rot=r.get("rot"), k=r.get("offset_k"), m=r["m"],
            tip_end=q["tip"], torn=a["torn"], steady=a["steady"], oversized=r["oversized"],
            Gc_G=a["G_c"] / G if a["G_c"] else None, GRT_G=a["G_RT"] / G if a.get("G_RT") else None,
            lam_ss=a.get("lam_ss"), unb_end=a["unb_end"], R_win_G=a["R_win"] / G if "R_win" in a else None,
            wall=r.get("wall"))
    json.dump(dict(mu=MU, psi_on=PSI_ON, h_crit=H_CRIT, lam_c=LAM_C, runs=out), open(OUT / "summary.json", "w"), indent=1)
    for key, s in out.items():
        print(f"{key:60s} Gc/G={s['Gc_G'] or float('nan'):.3f} GRT/G={s['GRT_G'] or float('nan'):.3f} "
              f"tip={s['tip_end']:.1f} over={s['oversized']}")


if __name__ == "__main__":
    if sys.argv[1] == "one":
        a = sys.argv[2:]
        print(one(a[0], float(a[1]), int(a[2]), *(int(x) for x in a[3:])), flush=True)
    else:
        report()
