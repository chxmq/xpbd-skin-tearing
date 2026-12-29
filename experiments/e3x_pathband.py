"""E3 pure-shear tear in XPBD verification mode with the path-band model (sim/path_band.py).

Strip, clamps, density, substep size dt_sub = DT_H * h, cosine-eased pull to LAM_END over T_LOAD, rows every SEG
substeps and the energy bookkeeping are those of e3_xpbd.py. The XPBD substeps are those of sim/xpbd.step (one sweep,
no damping, the scheme of e3_xpbd.py), called in chunks of N_UPD substeps with the clamps moving along the same linear
path as in one SEG call; after each chunk PathBandDamage.update runs once (path growth by at most one element), in
place of the per-substep damage update of the crack-band runs. With N_UPD = 10 the path can grow by at most one
element per 10 dt_sub = 4e-6 h s: nominally 250 m/s for a segment of length h (longer segments exceed it). The J trigger is the quasi-static domain integral
evaluated on the dynamic state (no kinetic term).
Jobs (h, seed, ratio, radius): radius = stress-averaging radius of the direction rule in mm.
Writes results/pathband/e3x/e3xpb_h<h>_s<seed>_q<ratio>_G5.json (rows as e3_xpbd.py, with K); the stored runs are in
results/pathband_v2/e3x/.
Usage: python experiments/e3x_pathband.py run h [h ...] [--ratio R] [--radius MM]
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from experiments import e3_pureshear as PS  # noqa: E402
from experiments.e3_xpbd import RHO, DT_H, T_LOAD, LAM_END, SEG  # noqa: E402
from sim import xpbd  # noqa: E402
from sim.damage import DamageParams  # noqa: E402
from sim.material import GOH_SKIN, fibre_dirs  # noqa: E402
from sim.mesh import trouser  # noqa: E402
from sim.path_band import PathTracker, PathBandDamage  # noqa: E402

OUT = ROOT / "results" / "pathband" / "e3x"
N_UPD = 10            # substeps between damage updates
R_IN, R_OUT = 1.0, 2.2


def name(h, seed, ratio, G=5.0):
    return f"e3xpb_h{h:g}_s{seed}_q{ratio:g}_G{G:g}.json"


def run(job, out_dir=None, G=5.0):
    h, seed, ratio, radius = job
    t0, cpu0 = time.time(), time.process_time()
    X, T = trouser(PS.L, PS.H0, PS.A0, h=h, band=1.5, seed=seed)
    A = fibre_dirs(PS.LANGER, GOH_SKIN["gamma"], len(T))
    top, bot = X[:, 1] > PS.H0 / 2 - 1e-9, X[:, 1] < -PS.H0 / 2 + 1e-9
    st = xpbd.make_state(X, T, A, RHO, top | bot)
    c = X[T].mean(1)
    tr = PathTracker(X, T, (PS.A0, 0.0), (1.0, 0.0), radius, PS.LANGER, G / ratio, G, R_IN, R_OUT)
    dmg = PathBandDamage(X, T, A, GOH_SKIN, DamageParams(Gf=G), tr)
    dt = DT_H * h
    n_tot = int(round(T_LOAD / dt))
    lam_of = lambda k: 1 + (LAM_END - 1) * 0.5 * (1 - np.cos(np.pi * min(k, n_tot) / n_tot))  # noqa: E731
    free = ~st.fixed
    react = lambda: [xpbd.reaction_force(st, GOH_SKIN, *dmg.factors(), nodes)[1] for nodes in (top, bot)]  # noqa: E731
    rows, k, Wext, R0, lam0 = [], 0, 0.0, [0.0, 0.0], 1.0
    while k < n_tot:
        k += SEG
        lam = lam_of(k)
        x0 = st.x.copy()
        tg = st.x.copy()
        tg[top | bot, 1] = st.X[top | bot, 1] * lam
        for j in range(SEG // N_UPD):   # same linear clamp path as one SEG call of e3_xpbd.py
            xpbd.step(st, GOH_SKIN, *dmg.factors(), N_UPD * dt, N_UPD, x0 + (tg - x0) * (j + 1) * N_UPD / SEG)
            dmg.update(xpbd.element_F(st), st.area)
        R = react()
        dy = 0.5 * PS.H0 * (lam - lam0)
        Wext += 0.5 * (R[0] + R0[0]) * dy - 0.5 * (R[1] + R0[1]) * dy
        R0, lam0 = R, lam
        s_m, s_f, alive = dmg.factors()
        U = xpbd.energies(st, GOH_SKIN, s_m, s_f, alive)[0]
        K = 0.5 * float((st.mass[:, None] * st.v ** 2 * free).sum())
        dead = ~alive
        tip = float(c[dead, 0].max()) if dead.any() else PS.A0
        rows.append(dict(lam=lam, t=k * dt, F=R[0], Wext=Wext, U=U, K=K, D=dmg.dissipated, Er=dmg.eroded, tip=tip,
                         n_dead=int(dead.sum()), n_path=len(tr.elems), J=tr.J_last))
        if tip > PS.L - 6.0:
            break
    pe = np.array(tr.elems, int)
    out = dict(model="pathband", variant=f"pathband_q{ratio:g}", h=h, seed=seed, ratio=ratio, G=G, m=len(T),
               lam_c=PS.lam_c(G), rows=rows, dt=dt, T_load=T_LOAD, n_upd=N_UPD, substeps=st.substeps,
               inverted=st.n_inverted, radius=radius, r_in=R_IN, r_out=R_OUT, path=np.array(tr.points).tolist(),
               path_elems=tr.elems, path_target=dmg.target[pe].tolist(), released=dmg.released,
               growth_log=tr.log, n_clamped=tr.n_clamped, dead_xy=c[~dmg.alive].tolist(),
               cpu=time.process_time() - cpu0, wall=time.time() - t0)
    out_dir = Path(out_dir or OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(out_dir / name(h, seed, ratio, G), "w"))
    return f"h={h} s={seed} q={ratio}: m={len(T)} substeps={st.substeps} path={len(tr.elems)} " \
           f"tip={rows[-1]['tip']:.1f} lam={rows[-1]['lam']:.3f} cpu={out['cpu']:.0f}s wall={out['wall']:.0f}s"


if __name__ == "__main__":
    args = sys.argv[2:]
    ratio = float(args.pop(args.index("--ratio") + 1)) if "--ratio" in args else 1.0
    radius = float(args.pop(args.index("--radius") + 1)) if "--radius" in args else 1.8
    for h in [float(a) for a in args if not a.startswith("--")]:
        print(run((h, 0, ratio, radius)), flush=True)
