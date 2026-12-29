"""E4 with crack tracking (sim/crack_tracking.py): the runs of e4_deflection.py with damage allowed only on a crack path
tracked from the notch. Specimen, meshes, load path, held clamps, model and onset parameters are those of
e4_deflection.py; the one change to the loop is that a load step's staggered iterations also continue while the path
grew in the last damage update (a grown path changes the problem even when no damage value changed yet).
Tracking: root at the middle of the slit end (15, -3), first direction signed toward +y, stress averaged over intact
elements within RADIUS_H * h of the tip. Growth trigger: the candidate element's own onset (default; results in
results/e4_tracking/) or, with --ring, onset of any intact element within RING_H * h ahead of the tip, the entered
element then starting at once (results/e4_tracking/ring/); with --zone, the ring trigger plus damage allowed in the
ring elements ahead of the tip (tip zone; results/e4_tracking/zone/); see sim/crack_tracking.py.
Jobs (tag, phi, iso, seed, h, rot): rot = lattice rotation in deg (sim.mesh.lattice_points), None = jittered mesh of
that seed. Writes results/e4_tracking/e4t_<tag>_r<rot>.json or e4t_<tag>_s<seed>.json, with the tracked polyline.
Usage: python experiments/e4_tracking.py run [screen|full] [--ring|--zone|--disc] | report [--ring|--zone|--disc]
Env: E4T_PROCS (worker processes, default 3); E4_ONSET=e2 (onset parameters, see e4_deflection.py).
run(..., G=...) overrides the fracture energy of e4_deflection.py (stored as G in the result).
"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path
from multiprocessing import Pool
from functools import partial
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from sim.material import GOH_SKIN, fibre_dirs
from sim.mesh import sent
from sim.qs import QS, STRICT, may_stop, strict_dir
from sim.damage import Damage, DamageParams
from sim.crack_tracking import CrackTracker
from e4_deflection import L, W, A0, XC, TIP_Y, G as G_E4, BETA, STAG_CAP, CAL, deflection, local_orientation

OUT = strict_dir(ROOT / "results" / ("e3_onset_fm/e4_tracking" if os.environ.get("E4_ONSET") == "e2" else "e4_tracking"))   # own folder
RADIUS_H = 3.0   # stress-averaging radius in element sizes
RING_H = 1.0     # ring-trigger radius in element sizes (--ring)
CASES = (("phi0", 0, False), ("phi30", 30, False), ("phi45", 45, False), ("phi60", 60, False), ("phi90", 90, False),
         ("iso", 0, True))


def name(tag, seed, rot):
    return f"e4t_{tag}_s{seed}.json" if rot is None else f"e4t_{tag}_r{rot}.json"


def run(job, out_dir=None, ring=False, tip_zone=False, G=None):
    tag, phi_deg, iso, seed, h, rot = job
    Gf = G_E4 if G is None else G
    ring = ring or tip_zone
    out_dir = out_dir or (OUT / "zone_disc" if tip_zone == "disc" else OUT / "zone" if tip_zone else OUT / "ring" if ring else OUT)
    t0, cpu0 = time.time(), time.process_time()
    X, T = sent(L, W, A0, h=h, band=7.0, seed=seed, lattice=rot)
    p = dict(GOH_SKIN, kappa=1.0 / 3.0) if iso else GOH_SKIN
    A = fibre_dirs(np.deg2rad(phi_deg), p["gamma"], len(T))
    qs = QS(X, T, A, p)
    c = X[T].mean(1)
    zone = (c[:, 0] > 3.0) & (c[:, 0] < L - 3.0)
    dmg = Damage(X, T, A, p, DamageParams(E0=CAL["E0"], c0=CAL["c0"], Gf=Gf, band=BETA), zone=zone)
    dmg.tracker = tr = CrackTracker(X, T, (XC, TIP_Y), (0.0, 1.0), RADIUS_H * h, ring=RING_H * h if ring else None,
                                    tip_zone=tip_zone)
    left, right = X[:, 0] < 2.0, X[:, 0] > L - 2.0
    fixed = np.zeros((len(X), 2), bool); fixed[left | right] = True; fixed = fixed.ravel()
    x = X.copy(); u, rows, held = 0.0, [], 0
    while u < 0.8 * L:
        du = 0.15 if not rows or rows[-1]["n_dead"] == 0 else 0.05
        if rows and rows[-1]["stag"] == STAG_CAP and held < 60:
            du, held = 0.0, held + 1   # do not advance the grips until damage has stopped changing
        else:
            held = 0
        x[~(left | right), 0] += du * (X[~(left | right), 0] - 2.0) / (L - 4.0)
        u += du; x[right, 0] = X[right, 0] + u
        for it in range(STAG_CAP):
            s_m, s_f, alive = dmg.factors()
            x, nit, ok = qs.solve(x, fixed, s_m, s_f, alive)
            d0, n0 = dmg.d_f.copy(), len(tr.elems)
            n_er = dmg.update(qs.element_F(x), qs.area)
            if (n_er == 0 or not STRICT) and np.abs(dmg.d_f - d0).max() < 1e-3 and len(tr.elems) == n0:
                break
        s_m, s_f, alive = dmg.factors()
        Fx = qs.internal_force(x, s_m, s_f, alive)[right, 0].sum()
        dead = ~dmg.alive
        ytip = float(c[dead, 1].max()) if dead.any() else TIP_Y
        rows.append(dict(u=u, F=Fx, n_dead=int(dead.sum()), ytip=ytip, D=dmg.dissipated, stag=it + 1, n_path=len(tr.elems)))
        if len(rows) % 10 == 0:
            print(f"  [{tag} s={seed} r={rot}] u={u:.2f} F={Fx:.1f} ytip={ytip:.2f} dead={int(dead.sum())} path={len(tr.elems)}", flush=True)
        if may_stop(it + 1 < STAG_CAP or held == 60) and (ytip > W / 2 - 1.5 or (len(rows) > 5 and Fx < 0.05 * max(r["F"] for r in rows))):
            break
    out = dict(tag=tag, phi=phi_deg, iso=iso, seed=seed, rot=rot, h=h, n_elem=len(T), rows=rows, dead_xy=c[~dmg.alive].tolist(),
               modes=np.bincount(dmg.mode.ravel(), minlength=3).tolist(), E0=CAL["E0"], c0=CAL["c0"],
               modes_eroded=np.bincount(dmg.mode[~dmg.alive].ravel(), minlength=3).tolist(),
               oversized=np.bincount(dmg.mode[dmg.oversized], minlength=3).tolist(),
               onset_h=dmg.h[dmg.on_f].tolist(), onset_mode=dmg.mode[dmg.on_f].tolist(),
               path=np.array(tr.points).tolist(), path_elems=tr.elems, n_clamped=tr.n_clamped,
               path_eroded=int((~dmg.alive[tr.elems]).sum()) if tr.elems else 0, radius=RADIUS_H * h,
               trigger="ring" if ring else "own", ring=tr.ring, n_forced=tr.n_forced,
               **(dict(tip_zone=tip_zone, n_off_path_started=int((dmg.on_f.any(1) & ~tr.on).sum()),
                       n_off_path_eroded=int((~dmg.alive & ~tr.on).sum())) if tip_zone else {}),
               wall=time.time() - t0, cpu=time.process_time() - cpu0, **({} if G is None else dict(G=G)))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(out_dir) / name(tag, seed, rot), "w"))
    return f"{tag} s={seed} r={rot}: dead={int((~dmg.alive).sum())} path={len(tr.elems)} steps={len(rows)} wall={out['wall']:.0f}s"


def jobs(which, out=OUT):
    cases = [cs for cs in CASES if which == "full" or cs[0] in ("phi0", "phi45", "phi90", "iso")]
    js = [(t, p, iso, 0, 0.45, r) for t, p, iso in cases for r in (0, 30, 60)] + \
         [(t, p, iso, s, 0.45, None) for t, p, iso in cases for s in (0, 1, 2)]
    return [j for j in js if not (out / name(j[0], j[3], j[5])).exists()]   # resume


def report(out=OUT):
    import glob
    for p in sorted(glob.glob(str(out / "e4t_*.json"))):
        r = json.load(open(p)); ang, length = deflection(r["dead_xy"]); loc = local_orientation(r["dead_xy"])
        P = np.array(r["path"]); d = P[-1] - P[0]
        print(f"{Path(p).stem:18s} global={ang:6.1f} local={loc:5.1f} path chord={np.degrees(np.arctan2(d[0], d[1])):6.1f} deg "
              f"length={length:4.1f} mm Fpeak={max(q['F'] for q in r['rows']):6.1f} path={len(r['path_elems'])} "
              f"eroded on path={r['path_eroded']} clamped={r['n_clamped']} wall={r['wall']:.0f}s")


if __name__ == "__main__":
    ring, tz = "--ring" in sys.argv, "disc" if "--disc" in sys.argv else "--zone" in sys.argv
    out = OUT / "zone_disc" if tz == "disc" else OUT / "zone" if tz else OUT / "ring" if ring else OUT
    if sys.argv[1] == "run":
        js = jobs("full" if "full" in sys.argv else "screen", out)
        with Pool(min(int(os.environ.get("E4T_PROCS", "3")), max(len(js), 1))) as pool:
            for msg in pool.imap_unordered(partial(run, ring=ring, tip_zone=tz), js):
                print(msg, flush=True)
    else:
        report(out)
