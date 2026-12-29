"""E4 single-edge-notch sheet with the path-band model (sim/path_band.py): specimen, meshes, clamps, held-clamp rule and
staggered cap of e4_tracking.py; root (15, -3), first direction +y, stress averaged within RADIUS_H * h, J domain
radii R_IN and R_OUT mm. Grip displacement step DU throughout.
Toughness G_c(t) = G_par (t.a)^2 + G_perp (1 - (t.a)^2), a the Langer direction, G_perp / G_par = ratio, scaled so that
the straight path (crack line +y) has G_c = G (5 N/mm) in every case.
Cases (tag, Langer angle deg, isotropic fibre term): phi0 ... phi90 as e4_tracking.py; iso = kappa 1/3 with the
toughness axis at 0 deg (with ratio 1, everything isotropic); iso45 = kappa 1/3 with the toughness axis at 45 deg
(any deflection then comes from the toughness alone).
Jobs (tag, phi, iso, seed, h, rot, ratio): rot = lattice rotation in deg, None = jittered mesh of that seed.
Writes results/pathband/e4/e4pb_<tag>_q<ratio>_r<rot>.json or ..._s<seed>.json.
Usage: python experiments/e4_pathband.py run <tag> [tag ...] [--ratio R] [--lattice|--jittered] | report   (default: both sets of meshes)
The runs with a fixed averaging radius, results/pathband_v2/e4/h<h>/rad<mm>/, come from Python:
run((tag, phi, iso, seed, h, rot, ratio), out_dir, radius=<mm>).
Env: E4T_PROCS (worker processes, default 3).
"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from sim.material import GOH_SKIN, fibre_dirs
from sim.mesh import sent
from sim.qs import QS, may_stop, strict_dir
from sim.damage import DamageParams
from sim.path_band import PathTracker, PathBandDamage
from e4_deflection import L, W, XC, TIP_Y, G, STAG_CAP, deflection, local_orientation

OUT = strict_dir(ROOT / "results" / "pathband" / "e4")
RADIUS_H = 3.0
R_IN, R_OUT = 1.0, 2.2
DU = 0.05
CASES = {"phi0": (0, False), "phi30": (30, False), "phi45": (45, False), "phi60": (60, False), "phi90": (90, False),
         "iso": (0, True), "iso45": (45, True)}


def name(tag, seed, rot, ratio):
    return f"e4pb_{tag}_q{ratio:g}_{'s%d' % seed if rot is None else 'r%d' % rot}.json"


def toughness(phi_deg, ratio):
    """(G_par, G_perp) with G_c = G on the straight path (crack line +y, at 90 - phi deg to the Langer line)."""
    s2 = np.sin(np.radians(phi_deg)) ** 2
    g_perp = G / (s2 / ratio + 1.0 - s2)
    return g_perp / ratio, g_perp


def run(job, out_dir=None, radius=None):
    """radius: stress-averaging radius of the direction rule in mm (None: RADIUS_H * h)."""
    tag, phi_deg, iso, seed, h, rot, ratio = job
    t0, cpu0 = time.time(), time.process_time()
    X, T = sent(L, W, 4.5, h=h, band=7.0, seed=seed, lattice=rot)
    p = dict(GOH_SKIN, kappa=1.0 / 3.0) if iso else GOH_SKIN
    A = fibre_dirs(np.deg2rad(phi_deg), p["gamma"], len(T))
    qs = QS(X, T, A, p)
    c = X[T].mean(1)
    g_par, g_perp = toughness(phi_deg, ratio)
    tr = PathTracker(X, T, (XC, TIP_Y), (0.0, 1.0), RADIUS_H * h if radius is None else radius, np.deg2rad(phi_deg), g_par, g_perp, R_IN, R_OUT)
    dmg = PathBandDamage(X, T, A, p, DamageParams(Gf=G), tr)
    left, right = X[:, 0] < 2.0, X[:, 0] > L - 2.0
    fixed = np.zeros((len(X), 2), bool); fixed[left | right] = True; fixed = fixed.ravel()
    x = X.copy(); u, rows, held, Wext, Fprev = 0.0, [], 0, 0.0, 0.0
    while u < 0.8 * L:
        du = DU
        if rows and rows[-1]["stag"] == STAG_CAP and held < 60:
            du, held = 0.0, held + 1   # do not advance the grips until damage has stopped changing
        else:
            held = 0
        x[~(left | right), 0] += du * (X[~(left | right), 0] - 2.0) / (L - 4.0)
        u += du; x[right, 0] = X[right, 0] + u
        for it in range(STAG_CAP):
            s_m, s_f, alive = dmg.factors()
            x, nit, ok = qs.solve(x, fixed, s_m, s_f, alive)
            d0, n0, a0 = dmg.d_f.copy(), len(tr.elems), dmg.alive.sum()
            dmg.update(qs.element_F(x), qs.area)
            if np.abs(dmg.d_f - d0).max() < 1e-3 and len(tr.elems) == n0 and dmg.alive.sum() == a0:
                break
        s_m, s_f, alive = dmg.factors()
        Fx = qs.internal_force(x, s_m, s_f, alive)[right, 0].sum()
        Wext += 0.5 * (Fx + Fprev) * du; Fprev = Fx
        U = qs.energy_grad(x, s_m, s_f, alive)[0]
        dead = ~dmg.alive
        ytip = float(c[dead, 1].max()) if dead.any() else TIP_Y
        rows.append(dict(u=u, F=Fx, Wext=Wext, U=U, n_dead=int(dead.sum()), ytip=ytip, D=dmg.dissipated, Er=dmg.eroded, stag=it + 1,
                         n_path=len(tr.elems), J=tr.J_last))
        if len(rows) % 20 == 0:
            print(f"  [{tag} q={ratio} s={seed} r={rot}] u={u:.2f} F={Fx:.1f} ytip={ytip:.2f} path={len(tr.elems)} "
                  f"J={tr.J_last:.2f}", flush=True)
        if may_stop(it + 1 < STAG_CAP or held == 60) and (ytip > W / 2 - 1.5 or (len(rows) > 5 and Fx < 0.05 * max(r["F"] for r in rows)) or not len(tr.cand)):
            break
    pe = np.array(tr.elems, int)
    out = dict(model="pathband", tag=tag, phi=phi_deg, iso=iso, seed=seed, rot=rot, h=h, ratio=ratio, G_par=g_par,
               G_perp=g_perp, n_elem=len(T), rows=rows, dead_xy=c[~dmg.alive].tolist(), radius=tr.radius,
               r_in=R_IN, r_out=R_OUT, du=DU, path=np.array(tr.points).tolist(), path_elems=tr.elems,
               path_target=dmg.target[pe].tolist(), path_booked=dmg.booked[pe].tolist(),
               path_eroded=int((~dmg.alive[pe]).sum()) if len(pe) else 0, growth_log=tr.log, debt=dmg.debt,
               n_clamped=tr.n_clamped, n_no_taut=dmg.n_no_taut, oversized=int(dmg.oversized.any(1).sum()),
               off_path_dead=int((~dmg.alive & ~tr.on).sum()), wall=time.time() - t0, cpu=time.process_time() - cpu0)
    out_dir = Path(out_dir or OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(out_dir / name(tag, seed, rot, ratio), "w"))
    return f"{tag} q={ratio} s={seed} r={rot}: path={len(tr.elems)} steps={len(rows)} wall={out['wall']:.0f}s"


def report(out=OUT):
    import glob
    for p in sorted(glob.glob(str(out / "e4pb_*.json"))):
        r = json.load(open(p)); ang, length = deflection(r["dead_xy"]); loc = local_orientation(r["dead_xy"])
        print(f"{Path(p).stem:24s} global={ang:6.1f} local={loc:5.1f} length={length:4.1f} mm "
              f"Fpeak={max(q['F'] for q in r['rows']):6.1f} path={len(r['path_elems'])} eroded={r['path_eroded']} "
              f"clamped={r['n_clamped']} wall={r['wall']:.0f}s")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        args = sys.argv[2:]
        ratio = float(args.pop(args.index("--ratio") + 1)) if "--ratio" in args else 1.0
        tags = [a for a in args if a in CASES]
        meshes = ([(0, r) for r in (0, 30, 60)] if "--jittered" not in args else []) + \
                 ([(s, None) for s in (0, 1, 2)] if "--lattice" not in args else [])
        js = [(t, *CASES[t][:1], CASES[t][1], s, 0.45, r, ratio) for t in tags for s, r in meshes]
        js = [j for j in js if not (OUT / name(j[0], j[3], j[5], ratio)).exists()]
        with Pool(min(int(os.environ.get("E4T_PROCS", "3")), max(len(js), 1))) as pool:
            for msg in pool.imap_unordered(run, js):
                print(msg, flush=True)
    else:
        report()
