"""E3 pure-shear tear with the path-band model (sim/path_band.py): the strip, load path, staggered cap and held clamps
of e3_tracking.py, with PathBandDamage and PathTracker instead of the crack band (root (A0, 0), first direction +x,
stress averaged within RADIUS_H * h, J domain radii R_IN and R_OUT mm). Langer line along the load (y), so the
straight crack runs across it: G_perp = G (E3_G, default 5) and G_par = G / ratio.
Jobs (h, seed, rot, ratio): rot = lattice rotation in deg, None = jittered mesh of that seed.
Writes results/pathband/e3/e3pb_h<h>_s<seed>|r<rot>_q<ratio>_G<G>.json.
Usage: python experiments/e3_pathband.py run [h ...] [--lattice] [--ratio R] | report
The runs with a fixed averaging radius, results/pathband_v2/e3/rad<mm>/, come from Python:
run((h, seed, rot, ratio), out_dir, radius=<mm>).
Env: E3_PROCS (worker processes, default 3).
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
from sim.mesh import trouser
from sim.qs import QS, may_stop, strict_dir
from sim.damage import DamageParams
from sim.path_band import PathTracker, PathBandDamage
from e3_pureshear import L, H0, A0, LANGER, STAG_CAP, W0, lam_c

OUT = strict_dir(ROOT / "results" / "pathband" / "e3")
RADIUS_H = 3.0
R_IN, R_OUT = 1.0, 2.2


def name(h, seed, rot, ratio, G):
    return f"e3pb_h{h:g}_{'s%d' % seed if rot is None else 'r%d' % rot}_q{ratio:g}_G{G:g}.json"


def run(job, out_dir=None, G=None, radius=None):
    """radius: stress-averaging radius of the direction rule in mm (None: RADIUS_H * h)."""
    h, seed, rot, ratio = job
    G = float(os.environ.get("E3_G", "5")) if G is None else G
    t_wall, t_cpu = time.perf_counter(), time.process_time()
    X, T = trouser(L, H0, A0, h=h, band=1.5, seed=seed, lattice=rot)
    m = len(T)
    A = fibre_dirs(LANGER, GOH_SKIN["gamma"], m)
    qs = QS(X, T, A, GOH_SKIN)
    c = X[T].mean(1)
    tr = PathTracker(X, T, (A0, 0.0), (1.0, 0.0), RADIUS_H * h if radius is None else radius, LANGER, G / ratio, G, R_IN, R_OUT)
    dmg = PathBandDamage(X, T, A, GOH_SKIN, DamageParams(Gf=G), tr)
    top, bot = X[:, 1] > H0 / 2 - 1e-9, X[:, 1] < -H0 / 2 + 1e-9
    fixed = np.zeros((len(X), 2), bool); fixed[top | bot] = True; fixed = fixed.ravel()
    x = X.copy()
    rows, lam, Wext, Fprev, held = [], 1.0, 0.0, 0.0, 0
    lc = lam_c(G)
    while lam < 1.6:
        dl = 0.01 if lam < lc - 0.12 else 0.002
        if rows and rows[-1]["stag"] == STAG_CAP and held < 60:
            dl, held = 0.0, held + 1   # do not advance the grips until damage has stopped changing
        else:
            held = 0
        x[:, 1] += dl * H0 * (X[:, 1] / H0) * (~(top | bot))
        lam += dl
        x[top, 1] = X[top, 1] * lam; x[bot, 1] = X[bot, 1] * lam
        for it in range(STAG_CAP):
            s_m, s_f, alive = dmg.factors()
            x, nit, ok = qs.solve(x, fixed, s_m, s_f, alive)
            d0, n0, a0 = dmg.d_f.copy(), len(tr.elems), dmg.alive.sum()
            dmg.update(qs.element_F(x), qs.area)
            if np.abs(dmg.d_f - d0).max() < 1e-3 and len(tr.elems) == n0 and dmg.alive.sum() == a0:
                break
        s_m, s_f, alive = dmg.factors()
        Fy = qs.internal_force(x, s_m, s_f, alive)[top, 1].sum()
        Wext += 0.5 * (Fy + Fprev) * dl * H0; Fprev = Fy
        U = qs.energy_grad(x, s_m, s_f, alive)[0]
        dead = ~dmg.alive
        tip = float(c[dead, 0].max()) if dead.any() else A0
        rows.append(dict(lam=lam, F=Fy, Wext=Wext, U=U, D=dmg.dissipated, Er=dmg.eroded, tip=tip,
                         n_dead=int(dead.sum()), stag=it + 1, n_path=len(tr.elems), J=tr.J_last))
        if len(rows) % 10 == 0:
            print(f"  [h={h} s={seed} r={rot} q={ratio}] lam={lam:.3f} (lam_c={lc:.3f}) F={Fy:.2f} tip={tip:.1f} "
                  f"path={len(tr.elems)} J={tr.J_last:.2f}", flush=True)
        if tip > L - 6.0 and may_stop(it + 1 < STAG_CAP or held == 60):
            break
    pe = np.array(tr.elems, int)
    out = dict(model="pathband", h=h, seed=seed, rot=rot, ratio=ratio, G=G, G_par=G / ratio, G_perp=G, m=m, lam_c=lc,
               rows=rows, stag_cap=STAG_CAP, radius=tr.radius, r_in=R_IN, r_out=R_OUT,
               wall=time.perf_counter() - t_wall, cpu=time.process_time() - t_cpu,
               dead_xy=c[~dmg.alive].tolist(), path=np.array(tr.points).tolist(), path_elems=tr.elems,
               path_target=dmg.target[pe].tolist(), path_budget=dmg.budget[pe].tolist(),
               path_booked=dmg.booked[pe].tolist(), path_removed=dmg.removed_at[pe].tolist(),
               path_area=qs.area[pe].tolist(), path_eroded=int((~dmg.alive[pe]).sum()) if len(pe) else 0,
               growth_log=tr.log, debt=dmg.debt, n_clamped=tr.n_clamped, n_no_taut=dmg.n_no_taut,
               oversized=int(dmg.oversized.any(1).sum()), off_path_dead=int((~dmg.alive & ~tr.on).sum()))
    out_dir = Path(out_dir or OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(out_dir / name(h, seed, rot, ratio, G), "w"))
    return f"h={h} s={seed} r={rot} q={ratio}: m={m} steps={len(rows)} path={len(tr.elems)} wall={out['wall']:.0f}s"


def g_rt(r, lo=A0 + 3.0, hi=L - 8.0):
    """Rivlin-Thomas energy release rate W0(lam_ss) * H0, lam_ss the growth-weighted mean clamp stretch over the load
    steps in which the tip (furthest removed centroid) advanced inside (lo, hi); None if it never did."""
    lam = np.array([q["lam"] for q in r["rows"]]); tip = np.array([q["tip"] for q in r["rows"]])
    da = np.diff(tip, prepend=A0)
    w = (tip > lo) & (tip < hi) & (da > 0)
    if not w.any():
        return None
    lam_ss = float((lam[w] * da[w]).sum() / da[w].sum())
    return W0(lam_ss) * H0, lam_ss


def report(out=OUT):
    import glob
    for p in sorted(glob.glob(str(out / "e3pb_*.json"))):
        r = json.load(open(p)); q = r["rows"][-1]; ext = q["tip"] - A0
        grt = g_rt(r)
        print(f"{Path(p).stem:30s} m={r['m']:6d} ext={ext:5.1f} booked/G={(q['D'] + q['Er']) / ext / r['G']:.3f} "
              f"G_RT/G={grt[0] / r['G'] if grt else float('nan'):.3f} "
              f"unbooked/G={(q['Wext'] - q['U'] - q['D'] - q['Er']) / ext / r['G']:.3f} "
              f"Fmax={max(z['F'] for z in r['rows']):.0f} path={len(r['path_elems'])} wall={r['wall']:.0f}s")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        args = sys.argv[2:]
        ratio = float(args.pop(args.index("--ratio") + 1)) if "--ratio" in args else 1.0
        hs = [float(a) for a in args if a[0].isdigit()] or [0.6, 0.4, 0.2]
        js = [(h, 0, r, ratio) for h in sorted(hs) for r in (0, 30, 60)] if "--lattice" in sys.argv else \
             [(h, s, None, ratio) for h in sorted(hs) for s in (0, 1, 2)]
        G = float(os.environ.get("E3_G", "5"))
        js = [j for j in js if not (OUT / name(*j, G)).exists()]
        with Pool(min(int(os.environ.get("E3_PROCS", "3")), max(len(js), 1))) as pool:
            for msg in pool.imap_unordered(run, js):
                print(msg, flush=True)
    else:
        report()
