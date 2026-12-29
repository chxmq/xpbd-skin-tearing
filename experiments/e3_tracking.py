"""E3 pure-shear tear with crack tracking (sim/crack_tracking.py): the crack-band ('cb') runs of e3_pureshear.py with
damage allowed only on a crack path tracked from the slit end (A0, 0), first direction signed toward +x, stress averaged
over intact elements within RADIUS_H * h of the tip (as e4_tracking.py); growth trigger as in e4_tracking.py (--ring:
ring trigger, results in results/e3_tracking/ring/; --zone: ring trigger plus tip zone, results/e3_tracking/zone/). Strip, damage band |y| < BAND, load path,
staggered cap and held clamps are those of e3_pureshear.py; as in e4_tracking.py a load step's staggered iterations
also continue while the path grew in the last update.
Jobs (h, seed, rot): rot = lattice rotation in deg, None = jittered mesh of that seed. G from E3_G (default 5).
Writes results/e3_tracking/e3t_cb_h<h>_s<seed>_G<G>.json or ..._r<rot>_G<G>.json (keys of e3_pureshear.run, plus the path).
Usage: python experiments/e3_tracking.py run [h ...] [--lattice] [--ring|--zone|--disc] | report [--ring|--zone|--disc]
--disc: ring trigger, damage allowed in every element near the tip; results/e3_tracking/zone_disc/. The stored runs are in ring/,
zone/ and zone_disc/, and those with E3_ONSET=e2 (ring trigger) directly in results/e3_onset_fm/e3_tracking/.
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
from sim.mesh import trouser
from sim.qs import QS, STRICT, may_stop, strict_dir
from sim.damage import Damage, DamageParams
from sim.crack_tracking import CrackTracker
from e3_pureshear import E0, C0, BAND, L, H0, A0, LANGER, STAG_CAP, ONSET_E2, lam_c, summarise
from e4_tracking import RADIUS_H, RING_H

OUT = strict_dir(ROOT / "results" / ("e3_onset_fm/e3_tracking" if ONSET_E2 else "e3_tracking"))   # E3_ONSET=e2: own folder


def name(h, seed, rot, G):
    return f"e3t_cb_h{h:g}_{'s%d' % seed if rot is None else 'r%d' % rot}_G{G:g}.json"


def run(job, out_dir=None, G=None, ring=False, tip_zone=False):
    h, seed, rot = job
    ring = ring or tip_zone
    out_dir = out_dir or (OUT / "zone_disc" if tip_zone == "disc" else OUT / "zone" if tip_zone else OUT / "ring" if ring else OUT)
    G = float(os.environ.get("E3_G", "5")) if G is None else G
    t_wall, t_cpu = time.perf_counter(), time.process_time()
    X, T = trouser(L, H0, A0, h=h, band=1.5, seed=seed, lattice=rot)
    m = len(T)
    A = fibre_dirs(LANGER, GOH_SKIN["gamma"], m)
    qs = QS(X, T, A, GOH_SKIN)
    c = X[T].mean(1)
    zone = (c[:, 0] > A0 - 1.0) & (c[:, 0] < L - 2.0) & (np.abs(c[:, 1]) < BAND)
    dmg = Damage(X, T, A, GOH_SKIN, DamageParams(E0=E0, c0=C0, Gf=G), zone=zone)
    dmg.tracker = tr = CrackTracker(X, T, (A0, 0.0), (1.0, 0.0), RADIUS_H * h, ring=RING_H * h if ring else None,
                                    tip_zone=tip_zone)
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
            d0, n0 = dmg.d_f.copy(), len(tr.elems)
            n_er = dmg.update(qs.element_F(x), qs.area)
            if (n_er == 0 or not STRICT) and np.abs(dmg.d_f - d0).max() < 1e-3 and len(tr.elems) == n0:
                break
        s_m, s_f, alive = dmg.factors()
        Fy = qs.internal_force(x, s_m, s_f, alive)[top, 1].sum()
        Wext += 0.5 * (Fy + Fprev) * dl * H0; Fprev = Fy
        U = qs.energy_grad(x, s_m, s_f, alive)[0]
        dead = ~dmg.alive
        tip = float(c[dead, 0].max()) if dead.any() else A0
        rows.append(dict(lam=lam, F=Fy, Wext=Wext, U=U, D=dmg.dissipated, Er=dmg.eroded, tip=tip,
                         n_dead=int(dead.sum()), stag=it + 1, n_path=len(tr.elems)))
        if len(rows) % 10 == 0:
            print(f"  [h={h} s={seed} r={rot}] lam={lam:.3f} (lam_c={lc:.3f}) F={Fy:.2f} tip={tip:.1f} dead={int(dead.sum())} "
                  f"path={len(tr.elems)}", flush=True)
        if tip > L - 6.0 and may_stop(it + 1 < STAG_CAP or held == 60):
            break
    out = dict(variant="cb", h=h, seed=seed, rot=rot, G=G, m=m, lam_c=lc, rows=rows, band=1.0,
               oversized=int(dmg.oversized.sum()), dead_xy=c[~dmg.alive].tolist(), stag_cap=STAG_CAP,
               wall=time.perf_counter() - t_wall, cpu=time.process_time() - t_cpu,
               area_dead=qs.area[~dmg.alive].tolist(), Df_dead=dmg.D_f[~dmg.alive].tolist(),
               g_dead=(dmg.Y0 + dmg.s_on * dmg.Es)[~dmg.alive].tolist(), h_dead=dmg.h[~dmg.alive].tolist(),
               path=np.array(tr.points).tolist(), path_elems=tr.elems, n_clamped=tr.n_clamped,
               path_eroded=int((~dmg.alive[tr.elems]).sum()) if tr.elems else 0, radius=RADIUS_H * h,
               trigger="ring" if ring else "own", ring=tr.ring, n_forced=tr.n_forced,
               **(dict(tip_zone=tip_zone, n_off_path_started=int((dmg.on_f.any(1) & ~tr.on).sum()),
                       n_off_path_eroded=int((~dmg.alive & ~tr.on).sum())) if tip_zone else {}))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(out_dir) / name(h, seed, rot, G), "w"))
    return f"h={h} s={seed} r={rot} G={G}: m={m} steps={len(rows)} path={len(tr.elems)} wall={out['wall']:.0f}s"


def gc_over_g(r):
    """Booked energy per unit crack area over G: (damage dissipation + eroded energy) at the end / extension / G."""
    q = r["rows"][-1]
    ext = q["tip"] - A0
    s = summarise(r)
    return ((s["G_end"] if s else (q["D"] + q["Er"]) / ext) / r["G"]) if ext > 0 else np.nan, ext


def report(out=OUT):
    import glob
    for p in sorted(glob.glob(str(out / "e3t_*.json"))):
        r = json.load(open(p)); gc, ext = gc_over_g(r)
        print(f"{Path(p).stem:26s} m={r['m']:6d} Gc/G={gc:.3f} ext={ext:5.1f} mm path={len(r['path_elems'])} "
              f"eroded on path={r['path_eroded']} clamped={r['n_clamped']} oversized={r['oversized']} wall={r['wall']:.0f}s")


if __name__ == "__main__":
    ring, tz = "--ring" in sys.argv, "disc" if "--disc" in sys.argv else "--zone" in sys.argv
    out = OUT / "zone_disc" if tz == "disc" else OUT / "zone" if tz else OUT / "ring" if ring else OUT
    if sys.argv[1] == "run":
        hs = [float(a) for a in sys.argv[2:] if a[0].isdigit()] or [0.6, 0.4, 0.2]
        js = [(h, 0, r) for h in sorted(hs) for r in (0, 30, 60)] if "--lattice" in sys.argv else \
             [(h, s, None) for h in sorted(hs) for s in (0, 1, 2)]
        G = float(os.environ.get("E3_G", "5"))
        js = [j for j in js if not (out / name(*j, G)).exists()]
        with Pool(min(int(os.environ.get("E3_PROCS", "3")), max(len(js), 1))) as pool:
            for msg in pool.imap_unordered(partial(run, ring=ring, tip_zone=tz), js):
                print(msg, flush=True)
    else:
        report(out)
