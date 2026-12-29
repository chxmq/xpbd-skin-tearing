"""E5: damage-anticipating Rivara refinement on a free-path U-notched specimen (G = 5 N/mm, beta = 1).

A blunt notch (tip radius 0.75 mm) is used so that the peak force converges under uniform refinement
(onset is strength-based; at a sharp slit the peak keeps changing with tip resolution).

Single-edge-notch tension as in E4 (30 x 15 mm, slit to y = -3 at x = 15, load along x), Langer line at
PHI from the load axis. The crack path is not known in advance, so a uniform mesh must be fine everywhere.
Snap-back bound h_crit = G/(2 Y0^f) = 0.81 mm (beta = 1); target h_target = 0.4 mm.
Runs: uniform 1.2/0.8/0.55/0.4/0.3 mm, and coarse
1.2 mm + refinement to 0.4 mm with r_ref in {0.6, 0.7, 0.8, 0.9}; more seeds: see E5_SEEDS below.
Indicator per live element: r = max(max_i E_i / E0, (I1 - 3) / c0); mark when r >= r_ref and the longest
material edge exceeds h_target; refine after each converged solve and re-solve until nothing is marked;
only then update damage. Children inherit all per-element arrays (P1 field reproduced exactly).
report prints peak force, damage dissipation, crack path vs the fine reference, element count, wall time,
splits of already-damaged elements, misses (onset in an element still larger than h_target).
E5_MESH=lattice: uniform 0.4 mm and adaptive r_ref = 0.9 (from 1.2 mm) on uniform right-triangle grids
(sim.mesh.lattice_points, spacing h) rotated by 0, 30 and 60 deg about the notch apex instead of the jittered meshes;
writes and reports results/e5_mesh_rotation/e5_<tag>_r<rotation>.json.
Usage: python experiments/e5_adaptive.py run | report
"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim.material import GOH_SKIN, fibre_dirs, energy_parts
from sim.mesh import sent
from sim.qs import QS, STRICT, may_stop, strict_dir
from sim.damage import Damage, DamageParams, psi_f_of_E, ONSET_E3_E6
from sim.rivara import refine, edge_lengths_material

RES = ROOT / "results"
E0, C0 = ONSET_E3_E6["E0"], ONSET_E3_E6["c0"]
G, BETA, PHI = 5.0, 1.0, 90.0
L, W, A0, XC = 30.0, 15.0, 4.5, 15.0
TIP_Y = -W / 2 + A0
RTIP = 0.75
H_CRIT = G / (2 * BETA * psi_f_of_E(E0, GOH_SKIN))
H_TARGET = 0.4  # < 0.8 h_crit; matches the uniform reference sequence
STAG_CAP = 80
HOLD = os.environ.get("E5_HOLD", "1") != "0"   # hold the clamps while the staggered loop is at its cap
OUT = RES if HOLD else RES / "no_hold"         # E5_HOLD=0: comparison runs without holding
LATTICE = os.environ.get("E5_MESH") == "lattice"
if LATTICE:
    OUT = OUT / "e5_mesh_rotation"
OUT = strict_dir(OUT)
SNAPS = None  # experiments/demo.py sets a list to record every solver iteration; None in normal runs
DAMAGE_ARRAYS = ("d_f", "on_f", "mode", "E_on", "s_on", "Y0", "Es", "chi", "h", "oversized", "alive", "zone", "e0_scale",
                 "D_f", "off_f")  # D_f, off_f: R1 state (per unit volume, so children copy it)


def run(job):
    tag, h_base, h_target, r_ref = job[:4]
    seed = job[4] if len(job) > 4 else 0
    rot = job[5] if len(job) > 5 else None   # lattice rotation (deg); None = jittered mesh of this seed
    X, T = sent(L, W, A0, h=h_base, band=L, seed=seed, tip_radius=RTIP, lattice=rot)  # band = L: uniform size
    A = fibre_dirs(np.deg2rad(PHI), GOH_SKIN["gamma"], len(T))
    c = X[T].mean(1)
    zone = (c[:, 0] > 3.0) & (c[:, 0] < L - 3.0)
    pd = DamageParams(E0=E0, c0=C0, Gf=G, band=BETA)
    dmg = Damage(X, T, A, GOH_SKIN, pd, zone=zone)
    qs = QS(X, T, A, GOH_SKIN)
    x = X.copy()
    st = dict(n_split=0, n_closure=0, split_damaged=0, misses=0, onsets=0)

    def bc(X):
        left, right = X[:, 0] < 2.0, X[:, 0] > L - 2.0
        f = np.zeros((len(X), 2), bool); f[left | right] = True
        return left, right, f.ravel()

    left, right, fixed = bc(X)
    rows, u, t0, c0, held = [], 0.0, time.time(), time.process_time(), 0
    while u < 0.8 * L:
        du = 0.15 if not rows or rows[-1]["n_dead"] == 0 else 0.05
        if HOLD:
            du = 0.05 if u >= 6.0 - 1e-9 else du          # resolve the force peak to about 1 %
            if rows and rows[-1]["stag"] == STAG_CAP and held < 60:
                du, held = 0.0, held + 1                    # do not advance the grips until damage has stopped changing
            else:
                held = 0
        free = ~(left | right)
        x[free, 0] += du * (X[free, 0] - 2.0) / (L - 4.0)
        u += du; x[right, 0] = X[right, 0] + u
        for it in range(STAG_CAP):
            s_m, s_f, alive = dmg.factors()
            x, nit, ok = qs.solve(x, fixed, s_m, s_f, alive)
            if h_target is not None:
                for _ in range(8):
                    F = qs.element_F(x)
                    _, _, _, _, J, E = energy_parts(F, dmg.A, GOH_SKIN)
                    C = np.einsum("mki,mkj->mij", F, F)
                    I1 = np.einsum("mii->m", C) + 1.0 / J**2
                    r = np.maximum(E.max(1) / E0, (I1 - 3.0) / C0)
                    size = edge_lengths_material(X, T).max(1)
                    mark = dmg.alive & dmg.zone & (r >= r_ref) & (size > h_target)
                    if not mark.any():
                        break
                    m0 = len(T)
                    ref = refine(X, x, np.zeros_like(x), T, mark,
                                 elem={k: getattr(dmg, k) for k in DAMAGE_ARRAYS} | {"A": dmg.A})
                    st["n_split"] += ref.n_split; st["n_closure"] += ref.n_closure
                    st["split_damaged"] += int(dmg.on_f.any(1)[ref.parent[m0:]].sum())
                    X, x, T = ref.X, ref.x, ref.T
                    dmg2 = Damage(X, T, ref.elem["A"], GOH_SKIN, pd)
                    for k in DAMAGE_ARRAYS:
                        setattr(dmg2, k, ref.elem[k].copy())
                    dmg2.dissipated, dmg2.eroded = dmg.dissipated, dmg.eroded
                    dmg = dmg2
                    qs = QS(X, T, dmg.A, GOH_SKIN)
                    left, right, fixed = bc(X)
                    s_m, s_f, alive = dmg.factors()
                    x, nit, ok = qs.solve(x, fixed, s_m, s_f, alive)
            if SNAPS is not None:  # equilibrium of every staggered iteration, so an unstable tear is visible
                Fs = qs.internal_force(x, *dmg.factors())[right, 0].sum()
                SNAPS.append(dict(u=u, it=it, F=Fs, x=x.copy(), T=T.copy(), alive=dmg.alive.copy(), d=dmg.d_f.max(1)))
            on0, d0 = dmg.on_f.copy(), dmg.d_f.copy()
            n_er = dmg.update(qs.element_F(x), qs.area)
            new = (dmg.on_f & ~on0).any(1)
            if new.any():
                st["onsets"] += int(new.sum())
                if h_target is not None:
                    st["misses"] += int((edge_lengths_material(X, T)[new].max(1) > h_target * 1.0001).sum())
            if (n_er == 0 or not STRICT) and np.abs(dmg.d_f - d0).max() < 1e-3:
                break
        s_m, s_f, alive = dmg.factors()
        Fx = qs.internal_force(x, s_m, s_f, alive)[right, 0].sum()
        dead = ~dmg.alive
        cc = X[T].mean(1)
        ytip = float(cc[dead, 1].max()) if dead.any() else TIP_Y
        rows.append(dict(u=u, F=Fx, n_dead=int(dead.sum()), ytip=ytip, D=dmg.dissipated, m=len(T), t=time.time() - t0,
                         cpu=time.process_time() - c0, stag=it + 1))
        if len(rows) % 10 == 0:
            print(f"  [{tag}] u={u:.2f} F={Fx:.1f} ytip={ytip:.2f} m={len(T)} t={time.time() - t0:.0f}s", flush=True)
        if may_stop(it + 1 < STAG_CAP or held == 60 or not HOLD) and (ytip > W / 2 - 1.5 or (len(rows) > 5 and Fx < 0.05 * max(q["F"] for q in rows))):
            break
    cc = X[T].mean(1)
    out = dict(tag=tag, seed=seed, h_base=h_base, h_target=h_target, r_ref=r_ref, rows=rows, stats=st,
               dead_xy=cc[~dmg.alive].tolist(), oversized=int(dmg.oversized.sum()), wall=time.time() - t0,
               cpu=time.process_time() - c0)
    if rot is not None:
        out["rot"] = rot
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / (f"e5_{tag}_r{rot}.json" if rot is not None else f"e5_{tag}.json" if seed == 0 else f"e5_{tag}_s{seed}.json"), "w"))
    return f"{tag}: m_final={len(T)} wall={time.time() - t0:.0f}s stats={st}"


def report():
    import glob
    ref = RES / "e5_uniform0.3.json"
    path_ref = np.array(json.load(open(ref))["dead_xy"]) if ref.exists() else None
    for p in sorted(glob.glob(str(OUT / "e5_*.json"))):
        if "summary" in p:
            continue
        r = json.load(open(p)); R = r["rows"]
        F = np.array([q["F"] for q in R]); D = np.array([q["D"] for q in R]); yt = np.array([q["ytip"] for q in R])
        span = yt.max() - TIP_Y
        dist = np.nan
        if path_ref is not None and len(r["dead_xy"]):
            from scipy.spatial import cKDTree
            P = np.array(r["dead_xy"])
            dist = float(np.mean(cKDTree(path_ref).query(P)[0]))
        print(f"{Path(p).stem:18s} m_final={R[-1]['m']:6d} wall={r['wall']:.0f}s peakF={F.max():.1f} N/mm "
              f"D/len={D[-1] / max(span, 1e-9) / G:.3f} G  crack={span:.1f} mm  path_dist={dist:.2f} mm "
              f"oversized={r['oversized']} {r['stats']}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        jobs = [(f"uniform{h:g}", h, None, None) for h in (0.3, 0.4, 0.55, 0.8, 1.2)] + \
               [(f"adapt_r{r:g}", 1.2, H_TARGET, r) for r in (0.6, 0.7, 0.8, 0.9)]
        if os.environ.get("E5_SEEDS"):
            jobs = [(t, hb, ht, rr, sd) for sd in (1, 2) for (t, hb, ht, rr) in
                    [("uniform0.4", 0.4, None, None), ("adapt_r0.8", 1.2, H_TARGET, 0.8), ("adapt_r0.9", 1.2, H_TARGET, 0.9)]]
        if os.environ.get("E5_SEEDS") == "more":  # seeds 3 and 4 of uniform 0.4 mm and adaptive 0.9, 1 and 2 of the finer uniform mesh
            jobs = [("uniform0.3", 0.3, None, None, sd) for sd in (1, 2)] + \
                   [(t, hb, ht, rr, sd) for sd in (3, 4) for (t, hb, ht, rr) in
                    [("uniform0.4", 0.4, None, None), ("adapt_r0.9", 1.2, H_TARGET, 0.9)]]
        if os.environ.get("E5_SEEDS") == "all":   # 10 seeds of uniform 0.4 mm and adaptive 0.9, 3 of the other uniform sizes and r_ref 0.6-0.8
            jobs = [(f"uniform{h:g}", h, None, None, sd) for h in (1.2, 0.8, 0.55) for sd in range(3)] + \
                   [("uniform0.4", 0.4, None, None, sd) for sd in range(10)] + [("uniform0.3", 0.3, None, None, sd) for sd in range(3)] + \
                   [(f"adapt_r{r:g}", 1.2, H_TARGET, r, sd) for r in (0.6, 0.7, 0.8) for sd in range(3)] + [("adapt_r0.9", 1.2, H_TARGET, 0.9, sd) for sd in range(10)]
            jobs = [j for j in jobs if not (OUT / (f"e5_{j[0]}.json" if j[4] == 0 else f"e5_{j[0]}_s{j[4]}.json")).exists()]
            jobs.sort(key=lambda j: j[1] if j[2] is None else 9)   # longest (finest uniform) first
        if LATTICE:  # one deterministic mesh per rotation; uniform (longest) first
            jobs = [(t, hb, ht, rr, 0, rot) for t, hb, ht, rr in [("uniform0.4", 0.4, None, None), ("adapt_r0.9", 1.2, H_TARGET, 0.9)]
                    for rot in (0, 30, 60)]
            jobs = [j for j in jobs if not (OUT / f"e5_{j[0]}_r{j[5]}.json").exists()]
        with Pool(int(os.environ.get("E5_PROCS", "5"))) as p:
            for msg in p.imap_unordered(run, jobs):
                print(msg, flush=True)
    else:
        report()
