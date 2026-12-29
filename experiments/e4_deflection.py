"""E4: crack deflection against the Langer angle (free crack path), quasi-static Newton.

Single-edge-notch tension: 30 x 15 mm, load along x, slit from y = -7.5 to -3 at x = 15. Langer line at
angle phi from the load axis (fibres at phi +/- 41 deg). Damage allowed everywhere outside the grips.
Deflection = angle between the crack path (line fit through eroded-element centroids, material frame)
and the straight path (+y), positive toward +x. Controls: isotropic fibre term (kappa = 1/3) and
three jittered meshes at 45 deg (E4_SEEDS=all: in every case).
E4_ONSET=e2: check runs with E0/c0 of the E2 fit (results/e2_calibration.json, goh_Middle, selected
model) instead of ONSET_E3_E6; reads and writes results/e4_onset_check/.
E4_MESH=lattice: the same runs on uniform right-triangle grids (sim.mesh.lattice_points, spacing h) rotated by
0, 30 and 60 deg about the notch tip instead of the jittered meshes, fibre angles fixed; writes
results/e4_mesh_rotation/e4_<case>_r<rotation>.json.
Usage: python experiments/e4_deflection.py run | report
"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim.material import GOH_SKIN, fibre_dirs
from sim.mesh import sent
from sim.qs import QS, STRICT, may_stop, strict_dir
from sim.damage import Damage, DamageParams, ONSET_E3_E6 as CAL

RES = ROOT / "results"
G = 5.0
BETA = 1.0   # crack-band thickness factor; 1 = one projected element width
L, W, A0, XC = 30.0, 15.0, 4.5, 15.0
TIP_Y = -W / 2 + A0
STAG_CAP = 80
HOLD = os.environ.get("E4_HOLD", "1") != "0"   # hold the clamps while the staggered loop is at its cap
OUT = RES if HOLD else RES / "no_hold"         # E4_HOLD=0: comparison runs without holding
if os.environ.get("E4_ONSET") == "e2":
    _s = json.load(open(RES / "e2_calibration.json"))["goh_Middle"]
    CAL, OUT = {k: _s["fits"][_s["selected"]][k] for k in ("E0", "c0")}, OUT / "e4_onset_check"
LATTICE = os.environ.get("E4_MESH") == "lattice"
if LATTICE:
    OUT = OUT / "e4_mesh_rotation"
OUT = strict_dir(OUT)


def run(job):
    tag, phi_deg, iso, seed, h = job[:5]
    rot = job[5] if len(job) > 5 else None   # lattice rotation (deg); None = jittered mesh of this seed
    t0, cpu0 = time.time(), time.process_time()
    X, T = sent(L, W, A0, h=h, band=7.0, seed=seed, lattice=rot)
    p = dict(GOH_SKIN, kappa=1.0 / 3.0) if iso else GOH_SKIN
    A = fibre_dirs(np.deg2rad(phi_deg), p["gamma"], len(T))
    qs = QS(X, T, A, p)
    c = X[T].mean(1)
    zone = (c[:, 0] > 3.0) & (c[:, 0] < L - 3.0)
    dmg = Damage(X, T, A, p, DamageParams(E0=CAL["E0"], c0=CAL["c0"], Gf=G, band=BETA), zone=zone)
    left, right = X[:, 0] < 2.0, X[:, 0] > L - 2.0
    fixed = np.zeros((len(X), 2), bool); fixed[left | right] = True; fixed = fixed.ravel()
    x = X.copy(); u, rows, held = 0.0, [], 0
    while u < 0.8 * L:
        du = 0.15 if not rows or rows[-1]["n_dead"] == 0 else 0.05
        if HOLD and rows and rows[-1]["stag"] == STAG_CAP and held < 60:
            du, held = 0.0, held + 1   # do not advance the grips until damage has stopped changing
        else:
            held = 0
        x[~(left | right), 0] += du * (X[~(left | right), 0] - 2.0) / (L - 4.0)
        u += du; x[right, 0] = X[right, 0] + u
        for it in range(STAG_CAP):
            s_m, s_f, alive = dmg.factors()
            x, nit, ok = qs.solve(x, fixed, s_m, s_f, alive)
            d0 = dmg.d_f.copy(); n_er = dmg.update(qs.element_F(x), qs.area)
            if (n_er == 0 or not STRICT) and np.abs(dmg.d_f - d0).max() < 1e-3:
                break
        s_m, s_f, alive = dmg.factors()
        Fx = qs.internal_force(x, s_m, s_f, alive)[right, 0].sum()
        dead = ~dmg.alive
        ytip = float(c[dead, 1].max()) if dead.any() else TIP_Y
        rows.append(dict(u=u, F=Fx, n_dead=int(dead.sum()), ytip=ytip, D=dmg.dissipated, stag=it + 1))
        if len(rows) % 10 == 0:
            print(f"  [{tag}] u={u:.2f} F={Fx:.1f} ytip={ytip:.2f} dead={int(dead.sum())}", flush=True)
        if may_stop(it + 1 < STAG_CAP or held == 60 or not HOLD) and (ytip > W / 2 - 1.5 or (len(rows) > 5 and Fx < 0.05 * max(r["F"] for r in rows))):
            break
    out = dict(tag=tag, phi=phi_deg, iso=iso, seed=seed, rot=rot, h=h, n_elem=len(T), rows=rows, dead_xy=c[~dmg.alive].tolist(),
               modes=np.bincount(dmg.mode.ravel(), minlength=3).tolist(), E0=CAL["E0"], c0=CAL["c0"],
               modes_eroded=np.bincount(dmg.mode[~dmg.alive].ravel(), minlength=3).tolist(),
               oversized=np.bincount(dmg.mode[dmg.oversized], minlength=3).tolist(),   # per route, like modes
               onset_h=dmg.h[dmg.on_f].tolist(), onset_mode=dmg.mode[dmg.on_f].tolist(),
               wall=time.time() - t0, cpu=time.process_time() - cpu0)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / (f"e4_{tag}_s{seed}.json" if rot is None else f"e4_{tag}_r{rot}.json"), "w"))
    return f"{tag} s={seed} r={rot}: dead={int((~dmg.alive).sum())} steps={len(rows)}"


def deflection(dead_xy):
    P = np.array(dead_xy)
    if len(P) < 5:
        return np.nan, 0.0
    P = P[P[:, 1] > TIP_Y - 0.5]
    if len(P) < 5:
        return np.nan, 0.0
    # principal direction of the eroded set (total least squares), oriented toward +y
    Q = P - P.mean(0)
    w, V = np.linalg.eigh(Q.T @ Q)
    d = V[:, 1] * np.sign(V[1, 1] or 1.0)
    return float(np.degrees(np.arctan2(d[0], d[1]))), float(P[:, 1].max() - TIP_Y)


def local_orientation(dead_xy, radius=1.0):
    """Mean |angle| (deg) between the local crack direction and the straight path (+y): for every eroded
    centroid, principal direction of its neighbours within `radius` (mm). Captures zig-zag and branching
    that a single global fit averages out."""
    from scipy.spatial import cKDTree
    P = np.array(dead_xy)
    if len(P) < 5:
        return np.nan
    tree = cKDTree(P); ang = []
    for i, nb in enumerate(tree.query_ball_point(P, radius)):
        if len(nb) < 3:
            continue
        Q = P[nb] - P[nb].mean(0)
        w, V = np.linalg.eigh(Q.T @ Q)
        d = V[:, 1]
        ang.append(np.degrees(np.arccos(min(1.0, abs(d[1])))))
    return float(np.mean(ang)) if ang else np.nan


def report():
    import glob
    out = {}
    for p in sorted(q for q in glob.glob(str(OUT / "e4_*.json")) if "summary" not in q):
        r = json.load(open(p)); ang, length = deflection(r["dead_xy"]); loc = local_orientation(r["dead_xy"])
        out[Path(p).stem] = dict(phi=r["phi"], iso=r["iso"], seed=r["seed"], rot=r.get("rot"), deflection=ang, local=loc, length=length, modes=r["modes"])
        print(f"{Path(p).stem:22s} phi={r['phi']:5.1f} iso={r['iso']} rot={r.get('rot')} global={ang:6.1f} deg  local |angle|={loc:5.1f} deg  "
              f"length={length:.1f} mm  modes={r['modes']}")
    json.dump(out, open(OUT / "e4_summary.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        jobs = [(f"phi{p}", p, False, 0, 0.45) for p in (0, 30, 45, 60, 90)] + \
               [("iso", 0, True, 0, 0.45), ("phi45", 45, False, 1, 0.45), ("phi45", 45, False, 2, 0.45)]
        if LATTICE:  # extreme and least deflection angles plus the isotropic one first, then 30/60 deg
            jobs = [(t, p, t == "iso", 0, 0.45, r) for t, p in (("phi0", 0), ("phi90", 90), ("phi45", 45), ("iso", 0),
                    ("phi30", 30), ("phi60", 60)) for r in (0, 30, 60)]
            jobs = [j for j in jobs if not (OUT / f"e4_{j[0]}_r{j[5]}.json").exists()]   # resume
        elif os.environ.get("E4_SEEDS") == "all":  # the full set: three meshes per case
            jobs = [(f"phi{p}", p, False, s, 0.45) for s in (0, 1, 2) for p in (0, 30, 45, 60, 90)] + \
                   [("iso", 0, True, s, 0.45) for s in (0, 1, 2)]
            jobs = [j for j in jobs if not (OUT / f"e4_{j[0]}_s{j[3]}.json").exists()]   # resume
        elif os.environ.get("E4_SEEDS"):  # seeds 1 and 2 of the cases with one mesh in the default list
            jobs = [(f"phi{p}", p, False, s, 0.45) for s in (1, 2) for p in (0, 30, 60, 90)] + \
                   [("iso", 0, True, s, 0.45) for s in (1, 2)]
        with Pool(int(os.environ.get("E4_PROCS", "4"))) as p:
            for msg in p.imap_unordered(run, jobs):
                print(msg, flush=True)
    else:
        report()
