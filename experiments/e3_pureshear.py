"""E3: pure-shear tear test (Rivlin & Thomas), quasi-static Newton reference.

Wide strip, clamped along y = +/- h0/2 and pulled apart in y; notch along y = 0 from x = 0 to a.
Far from the tip the strip is in pure shear (lambda_x = 1), so the energy release rate is
G = W0(lambda) * h0, independent of crack length: the crack runs at the critical stretch lambda_c
with W0(lambda_c) h0 = G_input. The toughness actually realised by a fracture model is therefore
G_meas = W0(lambda_run) * h0, read from the stretch at which the crack runs: no reliance on the
damage-energy bookkeeping. Mesh objectivity = lambda_run independent of h.
Variants: cb (crack band), local (Es frozen at h_ref), naive (erode at onset), levine (erode when fibre
energy reaches G/(2h): energy-scaled brittle threshold, spring-mass-fracture style); cbr1 = cb with R1 (per-family
budget erosion, sim/damage.py).
Usage: python experiments/e3_pureshear.py run [variant ...] [h ...] | report
Env: E3_STAG_CAP (staggered-loop cap, default 80; other values write results/cap_study/*_cap<N>.json),
E3_SEED0=1 (seed 0 only), E3_G, E3_PROCS, E3_HOLD, E3_BETA. Each run JSON stores its wall and CPU time (s).
E3_MESH=lattice: the same runs on uniform right-triangle grids (sim.mesh.lattice_points, spacing h) rotated by 0, 30 and
60 deg about the notch tip (0 = one edge family along the crack line) instead of the jittered meshes; default variants
cb and naive; writes and reports results/e3_mesh_rotation/e3_ps_<variant>_h<h>_r<rotation>_G<G>.json.
E3_LAT_OFFSETS=1,2,3 (with E3_MESH=lattice): the grid shifted by offset k = lattice_offset(k) cell vectors relative to
the notch tip; writes results/e3_mesh_rotation/offsets/e3_ps_<variant>_h<h>_r<rotation>_o<k>_G<G>.json.
E3_SEEDS=3,4,...: jittered meshes of these seeds instead of 0, 1, 2; writes results/e3_extra_seeds/.
E3_ONSET=e2: E0/c0 of the E2 fit (results/e2_calibration.json, goh_Middle, selected model) instead of
ONSET_E3_E6, for this script and every script that takes E0/C0 from it; writes below results/e3_onset_fm/ (e3_xpbd.py:
xpbd/, e3_fem.py: fem/, e3_tracking.py: e3_tracking/; e4_tracking.py with E4_ONSET=e2: e4_tracking/).
"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim.material import GOH_SKIN, fibre_dirs, energy_parts
from sim.mesh import trouser
from sim.qs import QS, STRICT, may_stop, strict_dir
from sim.damage import Damage, DamageParams, psi_f_of_E, ONSET_E3_E6

RES = ROOT / "results"
E0, C0 = ONSET_E3_E6["E0"], ONSET_E3_E6["c0"]
ONSET_E2 = os.environ.get("E3_ONSET") == "e2"
if ONSET_E2:
    _s = json.load(open(RES / "e2_calibration.json"))["goh_Middle"]
    E0, C0 = _s["fits"][_s["selected"]]["E0"], _s["fits"][_s["selected"]]["c0"]
H_REF = 0.4
BETA = float(os.environ.get("E3_BETA", "1.0"))  # crack-band thickness factor for variants ending in 'b'
BAND = 1.0   # half-width of the damage band around the notch line
L, H0, A0 = 40.0, 5.0, 8.0
LANGER = np.pi / 2  # Langer line along the load (y): the calibrated 0-deg direction


def W0(lam, langer=LANGER):
    A = fibre_dirs(langer, GOH_SKIN["gamma"], 1)
    pm, pf, *_ = energy_parts(np.array([[[1.0, 0.0], [0.0, lam]]]), A, GOH_SKIN)
    return float(pm[0] + pf[0].sum())


STAG_CAP = int(os.environ.get("E3_STAG_CAP", "80"))
HOLD = os.environ.get("E3_HOLD", "1") != "0"   # hold the clamps while the staggered loop is at its cap
OUT = RES if HOLD else RES / "no_hold"         # E3_HOLD=0: comparison runs without holding
TAG = ""
if STAG_CAP != 80:   # iteration-cap convergence study
    OUT, TAG = OUT / "cap_study", f"_cap{STAG_CAP}"
if ONSET_E2:
    OUT = OUT / "e3_onset_fm"
LATTICE = os.environ.get("E3_MESH") == "lattice"
ROTS = (0, 30, 60)
OFFSETS = tuple(int(k) for k in os.environ.get("E3_LAT_OFFSETS", "").split(",") if k)
SEEDS = tuple(int(k) for k in os.environ.get("E3_SEEDS", "").split(",") if k)
if LATTICE:
    OUT = OUT / "e3_mesh_rotation" / ("offsets" if OFFSETS else "")
elif SEEDS:
    OUT = OUT / "e3_extra_seeds"
OUT = strict_dir(OUT)


def lattice_offset(k):
    """Offset k >= 1 of the lattice origin from the notch tip, in cell vectors (e1, e2) of sim.mesh.lattice_points:
    ((k - 1) % 3 + 0.5) / 3 along e1 (across the crack line at rotation 0; strata of a cell in turn) and a uniform
    random fraction along e2 (seeded by k). k = 0: no offset."""
    return (0.0, 0.0) if k == 0 else (((k - 1) % 3 + 0.5) / 3, float(np.random.default_rng(k).uniform()))


def lam_c(G, h0=H0):
    return brentq(lambda l: W0(l) * h0 - G, 1.0001, 2.5)


def run(job):
    variant, h, seed, G = job[:4]
    rot = job[4] if len(job) > 4 else None   # lattice rotation (deg); None = jittered mesh of this seed
    k = job[5] if len(job) > 5 else None     # lattice offset index (lattice_offset); None = no offset
    t_wall, t_cpu = time.perf_counter(), time.process_time()
    X, T = trouser(L, H0, A0, h=h, band=1.5, seed=seed, lattice=rot, lattice_offset=None if k is None else lattice_offset(k))
    m = len(T)
    A = fibre_dirs(LANGER, GOH_SKIN["gamma"], m)
    qs = QS(X, T, A, GOH_SKIN)
    c = X[T].mean(1)
    zone = (c[:, 0] > A0 - 1.0) & (c[:, 0] < L - 2.0) & (np.abs(c[:, 1]) < BAND)  # crack path confined (E4 tests free paths)
    e0s = None
    pd = DamageParams(E0=E0, c0=C0, Gf=G, instant=variant in ("naive", "levine"),
                      dd_max=0.1 if variant.endswith("dd") else 1.0,  # "cbdd": damage-rate cap
                      band=BETA if variant.endswith("b") else 1.0,     # "cbb"/"localb": band factor
                      budget=variant.endswith("r1"))                   # "cbr1": R1 per-family budget erosion
    if variant == "levine":
        hs = np.sqrt(2 * qs.area)
        e_cr = np.array([brentq(lambda e: psi_f_of_E(e, GOH_SKIN) - 0.5 * G / hh, 1e-6, 20.0) for hh in hs])
        e0s, pd.c0 = e_cr / E0, np.inf
    dmg = Damage(X, T, A, GOH_SKIN, pd, zone=zone, e0_scale=e0s)
    top, bot = X[:, 1] > H0 / 2 - 1e-9, X[:, 1] < -H0 / 2 + 1e-9
    fixed = np.zeros((len(X), 2), bool); fixed[top | bot] = True; fixed = fixed.ravel()
    x = X.copy()
    rows, lam, Wext, Fprev = [], 1.0, 0.0, 0.0
    lc = lam_c(G)
    held = 0   # consecutive steps at fixed clamps because the staggered loop hit its cap
    while lam < 1.6:
        dl = 0.01 if lam < lc - 0.12 else 0.002
        if HOLD and rows and rows[-1]["stag"] == STAG_CAP and held < 60:
            dl, held = 0.0, held + 1   # convergence check: do not advance the grips until damage has stopped changing
        else:
            held = 0
        x[:, 1] += dl * H0 * (X[:, 1] / H0) * (~(top | bot))   # affine predictor for free nodes
        lam += dl
        x[top, 1] = X[top, 1] * lam; x[bot, 1] = X[bot, 1] * lam
        for it in range(STAG_CAP):
            s_m, s_f, alive = dmg.factors()
            x, nit, ok = qs.solve(x, fixed, s_m, s_f, alive)
            on0 = dmg.on_f.copy(); d0 = dmg.d_f.copy()
            n_er = dmg.update(qs.element_F(x), qs.area)
            if variant.startswith("local"):
                new = dmg.on_f & ~on0
                if new.any():
                    ii = np.nonzero(new)
                    dmg.Es[ii] = np.maximum((0.5 * G / (pd.band * H_REF) - dmg.Y0[ii]) / dmg.s_on[ii], pd.es_min)
            if (n_er == 0 or not STRICT) and np.abs(dmg.d_f - d0).max() < 1e-3:
                break
        s_m, s_f, alive = dmg.factors()
        f = qs.internal_force(x, s_m, s_f, alive)
        Fy = f[top, 1].sum()
        Wext += 0.5 * (Fy + Fprev) * dl * H0; Fprev = Fy
        U = qs.energy_grad(x, s_m, s_f, alive)[0]
        dead = ~dmg.alive
        tip = float(c[dead, 0].max()) if dead.any() else A0
        rows.append(dict(lam=lam, F=Fy, Wext=Wext, U=U, D=dmg.dissipated, Er=dmg.eroded, tip=tip,
                         n_dead=int(dead.sum()), stag=it + 1))
        if len(rows) % 10 == 0:
            print(f"  [{variant} h={h} s={seed} G={G}] lam={lam:.3f} (lam_c={lc:.3f}) F={Fy:.2f} tip={tip:.1f} dead={int(dead.sum())}", flush=True)
        if tip > L - 6.0 and may_stop(it + 1 < STAG_CAP or held == 60 or not HOLD):
            break
    out = dict(variant=variant, h=h, seed=seed, G=G, m=m, lam_c=lc, rows=rows, band=pd.band,
               oversized=int(dmg.oversized.sum()), dead_xy=c[~dmg.alive].tolist(), stag_cap=STAG_CAP,
               wall=time.perf_counter() - t_wall, cpu=time.process_time() - t_cpu,
               area_dead=qs.area[~dmg.alive].tolist(), Df_dead=dmg.D_f[~dmg.alive].tolist(),
               g_dead=(dmg.Y0 + dmg.s_on * dmg.Es)[~dmg.alive].tolist(),
               off_alive_xy=c[dmg.alive & dmg.off_f.any(1)].tolist())
    if rot is not None:
        out["rot"] = rot
    if k is not None:
        out.update(offset_k=k, offset=lattice_offset(k))
    if ONSET_E2:
        out.update(E0=E0, c0=C0)
    out_dir = strict_dir(OUT)   # again here: other drivers point OUT at their own folder
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(out_dir / name(variant, h, seed, G, rot, k), "w"))
    return f"{variant} h={h} s={seed} r={rot} G={G}: m={m} steps={len(rows)}"


def name(variant, h, seed, G, rot=None, k=None):
    mesh = f"s{seed}" if rot is None else f"r{rot}" + ("" if k is None else f"_o{k}")
    return f"e3_ps_{variant}_h{h:g}_{mesh}_G{G:g}{TAG}.json"


def summarise(r):
    R = r["rows"]
    lam = np.array([q["lam"] for q in R]); tip = np.array([q["tip"] for q in R])
    D = np.array([q["D"] for q in R]); Er = np.array([q["Er"] for q in R])
    Wx = np.array([q["Wext"] for q in R]); U = np.array([q["U"] for q in R])
    run_ = (tip > A0 + 3) & (tip < L - 8)
    if run_.sum() == 0:
        return None
    lam_run = float(lam[np.argmax(tip > A0 + 3)])          # stretch when the crack is running
    G_meas = W0(lam_run) * H0
    span = tip[run_].max() - tip[run_].min()
    g_dmg = (D[run_].max() - D[run_].min()) / span if span > 1 else np.nan
    g_tot = ((D + Er)[run_].max() - (D + Er)[run_].min()) / span if span > 1 else np.nan
    # whole-run energy consumed per unit crack length (works for instant-erosion baselines too)
    g_end = (D[-1] + Er[-1]) / max(tip[-1] - A0, 1e-9)
    return dict(lam_run=lam_run, G_meas=G_meas, G_dmg=g_dmg, G_tot=g_tot, G_end=g_end, lam_c=r["lam_c"])


def report():
    import glob
    out = {}
    for p in sorted(q for q in glob.glob(str(OUT / "e3_ps_*.json")) if "summary" not in q):
        r = json.load(open(p)); s = summarise(r)
        key = Path(p).stem[6:]
        if s is None:
            print(key, "crack did not run"); continue
        s.update(variant=r["variant"], h=r["h"], seed=r["seed"], G=r["G"], m=r["m"], oversized=r["oversized"], rot=r.get("rot"))
        out[key] = s
        print(f"{key:24s} m={r['m']:6d} lam_run={s['lam_run']:.4f} (theory {s['lam_c']:.4f})  G_meas/G={s['G_meas']/r['G']:.3f}  "
              f"G_dmg/G={s['G_dmg']/r['G']:.3f}  G_tot/G={s['G_tot']/r['G']:.3f}  G_end/G={s['G_end']/r['G']:.3f}  oversized={r['oversized']}")
    json.dump(out, open(OUT / "e3_ps_summary.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        args = sys.argv[2:]
        variants = [a for a in args if not a[0].isdigit()] or ["cb", "local", "naive", "levine"]
        hs = [float(a) for a in args if a[0].isdigit()] or [0.6, 0.4, 0.2]
        seeds = (0,) if os.environ.get("E3_SEED0") else SEEDS or (0, 1, 2)
        Gj = float(os.environ.get("E3_G", "5"))
        jobs = [(v, h, s, Gj) for h in hs for v in variants for s in seeds
                if not (OUT / f"e3_ps_{v}_h{h:g}_s{s}_G{Gj:g}{TAG}.json").exists()]
        if LATTICE:  # one deterministic mesh per rotation and size; finest first (longest runs)
            variants = [a for a in args if not a[0].isdigit()] or ["cb", "naive"]
            jobs = [(v, h, 0, Gj, r) + ((k,) if OFFSETS else ()) for h in sorted(hs) for v in variants for r in ROTS
                    for k in OFFSETS or (None,) if not (OUT / name(v, h, 0, Gj, r, k)).exists()]
        with Pool(min(int(os.environ.get("E3_PROCS", "6")), max(len(jobs), 1))) as p:
            for msg in p.imap_unordered(run, jobs):
                print(msg, flush=True)
    else:
        report()
