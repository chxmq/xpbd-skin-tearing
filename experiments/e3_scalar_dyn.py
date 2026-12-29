"""E3s-dyn: the conventional isotropic crack band of experiments/e3_scalar.py in the two dynamic solvers of the E3 tear.

Material and damage are those of the quasi-static scalar runs (e3_scalar.py: incompressible neo-Hookean membrane,
sim.damage_scalar onset psi_on and linear softening with h projected on the crack normal, G = 5 N/mm, h_crit 0.808 mm),
through its Numba port sim.damage_nb.ScalarDamageNB (tests/test_damage_scalar_nb.py). Everything else is E3x / E3f
unchanged: XPBD verification mode (e3_xpbd.run) and explicit FEM at SF 0.1 (e3_fem.run), meshes and seeds, clamps,
cosine-eased pull to 1.35 over 0.02 s, stop rule, metrics (e3_xpbd.metrics) and traced output.
Usage: python experiments/e3_scalar_dyn.py jobs                -> "solver h seed" lines of the missing runs, longest first
       python experiments/e3_scalar_dyn.py one solver h seed   -> results/e3_scalar_dyn/<solver>/ (never overwrites)
       python experiments/e3_scalar_dyn.py pool N [seeds]      -> every missing job, N processes, longest first
       python experiments/e3_scalar_dyn.py report              -> results/e3_scalar_dyn/summary.json
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import functools  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import e3_fem as E3F  # noqa: E402
from experiments import e3_rivlin_thomas as RT  # noqa: E402
from experiments import e3_scalar as S  # noqa: E402  (asserts E3_ONSET, E3_STAG_CAP, E3_HOLD unset)
from experiments import e3_xpbd as X3  # noqa: E402
from sim.damage_nb import ScalarDamageNB  # noqa: E402

OUT = ROOT / "results" / "e3_scalar_dyn"
HS = [0.6, 0.4, 0.28, 0.2, 0.17, 0.14, 0.12, 0.1]     # mm
SEEDS = range(6)
SOLVERS = ("fem", "xpbd")


def use_scalar():
    """Point e3_xpbd and e3_fem at the neo-Hookean material and the scalar damage model."""
    X3.GOH_SKIN = S.NH
    X3.DamageNB = functools.partial(ScalarDamageNB, psi_on=S.PSI_ON)
    E3F.P = S.NH


def out_path(solver, h, seed):
    return OUT / solver / f"{'e3x' if solver == 'xpbd' else 'e3f'}_cb_h{h:g}_s{seed}_G{S.G:g}.json"


def one(solver, h, seed, ckpt_dir=None):
    """ckpt_dir: explicit FEM only, checkpoint/resume through <ckpt_dir>/<run>.pkl (e3_fem.run ckpt)."""
    p = out_path(solver, h, seed)
    if p.exists():
        return f"{p.name}: exists, not rerun"
    use_scalar()
    if solver == "xpbd":
        X3.OUT = p.parent
        X3.run(("cb", h, seed, S.G), trace=True)
    else:
        ck = None if ckpt_dir is None else Path(ckpt_dir) / p.with_suffix(".pkl").name
        E3F.run("cb", h, seed, S.G, out_dir=p.parent, trace=True, ckpt=ck)
    r = json.loads(p.read_text())
    r.update(model="scalar", mu=S.MU, psi_on=S.PSI_ON, h_crit=S.H_CRIT, solver=solver,
             host=dict(machine=platform.machine(), python=platform.python_version(), numba=__import__("numba").__version__))
    p.write_text(json.dumps(r))
    return f"{p.parent.name}/{p.name}: rows {len(r['rows'])} tip {r['rows'][-1]['tip']:.1f} wall {r['wall']:.0f}s"


def jobs(seeds=SEEDS):
    """Missing runs, longest first (explicit FEM costs about six XPBD runs; both scale about as h^-3)."""
    js = [(s, h, sd) for s in SOLVERS for h in HS for sd in seeds if not out_path(s, h, sd).exists()]
    return sorted(js, key=lambda j: -(1.0 if j[0] == "fem" else 0.17) * j[1] ** -3)


def _one(j):
    return one(*j)


def boot_spread(per_size, rng, n=10_000):
    """Percentile 95 % CI of S = 100 (max - min) / mean of the per-size means, seeds resampled within each size."""
    out = np.empty(n)
    for b in range(n):
        mu = [rng.choice(v, len(v)).mean() for v in per_size.values()]
        out[b] = 100 * (max(mu) - min(mu)) / np.mean(mu)
    return np.percentile(out, [2.5, 97.5]).tolist()


def spread(means):
    return 100 * (max(means) - min(means)) / np.mean(means)


def report():
    from scipy.stats import kruskal
    nh_rt = lambda lam: RT.H * RT.W_ps(lam, p=S.NH)  # noqa: E731
    rng = np.random.default_rng(20261221)
    res = dict(mu=S.MU, psi_on=S.PSI_ON, h_crit=S.H_CRIT, runs={}, solvers={})
    for solver in SOLVERS:
        per = {}
        for h in HS:
            for sd in SEEDS:
                p = out_path(solver, h, sd)
                if not p.exists():
                    continue
                r = json.loads(p.read_text())
                s = X3.metrics(r)
                RT.G_rt, goh_rt = nh_rt, RT.G_rt
                try:
                    a = RT.analyse(r)
                finally:
                    RT.G_rt = goh_rt
                q = dict(h=h, seed=sd, valid=bool(np.isfinite(s.get("G_end", np.nan))),
                         Gc_G=s.get("G_end", np.nan) / S.G, band_el=s["band_mm"] / h,
                         GRT_G=a["G_RT"] / S.G if a.get("G_RT") else None, R_win_G=a["R_win"] / S.G if "R_win" in a else None,
                         resid=s.get("budget_resid"), oversized=r["oversized"], inverted=r["inverted"], wall=r["wall"])
                res["runs"][f"{solver}/{p.name}"] = q
                if q["valid"]:
                    per.setdefault(h, []).append(q["Gc_G"])
        per = {h: np.array(v) for h, v in per.items()}
        if len(per) < 2:
            continue
        means = {h: float(v.mean()) for h, v in per.items()}
        res["solvers"][solver] = dict(
            per_size={str(h): dict(mean=means[h], sd=float(per[h].std(ddof=1)) if len(per[h]) > 1 else 0.0,
                                   n=len(per[h])) for h in per},
            S_all=spread(list(means.values())), S_all_ci=boot_spread(per, rng),
            S_loo={str(h): spread([m for k, m in means.items() if k != h]) for h in means},
            kw_p=float(kruskal(*per.values()).pvalue) if all(len(v) > 1 for v in per.values()) else None,
            n_invalid=sum(1 for k, q in res["runs"].items() if k.startswith(solver) and not q["valid"]))
    if len(res["solvers"]) == 2:
        f, x = (res["solvers"][s]["per_size"] for s in SOLVERS)
        res["gap_fem_vs_xpbd_pct"] = {h: 100 * (f[h]["mean"] / x[h]["mean"] - 1) for h in f if h in x}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    L = ["# E3s-dyn", "",
         "Booked energy G_c/G = G_end/G per size (mean, sample SD, n); S = 100 (max - min) / mean of the per-size means.", ""]
    for solver, v in res["solvers"].items():
        L += [f"## {solver}", "", "| h | " + " | ".join(v["per_size"]) + " |", "|---|" + "---|" * len(v["per_size"]),
              "| G_c/G | " + " | ".join(f"{q['mean']:.3f} +- {q['sd']:.3f} ({q['n']})" for q in v["per_size"].values()) + " |",
              "", f"S_all {v['S_all']:.1f} % (95 % CI {v['S_all_ci'][0]:.1f} to {v['S_all_ci'][1]:.1f}); "
              f"leave-one-size-out {min(v['S_loo'].values()):.1f} to {max(v['S_loo'].values()):.1f} %; "
              f"Kruskal-Wallis p {v['kw_p']}; invalid runs {v['n_invalid']}", ""]
    if "gap_fem_vs_xpbd_pct" in res:
        L += ["FEM / XPBD - 1 per size (%): " + ", ".join(f"{h}: {g:+.1f}" for h, g in res["gap_fem_vs_xpbd_pct"].items())]
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "jobs":
        print("\n".join(f"{s} {h:g} {sd}" for s, h, sd in jobs()))
    elif sys.argv[1] == "one":
        print(one(sys.argv[2], float(sys.argv[3]), int(sys.argv[4])), flush=True)
    elif sys.argv[1] == "pool":
        js = jobs([int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else SEEDS)
        with Pool(int(sys.argv[2]), maxtasksperchild=1) as pool:
            for msg in pool.imap_unordered(_one, js):
                print(msg, flush=True)
    else:
        report()
