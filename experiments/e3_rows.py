"""Where the node rows of the tear strip lie relative to the notch line (scalar crack band, XPBD and explicit FEM, running crack).

The strip meshes lay their node rows from one clamped edge, so the distance of the nearest row from the notch line changes with
the element size. Here the rows are placed on purpose (sim.mesh.strip, option rows): "node", a node row on the notch line, or
"element", the line halfway between two rows. Everything else is experiments/e3_scalar_dyn.py unchanged (XPBD in verification
mode at three sizes and explicit FEM at two, neo-Hookean membrane, G = 5 N/mm, mesh seeds 0-5).
Usage: python experiments/e3_rows.py pool N <xpbd|fem> [h ...]   -> results/e3_rows/<rows>/ (never overwrites)
       python experiments/e3_rows.py report           -> results/e3_rows/summary.json
"""
import functools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.e3_scalar_dyn import E3F, HS as SIZES, ROOT, RT, S, SEEDS, X3, boot_spread, spread, use_scalar  # noqa: E402  (one thread each)
from sim.mesh import trouser  # noqa: E402

OUT = ROOT / "results" / "e3_rows"
HS = dict(xpbd=(0.6, 0.4, 0.28), fem=(0.6, 0.4))
ROWS = ("element", "node")
X_BAND = (11.0, 32.0)   # crack advance over which the eroded area is counted, as in experiments/e3_ablation.py


def path(solver, rows, h, seed):
    """rows "stored": the runs of e3_scalar_dyn.py, whose rows are laid from the clamped edge."""
    base = ROOT / "results" / "e3_scalar_dyn" / solver if rows == "stored" else OUT / rows
    return base / f"{'e3x' if solver == 'xpbd' else 'e3f'}_cb_h{h:g}_s{seed}_G{S.G:g}.json"


def one(job):
    solver, rows, h, seed = job
    p = path(solver, rows, h, seed)
    if p.exists():
        return f"{rows}/{p.name}: exists, not rerun"
    use_scalar()
    X3.trouser, X3.OUT = functools.partial(trouser, rows=rows), p.parent   # explicit FEM takes its meshes from e3_xpbd.setup too
    p.parent.mkdir(parents=True, exist_ok=True)
    if solver == "xpbd":
        X3.run(("cb", h, seed, S.G), trace=True)
    else:
        E3F.run("cb", h, seed, S.G, out_dir=p.parent, trace=True)
    r = json.loads(p.read_text())
    r.update(model="scalar", mu=S.MU, psi_on=S.PSI_ON, h_crit=S.H_CRIT, solver=solver, rows_at=rows)
    p.write_text(json.dumps(r))
    return f"{rows}/{p.name}: tip {r['rows'][-1]['tip']:.1f} wall {r['wall']:.0f} s"


def nearest_row(X, h):
    """Distance of the nearest row of nodes from the notch line over h, from the mean height of the rows ahead of the tip."""
    y = np.sort(X[(X[:, 0] > 12.0) & (X[:, 0] < 38.0) & (np.abs(X[:, 1]) < 1.2), 1])
    return min(abs(r.mean()) for r in np.split(y, np.where(np.diff(y) > 0.35 * h)[0] + 1)) / h


def measures(r):
    """Booked energy and its part in surviving elements, distance of the crack from the notch line, energy available, eroded band,
    unbooked share, largest clamp force."""
    s = X3.metrics(r)
    goh, RT.G_rt = RT.G_rt, lambda lam: RT.H * RT.W_ps(lam, p=S.NH)
    try:
        a = RT.analyse(r)
    finally:
        RT.G_rt = goh
    x, area = np.array(r["dead_xy"])[:, 0], np.array(r["area_dead"])
    band = float(area[(x > X_BAND[0]) & (x < X_BAND[1])].sum() / (X_BAND[1] - X_BAND[0]) / r["h"])
    gone = float((area * np.array(r["Df_dead"]).reshape(len(area), -1)[:, 0]).sum())      # dissipated in elements that eroded
    side = (r["rows"][-1]["D"] - gone) / (r["rows"][-1]["tip"] - X3.PS.A0) / S.G            # and in elements that did not
    return dict(G_book=s["G_end"] / S.G, side=side, offset=abs(float(np.mean(np.array(r["dead_xy"])[:, 1]))) / r["h"], G_RT=a["G_RT"] / S.G, band=band, unbooked=100 * s["budget_resid"],
                F_max=max(q["F"] for q in r["rows"]), inverted=r["inverted"], oversized=r["oversized"])


def report():
    rng, res, L = np.random.default_rng(20261225), {}, ["# Position of the node rows", ""]
    res["stored_distance"] = {f"{h:g}": float(np.mean([nearest_row(trouser(X3.PS.L, X3.PS.H0, X3.PS.A0, h=h, band=1.5, seed=k)[0], h) for k in SEEDS]))
                              for h in SIZES}
    L += ["Nearest row of nodes to the notch line in the stored meshes, in element sizes (mean over the mesh seeds): "
          + ", ".join(f"{v:.2f} ({h} mm)" for h, v in res["stored_distance"].items()), ""]
    for solver, hs in HS.items():
        out = res[solver] = {}
        for name in ("stored",) + ROWS:
            d = out[name] = {}
            for h in hs:
                q = [measures(json.loads(path(solver, name, h, k).read_text())) for k in SEEDS]
                d[f"{h:g}"] = {k: dict(mean=float(np.mean([a[k] for a in q])), sd=float(np.std([a[k] for a in q], ddof=1)),
                                       values=[float(a[k]) for a in q]) for k in q[0]}
            L += [f"## {solver}, {name}", "", "| h | G_book/G | in surviving elements | G_RT/G | band / h | unbooked (%) | largest force |", "|---|---|---|---|---|---|---|"]
            L += [f"| {h} | " + " | ".join(f"{v[k]['mean']:.3f} +- {v[k]['sd']:.3f}" for k in ("G_book", "side", "G_RT", "band", "unbooked", "F_max")) + " |" for h, v in d.items()]
            per = {h: np.array(v["G_book"]["values"]) for h, v in d.items()}
            d["spread"] = dict(S=spread([v.mean() for v in per.values()]), ci=boot_spread(per, rng))
            L += ["", f"spread of G_book over the sizes {d['spread']['S']:.1f} % (95 % CI {d['spread']['ci'][0]:.1f} to {d['spread']['ci'][1]:.1f})", ""]
        out["node_over_element_pct"] = {}
        for h in (f"{v:g}" for v in hs):
            a, b = (np.array(out[k][h]["G_book"]["values"]) for k in ("node", "element"))
            boot = [100 * (rng.choice(a, 6).mean() / rng.choice(b, 6).mean() - 1) for _ in range(10_000)]
            c = out["node_over_element_pct"][h] = dict(mean=100 * (a.mean() / b.mean() - 1), ci=np.percentile(boot, [2.5, 97.5]).tolist())
            L += [f"{solver}, h = {h} mm: booked energy with a node row on the line over that with an element row on it {c['mean']:+.1f} % (95 % CI {c['ci'][0]:+.1f} to {c['ci'][1]:+.1f})", ""]
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "pool":
        solver = sys.argv[3]
        hs = [float(v) for v in sys.argv[4:]] or HS[solver]
        with Pool(int(sys.argv[2]), maxtasksperchild=1) as pool:
            for msg in pool.imap_unordered(one, [(solver, rows, h, k) for h in hs for k in SEEDS for rows in ROWS]):
                print(msg, flush=True)
    else:
        report()
