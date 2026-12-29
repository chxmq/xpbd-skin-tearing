"""E3abl: the running crack with the modelling choices of the fibre crack band changed one at a time, and with a crack band
of one damage variable on the whole energy.

The running-crack test of e3_xpbd.py (XPBD, verification mode) and e3_fem.py (explicit FEM, SF 0.1), unchanged except for
the damage model (arms below) and, for the zone runs, the half-width of the zone in which damage is allowed.
Arms: `fiber` the fibre crack band (as stored in results/e3x_cb_*); `one` one damage variable on the whole energy of the
same GOH membrane (sim.damage_nb.ScalarDamageNB, onset psi_on and h_crit of e3_scalar.py); `scalar` that model on the
isotropic membrane of e3_scalar.py (as stored in results/e3_scalar_dyn/); `iso_fibers` the fibre crack band at dispersion 1/3, where
both families are always equally stretched.
The two crack bands differ in six choices. Each is changed alone, in both directions:
  choice                      fibre crack band -> changed       one-variable crack band -> changed back
  onset                       rupture_only (no I1 route)        one_onset   (the two fibre routes)
  softening                   linear                            one_exp     (exponential; removal by the 5 % rule)
  price of a lone family      share        (its share of G)     one_share   (G/2 for a lone taut family)
  damage variables            whole        (one, price G)       families    (one per family, G/2 each)
  matrix                      matrix       (damaged)            one_matrix  (undamaged until removal)
  removal                     full_price   (every started       one_early   (stored energy below 5 %)
                              family has spent its budget)
Others: shared_d (both families take the larger of their two damage values), shared_d_share, shared_d_matrix, families_early,
one_onset_share (one variable with the onset routes of the fibre crack band and G/2 for a lone taut family). The two choices
onset and damage variables together: whole_rupture (fibre crack band), families_onset (one-variable crack band). `full_price` is option R1 of experiments/e3_remedies.py.
Usage: python experiments/e3_ablation.py one <arm> <xpbd|fem|qs> <h> <seed> [half-width of the damage zone, mm]
         -> results/e3_ablation/<arm>[_b<half-width>]/<e3x|e3f|e3q>_cb_h<h>_s<seed>_G5.json (never overwrites)
       python experiments/e3_ablation.py report -> results/e3_ablation/summary.json
Env: ABL_GPU=1 (runs on the GPU); ABL_CKPT=<existing folder> (explicit FEM on the CPU saves its state there and resumes from it).
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import functools  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import e3_fem as E3F  # noqa: E402
from experiments import e3_scalar as S  # noqa: E402  (asserts E3_ONSET, E3_STAG_CAP, E3_HOLD unset)
from experiments import e3_xpbd as X3  # noqa: E402
from sim import damage_nb as D  # noqa: E402
from sim.material import GOH_SKIN  # noqa: E402

OUT = ROOT / "results" / "e3_ablation"
V1 = D.ONE_VARIABLE
VARIANT = dict(whole=D.WHOLE, whole_rupture=D.WHOLE, families_onset=V1 & ~D.WHOLE & ~D.ENERGY, one_onset_share=V1 & ~D.ENERGY | D.SHARE, share=D.SHARE, shared_d=D.ONE_D, matrix=D.MATRIX, linear=D.LINEAR, shared_d_share=D.ONE_D | D.SHARE,
               shared_d_matrix=D.ONE_D | D.MATRIX, families=V1 & ~D.WHOLE, families_early=V1 & ~D.WHOLE & ~D.FULL,
               one_onset=V1 & ~D.ENERGY, one_exp=V1 & ~D.LINEAR & ~D.FULL, one_share=V1 | D.SHARE, one_matrix=V1 & ~D.MATRIX,
               one_early=V1 & ~D.FULL)
ARMS = ("fiber", "one", "scalar", "iso_fibers", "rupture_only", "full_price", *VARIANT)
REMOVAL = ("full_price", "one_early", "families_early", "whole", "whole_rupture", "one_onset", "one_onset_share", "families_onset")   # their removal rule can leave wide damage: classified on the damaged width too
LAM_ISO = 1.75     # iso_fibers: away from the notch its fibres reach the onset at a clamp stretch of 1.54 to 1.64, so the pull ends later


def use(arm):
    """Point e3_xpbd and e3_fem at the membrane and damage model of an arm."""
    p = S.NH if arm == "scalar" else dict(GOH_SKIN, kappa=1.0 / 3.0) if arm == "iso_fibers" else GOH_SKIN
    X3.GOH_SKIN = E3F.P = p
    X3.DamageNB = functools.partial(D.ScalarDamageNB, psi_on=S.PSI_ON) if arm in ("one", "scalar") else \
        functools.partial(D.DamageNB, variant=VARIANT.get(arm, 0), psi_on=S.PSI_ON)


def out_path(arm, solver, h, seed, zone=1.0):
    return OUT / (arm if zone == 1.0 else f"{arm}_b{zone:g}") / f"{dict(xpbd='e3x', fem='e3f', qs='e3q')[solver]}_cb_h{h:g}_s{seed}_G{S.G:g}.json"


def quasi_static(p, h, seed):
    """The one-variable crack band on the skin-like membrane in the quasi-static solver (e3_pureshear.run, as experiments/e3_scalar.py)."""
    from sim.damage_scalar import ScalarDamage
    X3.PS.OUT, X3.PS.Damage = p.parent, functools.partial(ScalarDamage, psi_on=S.PSI_ON)
    X3.PS.run(("one", h, seed, S.G))
    (p.parent / X3.PS.name("one", h, seed, S.G)).rename(p)
    return f"{p.parent.name}/{p.name}"


def one(arm, solver, h, seed, zone=1.0, ckpt_dir=None):
    assert arm in ARMS and solver in ("xpbd", "fem", "qs") and not (solver == "fem" and arm == "full_price")
    p = out_path(arm, solver, h, seed, zone)
    if p.exists():
        return f"{p.parent.name}/{p.name}: exists, not rerun"
    if solver == "qs":
        assert arm == "one" and zone == 1.0
        return quasi_static(p, h, seed)
    use(arm)
    X3.PS.BAND = zone
    kw = dict(lam_end=LAM_ISO) if arm == "iso_fibers" else {}
    if arm in ("rupture_only", "whole_rupture"):
        X3.PS.C0 = np.inf
    if arm == "full_price":
        kw["pd_kw"] = dict(budget=True)
    gpu = os.environ.get("ABL_GPU") == "1"         # CUDA device: sim/xpbd_gpu.py (sweeps color by color), sim/fem_gpu.py
    if gpu:
        from sim import fem_gpu, xpbd_gpu
        xpbd_gpu.attach(X3)
        fem_gpu.attach(E3F.fem)
    if solver == "xpbd":
        X3.OUT = p.parent
        X3.run(("cb", h, seed, S.G), trace=True, **kw)
    else:
        ck = None if ckpt_dir is None or gpu else Path(ckpt_dir) / f"{p.parent.name}_{p.stem}.pkl"
        E3F.run("cb", h, seed, S.G, out_dir=p.parent, trace=True, ckpt=ck, **kw)
    r = json.loads(p.read_text())
    r.update(arm=arm, zone=zone, solver=solver, psi_on=S.PSI_ON, gpu=gpu,
             host=dict(machine=platform.machine(), python=platform.python_version(), numba=__import__("numba").__version__))
    p.write_text(json.dumps(r))
    return f"{p.parent.name}/{p.name}: rows {len(r['rows'])} tip {r['rows'][-1]['tip']:.1f} wall {r['wall']:.0f}s"


ZONES = (0.5, 1.0, 1.5)
HS_A = (0.6, 0.4, 0.28, 0.2, 0.14)             # sizes of the ablation, mesh seeds 0-2
PAIRS = dict(onset=("rupture_only", "one_onset"), softening=("linear", "one_exp"), price=("share", "one_share"), variables=("whole", "families"),
             matrix=("matrix", "one_matrix"), removal=("full_price", "one_early"), variables_and_onset=("whole_rupture", "families_onset"))


def path_of(c, zone):
    """Path of the crack: does it leave the notch line by more than half the half-width of the zone, does it branch there
    (eroded elements near both limits within 3 mm), and over which share of the advance it runs near a limit. c: centroids of the eroded elements."""
    x, y = c[:, 0], c[:, 1] / zone
    far = (np.abs(y) > 0.5) & (x > X3.PS.A0)
    if not far.any():
        return dict(leave=None, branched=False, near=0.0)
    x0 = float(x[far].min())
    w = y[(x > x0 - 0.5) & (x < x0 + 3.0)]
    near = [any(np.abs(y[(x >= b) & (x < b + 0.5)]) > 0.6) for b in np.arange(11.0, 32.0, 0.5)]
    return dict(leave=x0, branched=bool((w > 0.6).any() and (w < -0.6).any()), near=float(np.mean(near)))


def measure(p, arm):
    """Metrics of one stored run: band thickness in element widths, booked energy over G and where it was booked, far-field energy."""
    from experiments import e3_rivlin_thomas as RT
    r = json.loads(Path(p).read_text())
    s, q, goh = X3.metrics(r), r["rows"][-1], RT.G_rt
    a, D = np.array(r["area_dead"]), np.array(r["Df_dead"]).reshape(len(r["area_dead"]), -1)
    mat = S.NH if arm == "scalar" else dict(GOH_SKIN, kappa=1.0 / 3.0) if arm == "iso_fibers" else GOH_SKIN
    RT.G_rt = lambda lam: RT.H * RT.W_ps(lam, p=mat)
    try:
        g = RT.analyse(r).get("G_RT")
    finally:
        RT.G_rt = goh
    adv = (q["tip"] - X3.PS.A0) * S.G
    c, da = (np.array(r[k]).reshape(-1, 2) for k in ("dead_xy", "damaged_alive_xy"))
    y, run = np.abs(c[:, 1]), lambda c: ((c[:, 0] > 11) & (c[:, 0] < 32)).sum()  # noqa: E731  (the crack advance of X3.metrics)
    return dict(h=r["h"], seed=r["seed"], valid=bool(np.isfinite(s.get("G_end", np.nan))), Gbook=s.get("G_end", np.nan) / S.G, band=s["band_mm"] / r["h"], damaged=s["band_mm"] / r["h"] * (1 + run(da) / max(run(c), 1)),
                survivors=(q["D"] - float(np.nansum(a[:, None] * D))) / adv, residue=q["Er"] / adv, GRT=g / S.G if g else None,
                y_mean=float(y.mean()), y_max=float(y.max()), resid=s.get("budget_resid"), oversized=r["oversized"], inverted=r["inverted"],
                gpu=r.get("gpu", False), machine=r.get("host", {}).get("machine"), **path_of(c, r.get("zone", 1.0)))


def summarise(runs, rng):
    """Size means, spread S over the sizes with bootstrap CI and without each size, Kruskal-Wallis p, localization."""
    from scipy.stats import kruskal

    from experiments.e3_scalar_dyn import boot_spread, spread
    ok = [q for q in runs if q["valid"]]
    per = {h: [q for q in ok if q["h"] == h] for h in sorted({q["h"] for q in ok})}
    G = {h: np.array([q["Gbook"] for q in v]) for h, v in per.items()}
    m, b = {h: float(v.mean()) for h, v in G.items()}, {h: float(np.mean([q["band"] for q in v])) for h, v in per.items()}
    row = lambda k: {h: float(np.mean([q[k] for q in v if q[k] is not None] or [np.nan])) for h, v in per.items()}  # noqa: E731
    multi = len(m) > 1
    return dict(n={h: len(v) for h, v in per.items()}, n_invalid=len(runs) - len(ok), Gbook=m, Gbook_sd={h: float(v.std(ddof=1)) if len(v) > 1 else 0.0 for h, v in G.items()},
                band=b, damaged=row("damaged"), per_row={h: m[h] / b[h] for h in m}, survivors=row("survivors"), residue=row("residue"), GRT=row("GRT"), y_mean=row("y_mean"),
                S=spread(list(m.values())) if multi else None, S_ci=boot_spread(G, rng) if multi and min(map(len, G.values())) > 1 else None,
                S_loo={h: spread([v for k, v in m.items() if k != h]) for h in m} if len(m) > 2 else None,
                kw_p=float(kruskal(*G.values()).pvalue) if multi and min(map(len, G.values())) > 1 else None,
                localization="localized" if max(b.values()) <= 1.5 else "spread" if sum(v >= 2 for v in b.values()) >= 3 else "partly",
                inverted=sum(q["inverted"] for q in runs), oversized=sum(q["oversized"] for q in runs))


def compare(res):
    """choices: localization of each pair of arms (one choice, both directions). one_variable: one damage variable on the skin-like
    membrane, spread and gap between the solvers, rows, booked energy over G. zone: change with the half-width of the zone."""
    from experiments.e3_scalar_dyn import spread
    get = lambda arm, solver="xpbd", zone="1": res.get(f"{arm}|{solver}|{zone}")  # noqa: E731
    cls = lambda arm: (q.get("localization_ref", q["localization"]) if (q := get(arm)) and set(q["Gbook"]) == set(HS_A) and min(q["n"].values()) == 3 else "incomplete")  # noqa: E731
    out = dict(choices={}, one_variable={}, zone={})
    for choice, (a, b) in PAIRS.items():
        ca, cb = cls(a), cls(b)
        out["choices"][choice] = {a: ca, b: cb, "effect": "incomplete" if "incomplete" in (ca, cb) else "both" if (ca == "localized") and (cb != "localized")
                            else "repairs" if ca == "localized" else "breaks" if cb != "localized" else "neither"}
    f, x = get("one", "fem"), get("one")
    if f and x and set(f["Gbook"]) == set(x["Gbook"]):
        gap = {h: 100 * abs(f["Gbook"][h] / x["Gbook"][h] - 1) for h in x["Gbook"]}
        out["one_variable"] = dict(fem_below_10=bool(f["S"] < 10), xpbd_below_10=bool(x["S"] < 10), gap_below_10=bool(max(gap.values()) <= 10),
                                   localized=f["localization"] == x["localization"] == "localized",
                                   G_within_15=bool(all(abs(v - 1) <= 0.15 for q in (f, x) for v in q["Gbook"].values())),
                                   gap=gap, runs=[sum(q["n"].values()) for q in (f, x)])
    for arm in ("fiber", "one", "scalar"):
        q = {z: get(arm, zone=f"{z:g}") for z in ZONES}
        if all(q.values()):
            hs = set.intersection(*(set(v["Gbook"]) for v in q.values()))
            seeds = {h: set.intersection(*({r["seed"] for r in v["runs"] if r["h"] == h} for v in q.values())) for h in hs}
            m = {z: {h: [float(np.mean([r[k] for r in v["runs"] if r["h"] == h and r["seed"] in seeds[h]])) for k in ("Gbook", "band", "damaged")] for h in hs} for z, v in q.items()}
            ch = {h: spread([m[z][h][0] for z in ZONES]) for h in hs}
            out["zone"][arm] = dict(below_10=bool(max(ch.values()) < 10), change=ch, n={h: len(s) for h, s in seeds.items()}, means=m)
    return out


def report():
    """results/e3_ablation/summary.json: every arm, solver and zone width found there, and compare()."""
    from concurrent.futures import ProcessPoolExecutor
    rng, res, jobs = np.random.default_rng(20261224), {}, {}
    for d in sorted(q for q in OUT.iterdir() if q.is_dir()):
        arm, _, zone = d.name.partition("_b") if d.name.partition("_b")[2].replace(".", "").isdigit() else (d.name, "", "")
        for solver, tag in (("xpbd", "e3x"), ("fem", "e3f")):
            if files := sorted(d.glob(f"{tag}_cb_h*_s*_G{S.G:g}.json")):
                jobs[f"{arm}|{solver}|{zone or '1'}"] = files, arm
    ex = ROOT / "results" / "e3x_extra"          # stored runs of the fibre crack band, seeds 0-2
    jobs["fiber_stored|xpbd|1"] = [ex / "platform" / f"e3x_cb_h{h:g}_s{s}_G{S.G:g}.json" for h in HS_A for s in range(3)], "fiber"
    with ProcessPoolExecutor(6) as pool:
        for k, (files, arm) in jobs.items():
            jobs[k] = [pool.submit(measure, f, arm) for f in files]
        for k, fut in jobs.items():
            runs = [f.result() for f in fut]
            res[k] = dict(summarise(runs, rng), runs=runs)
    for k, v in res.items():   # damaged width, against the one-variable crack band and against 2
        arm, solver, zone = k.split("|")
        ref = res.get(f"one|{solver}|{zone}", dict(damaged={}))["damaged"]
        v["damaged_max"] = max(v["damaged"].values())
        v["narrow"] = all(b <= max(2.0, ref[h]) for h, b in v["damaged"].items()) if set(v["damaged"]) <= set(ref) else None
        if arm in REMOVAL:
            v["localization_2"] = v["localization"] if v["damaged_max"] <= 2 or v["localization"] != "localized" else "wide damage"
            v["localization_ref"] = v["localization"] if v["narrow"] or v["localization"] != "localized" else "wide damage" if v["narrow"] is False else "open"
    cmp = compare(res)
    (OUT / "summary.json").write_text(json.dumps(dict(arms=res, comparison=cmp), indent=1))
    L = ["# E3abl", "", "Size means: eroded band / damaged width (eroded, or alive with d > 0.1), both in element widths / booked energy over G (runs).", ""]
    hs = sorted({h for v in res.values() for h in v["Gbook"]}, reverse=True)
    L += ["| arm, solver, half-width of the zone (mm) | " + " | ".join(f"{h:g} mm" for h in hs) + " | S (%) [95 % CI] | localization |", "|" + "---|" * (len(hs) + 3)]
    for k, v in res.items():
        cell = [f"{v['band'][h]:.2f} / {v['damaged'][h]:.1f} / {v['Gbook'][h]:.2f} ({v['n'][h]})" if h in v["Gbook"] else "" for h in hs]
        ci = f" [{v['S_ci'][0]:.0f}, {v['S_ci'][1]:.0f}]" if v["S_ci"] else ""
        L.append(f"| {k.replace('|', ', ')} | " + " | ".join(cell) + f" | {'' if v['S'] is None else format(v['S'], '.1f') + ci} | {v['localization']}"
                 + (f"; by the damaged width: {v['localization_ref']} (limit 2: {v['localization_2']})" if "localization_ref" in v else "") + " |")
    L += ["", "Comparisons:"] + [f"- {k}: {v}" for k, v in cmp["choices"].items()] + [f"- one damage variable: {cmp['one_variable']}"] + [
        f"- zone, {k}: below 10 % {v['below_10']}, change (%) {({h: round(c, 1) for h, c in v['change'].items()})}" for k, v in cmp["zone"].items()]
    print("\n".join(L))


if __name__ == "__main__":
    a = sys.argv[1:]
    assert a and a[0] in ("one", "report"), __doc__
    if a[0] == "report":
        report()
    else:
        print(one(a[1], a[2], float(a[3]), int(a[4]), float(a[5]) if len(a) > 5 else 1.0, os.environ.get("ABL_CKPT")), flush=True)
