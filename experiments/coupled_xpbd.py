"""Coupled per-element XPBD solve (sim/xpbd.py `coupled=True`) against the scalar solver: E1 and E3x.

E1 (experiments/e1_verification.py, same strip, loading and error measure): quasi-static pulls to stretch 1.5
(T_load = 0.05 s) over a ladder of dt_sub / h, interactive 60 Hz pulls (2 s, n_sub 10-5000 per frame, no mass
scaling) and holds of the exact state at stretch 1.5 (0.1 s), both solvers.
E3x (experiments/e3_xpbd.py, all its defaults): crack band (cb) and 1/h threshold (levine), coupled; the scalar
runs are the stored results/e3x_*_G5.json (a run repeated here with the scalar solver must reproduce them bit for bit).
Outputs in results/coupled/<stage>/ (outside every glob of the existing reports).
Usage: python experiments/coupled_xpbd.py jobs screen|full        (one job per line, longest first)
       python experiments/coupled_xpbd.py one <stage> e1 <kind> <h> <langer> <solver>
                                         | one <stage> e3 <variant> <h> <seed> <solver>
       python experiments/coupled_xpbd.py report screen|full
Run detached, e.g. jobs full > j.txt; nohup xargs -P 2 -L 1 python3 experiments/coupled_xpbd.py one < j.txt
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import e1_verification as E1  # noqa: E402
from experiments import e3_xpbd as X  # noqa: E402

DIRS = {"screen": ROOT / "results" / "coupled" / "screen", "full": ROOT / "results" / "coupled"}
DT_H = [1.28e-5, 6.4e-6, 3.2e-6, 1.6e-6, 8e-7, 4e-7, 2e-7]   # dt_sub / h (s/mm) of the quasi-static pulls
NSUB_INT = [10, 50, 200, 1000, 5000]                          # interactive: substeps per 60 Hz frame
DT_HOLD = [1.6e-6, 3.2e-6, 6.4e-6, E1.FRAME / 1000]           # holds at h = 0.5 mm
STAGES = {"screen": dict(e1=[("ver", 0.5), ("int", 0.5), ("hold", 0.5)], e3=[("cb", h, 0) for h in (0.4, 0.2)],
                         e3_scalar=[("cb", 0.4, 0), ("cb", 0.2, 0)]),
          "full": dict(e1=[("ver", h) for h in (1.0, 0.5, 0.25)] + [("int", 0.5), ("hold", 0.5)],
                       e3=[(v, h, s) for v in ("cb", "levine") for h in X.HS for s in (0, 1, 2)], e3_scalar=[])}
E1_COLS = ["solver", "kind", "langer_deg", "h_mm", "dt_sub_s", "nsub_per_60Hz_frame", "T_s", "err_lam1p1",
           "err_lam1p3", "err_lam1p5", "max_abs_err", "max_KE_over_U", "inverted_skips", "cpu_s"]


def e1_job(stage, kind, h, ang, solver):
    """All dt of one (kind, h, angle, solver) in one process; rows appended to e1_<kind>.csv."""
    c = solver == "coupled"
    rows = []
    if kind == "hold":
        for dt in DT_HOLD:
            t = time.process_time()
            r = E1.hold(ang, dt, h=h, n=30 * round(0.1 / dt / 30), coupled=c)  # as e1i
            rows.append([solver, kind, ang, h, dt, E1.FRAME / dt, r[4] * dt, np.nan, np.nan, r[5], r[6], r[7], r[8],
                         time.process_time() - t])
    else:
        dts = [q * h for q in DT_H] if kind == "ver" else [E1.FRAME / n for n in NSUB_INT]
        for dt in dts:
            T = E1.T_LOAD if kind == "ver" else E1.T_INTERACTIVE
            run = E1.pull(h, ang, T, dt, E1.LAM_GRID, 50 if kind == "ver" else round(E1.FRAME / dt), coupled=c)
            e, at, emax = E1.rel_err(run, ang)
            if not np.isfinite(e[run["lam"] >= 1.1 - 1e-9]).all():
                emax = np.inf
            rows.append([solver, kind, ang, h, dt, E1.FRAME / dt, T, at[1.1], at[1.3], at[1.5], emax,
                         run["KU"][run["lam"] >= 1.1 - 1e-9].max(), run["n_inv"][-1], run["cpu"]])
            print(f"E1 {kind} {solver} ang {ang} h {h} dt {dt:.3g}: max err {emax:.4g} inv {run['n_inv'][-1]}",
                  flush=True)
    out = DIRS[stage] / f"e1_{kind}.csv"
    new = not out.exists()
    with open(out, "a") as f:  # one line per write: concurrent jobs append whole rows
        if new:
            f.write(",".join(E1_COLS) + "\n")
        f.write("".join(",".join(x if isinstance(x, str) else f"{x:.8g}" for x in r) + "\n" for r in rows))


def e3_job(stage, variant, h, seed, solver):
    X.OUT = DIRS[stage]
    print(X.run((variant, h, seed, 5.0), tag="" if solver == "scalar" else "_coupled", coupled=solver == "coupled"),
          flush=True)


def jobs(stage):
    S = STAGES[stage]
    out = [f"{stage} e3 {v} {h:g} {s} coupled" for v, h, s in S["e3"]]
    out += [f"{stage} e3 {v} {h:g} {s} scalar" for v, h, s in S["e3_scalar"]]
    out += [f"{stage} e1 {k} {h:g} {a} {sv}" for k, h in S["e1"] for a in (0, 90) for sv in ("scalar", "coupled")]
    def cost(j):  # scalar CPU seconds, from the stored E1/E3x runs (coupled costs more per substep)
        w = j.split()
        return 3.5 * float(w[3]) ** -3 if w[1] == "e3" else dict(ver=34 * float(w[3]) ** -3, int=190, hold=60)[w[2]]
    return sorted(out, key=cost, reverse=True)


def one(stage, what, *a):
    DIRS[stage].mkdir(parents=True, exist_ok=True)
    if what == "e1":
        e1_job(stage, a[0], float(a[1]), int(a[2]), a[3])
    else:
        e3_job(stage, a[0], float(a[1]), int(a[2]), a[3])


# ------------------------------------------------------------------ report
def e3_row(p):
    r = json.load(open(p))
    m, R = X.metrics(r), r["rows"]
    t, tip = np.array([q["t"] for q in R]), np.array([q["tip"] for q in R])
    tore = bool(tip[-1] > 32 and np.isfinite(m.get("G_dmg", np.nan)))
    i, j = np.argmax(tip >= 11.0), np.argmax(tip >= 32.0)  # crack speed as e3_remedies.frow
    Gc = (R[-1]["D"] + R[-1]["Er"]) / max(tip[-1] - X.PS.A0, 1e-9) / r["G"]  # = G_end, also for runs that never tore
    return dict(variant=r["variant"], h=r["h"], seed=r["seed"], solver="coupled" if "_coupled" in Path(p).stem else
                "scalar", Gc=Gc, Gdmg=m.get("G_dmg", np.nan) / r["G"],
                band_mm=m["band_mm"], band_h=m["band_mm"] / r["h"], v=(tip[j] - tip[i]) / (t[j] - t[i]) / 1e3 if tore
                else np.nan, lam20=m["lam_tip20"], resid=m.get("budget_resid", np.nan),
                K=m.get("K_end_over_Wext", np.nan), tip=tip[-1], grew3=bool(tip[-1] > 11.0), tore=tore,
                inverted=r["inverted"], substeps=r["substeps"], cpu=r["cpu"], wall=r.get("wall", np.nan))


def fmt(v):
    return v if isinstance(v, str) else str(v) if isinstance(v, (bool, np.bool_, int, np.integer)) else \
        "-" if not np.isfinite(v) else f"{v:.4g}"


def table(rows, cols):
    return ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + \
           ["| " + " | ".join(fmt(q[c]) for c in cols) + " |" for q in rows]


def by_size(rows, key, keep=lambda q: True):
    g = {}
    for q in rows:
        if keep(q) and np.isfinite(q[key]):
            g.setdefault(q["h"], []).append(q[key])
    return {h: (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0, len(v)) for h, v in sorted(g.items())}


def spread(g):
    mu = [m for m, _, _ in g.values()]
    return (max(mu) - min(mu)) / np.mean(mu) if len(mu) > 1 else np.nan


def slope_lnh(rows, key="Gc"):
    """Least-squares slope of key against ln h over runs, with a 95 % t interval."""
    from scipy import stats
    x, y = np.log([q["h"] for q in rows]), np.array([q[key] for q in rows])
    r = stats.linregress(x, y)
    t = stats.t.ppf(0.975, len(x) - 2)
    return r.slope, r.slope - t * r.stderr, r.slope + t * r.stderr


def repro(stage):
    """Scalar runs repeated here vs the stored results/e3x_*: every row and the eroded set must be identical."""
    out = []
    for p in sorted(DIRS[stage].glob("e3x_*_G5.json")):
        a, b = json.load(open(p)), json.load(open(ROOT / "results" / p.name))
        same = a["rows"] == b["rows"] and a["dead_xy"] == b["dead_xy"] and a["substeps"] == b["substeps"] \
            and a["inverted"] == b["inverted"]
        out.append(f"- {p.name}: {'bit-identical' if same else 'DIFFERS'} to the stored run (rows, eroded set, "
                   "substep and inversion counters)")
    return out


def largest_ok(ver, solver, h, ang, tol):
    """Row with the largest dt_sub such that it and every smaller dt of the ladder meet tol with no inversion."""
    ok = None
    for q in sorted([q for q in ver if q["solver"] == solver and q["h_mm"] == h and q["langer_deg"] == ang],
                    key=lambda q: q["dt_sub_s"]):  # ascending dt: stop at the first failure
        if q["max_abs_err"] < tol and q["inverted_skips"] == 0:
            ok = q
        else:
            break
    return ok


def repro_screen(data, e3):
    """Full-study runs that repeat a screening run (coupled E3x seed 0 at 0.4/0.2 mm, every E1 row at h = 0.5 mm) must
    be bit-identical to it (E1: every column but cpu_s, as written to 8 significant digits)."""
    S, out = DIRS["screen"], []
    for p in sorted(S.glob("e3x_*_coupled.json")):
        q = DIRS["full"] / p.name
        if q.exists():
            a, b = json.load(open(p)), json.load(open(q))
            same = a["rows"] == b["rows"] and a["dead_xy"] == b["dead_xy"] and a["inverted"] == b["inverted"]
            out.append(f"- {p.name}: {'bit-identical' if same else 'DIFFERS'} to the screening run")
    for kind in ("ver", "int", "hold"):
        if (S / f"e1_{kind}.csv").exists() and kind in data:
            key = lambda q: tuple(q[c] for c in E1_COLS if c != "cpu_s")
            a = {key(q) for q in csv.DictReader(open(S / f"e1_{kind}.csv"))}
            b = {key(q) for q in csv.DictReader(open(DIRS["full"] / f"e1_{kind}.csv")) if float(q["h_mm"]) == 0.5}
            out.append(f"- E1 {kind}, h = 0.5 mm: {len(a & b)} of {len(a)} screening rows repeated identically"
                       + ("" if a == b else " (DIFFERS)"))
    return out


def criteria(res, ver):
    """Success criteria fixed on 10 December 2026, before the full study, coded here."""
    L = ["## Criteria (fixed on 10 December 2026, before the full study)", ""]
    cb, thr = res.get(("cb", "coupled", "all runs")), res.get(("levine", "coupled", "crack grew > 3 mm"))
    full_n = cb is not None and len(cb["n"]) == 5 and all(n == 3 for n in cb["n"].values())
    s_thr = thr["spread"] if thr and len(thr["n"]) > 1 else np.nan
    p1 = bool(full_n and cb["tore"] == cb["runs"] == 15 and cb["spread"] < 0.218
              and (not np.isfinite(s_thr) or cb["spread"] < s_thr))
    L.append(f"- P1: crack band (coupled) spread {100 * cb['spread']:.1f} % over 5 sizes x 3 meshes (complete: "
             f"{full_n}), torn {cb['tore']}/{cb['runs']}; limits 21.8 % and the 1/h threshold under the coupled solver "
             f"({100 * s_thr:.1f} %, runs with crack growth > 3 mm) -> **{'PASS' if p1 else 'FAIL'}**; below 10 %: "
             f"{cb['spread'] < 0.10}" if cb else "- P1: no data -> **FAIL**")
    cells = []
    for h in (1.0, 0.5, 0.25):
        for a in (0, 90):
            sc, cp = largest_ok(ver, "scalar", h, a, 0.02), largest_ok(ver, "coupled", h, a, 0.02)
            ok = cp is not None and (sc is None or cp["dt_sub_s"] >= 2 * sc["dt_sub_s"] * (1 - 1e-9))
            cells.append(ok)
            L.append(f"  - E1 h {h:g} Langer {a}: largest dt_sub meeting 2 % scalar "
                     f"{sc['dt_sub_s'] if sc else 'none'}, coupled {cp['dt_sub_s'] if cp else 'none'} -> {ok}")
    p2 = len(cells) == 6 and all(cells)
    L.insert(-6, f"- P2: coupled meets the 2 % E1 criterion with at most half the substeps of the scalar solver at "
                 f"h = 1.0, 0.5, 0.25 mm and both angles -> **{'PASS' if p2 else 'FAIL'}**")
    return L, dict(P1=p1, P2=p2)


def report(stage):
    D = DIRS[stage]
    L = [f"# Coupled vs scalar XPBD ({stage}), generated by experiments/coupled_xpbd.py report {stage}", ""]
    data = {}
    for kind in ("ver", "int", "hold"):
        p = D / f"e1_{kind}.csv"
        if not p.exists():
            continue
        rows = sorted(csv.DictReader(open(p)), key=lambda q: (q["solver"] != "scalar", float(q["langer_deg"]),
                                                              float(q["h_mm"]), float(q["dt_sub_s"])))
        rows = [{k: (v if k in ("solver", "kind") else float(v)) for k, v in q.items()} for q in rows]
        data[kind] = rows
        cols = ["solver", "langer_deg", "h_mm", "dt_sub_s", "nsub_per_60Hz_frame"] + \
            (["err_lam1p5"] if kind == "hold" else ["err_lam1p1", "err_lam1p3", "err_lam1p5"]) + \
            ["max_abs_err", "max_KE_over_U", "inverted_skips", "cpu_s"]
        L += [f"## E1 {dict(ver='quasi-static pulls (T_load 0.05 s)', int='interactive 60 Hz pulls (2 s, no mass scaling)', hold='holds at stretch 1.5 (0.1 s; err_lam1p5 = error at the end)')[kind]}",
              ""] + table(rows, cols) + [""]
    if "ver" in data:  # largest dt (fewest substeps per frame) meeting 2 % and 0.5 %, per solver, angle, h
        L += ["### Largest dt_sub meeting a tolerance (max |error| over stretch 1.1-1.5, no inversions); every smaller "
              "dt of the ladder must meet it too", "",
              "| h | Langer | tol | scalar dt_sub (n_sub/frame) | coupled dt_sub (n_sub/frame) | ratio of n_sub |",
              "|---|---|---|---|---|---|"]
        for h in sorted({q["h_mm"] for q in data["ver"]}):
            for a in (0, 90):
                for tol in (0.02, 0.005):
                    best = {sv: largest_ok(data["ver"], sv, h, a, tol) for sv in ("scalar", "coupled")}
                    cell = lambda q: f"{q['dt_sub_s']:.3g} ({q['nsub_per_60Hz_frame']:.0f})" if q else "none"
                    rat = best["scalar"]["nsub_per_60Hz_frame"] / best["coupled"]["nsub_per_60Hz_frame"] \
                        if best["scalar"] and best["coupled"] else np.nan
                    L.append(f"| {h:g} | {a} | {tol:g} | {cell(best['scalar'])} | {cell(best['coupled'])} | {fmt(rat)} |")
        L.append("")
    e3 = [e3_row(p) for p in sorted(D.glob("e3x_*_G5*.json"))]
    stored = {(q["variant"], q["h"], q["seed"]): q for q in
              [e3_row(p) for p in sorted((ROOT / "results").glob("e3x_*_h*_s[0-2]_G5.json"))]}
    if e3:
        cols = ["variant", "h", "seed", "solver", "Gc", "Gdmg", "band_mm", "band_h", "v", "lam20", "resid", "K", "tip",
                "tore", "inverted", "cpu", "wall"]
        both = []
        for q in e3:
            both.append(q)
            s = stored.get((q["variant"], q["h"], q["seed"]))
            if q["solver"] == "coupled" and s:
                both.append({**s, "solver": "scalar (stored)"})
        L += ["## E3x per run", "", "Gc = G_end/G (headline metric); Gdmg = G_dmg/G (tip in 11-32 mm); band = eroded area "
              "per crack length in the window (mm, and in element sizes h); v = crack speed between the first rows with "
              "the tip past 11 and 32 mm (m/s); lam20 = stretch when the tip passes 20 mm; resid = (W_ext - U - K - D - "
              "eroded)/W_ext at the end; K = K/W_ext at the end; tore = tip past 32 mm with Gdmg measured; cpu/wall "
              "in s.", ""] + table(both, cols) + [""] + repro(stage) + [""]
        res = {}
        for v in ("cb", "levine"):
            for sv in ("coupled", "scalar"):
                src = [q for q in e3 if q["variant"] == v and q["solver"] == sv] if sv == "coupled" else \
                    [s for k, s in stored.items() if k[0] == v and k[1] in X.HS]
                if len({q["h"] for q in src}) < 2:
                    continue
                for rule, keep in (("all runs", lambda q: True), ("crack grew > 3 mm", lambda q: q["grew3"])):
                    g = by_size(src, "Gc", keep)
                    res[(v, sv, rule)] = dict(spread=spread(g), means={h: m for h, (m, _, _) in g.items()},
                                              n={h: n for h, (_, _, n) in g.items()},
                                              tore=sum(q["tore"] for q in src), runs=len(src))
                    L.append(f"- {v} {sv} ({rule}): G_c/G per size " + ", ".join(
                        f"h {h:g}: {m:.3f} +- {sd:.3f} (n {n})" for h, (m, sd, n) in g.items())
                             + f"; spread {100 * spread(g):.1f} %; torn {sum(q['tore'] for q in src)}/{len(src)}")
                if len(src) > 2:
                    b, lo, hi = slope_lnh(src)
                    L.append(f"  slope of G_c/G against ln h (all runs): {b:+.3f} (95 % CI {lo:+.3f} to {hi:+.3f})")
        if stage == "full":
            L += [""] + repro_screen(data, e3) + [""]
            cl, verdict = criteria(res, data.get("ver", []))
            L += cl
            res["criteria"] = verdict
        json.dump({k if isinstance(k, str) else "|".join(k): v for k, v in res.items()},
                  open(D / f"report_{stage}.json", "w"), indent=1, default=float)
    (D / f"report_{stage}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if os.environ.get("E3_ONSET") == "e2":  # writes under the names of the ONSET_E3_E6 runs
        sys.exit("coupled_xpbd.py runs the ONSET_E3_E6 parameters; unset E3_ONSET")
    if sys.argv[1] == "jobs":
        print("\n".join(jobs(sys.argv[2])))
    elif sys.argv[1] == "one":
        one(*sys.argv[2:])
    else:
        report(sys.argv[2])
