"""E5x: damage-anticipating Rivara refinement inside XPBD (same specimen and indicator as e5_adaptive.py).

U-notched SENT 30 x 15 mm (notch to y = -3, tip radius 0.75), clamps x < 2 and x > 28, right clamp
pulled along x, Langer 90 deg, G = 5 N/mm, band = 1, E0/c0 from goh_Middle FM, damage zone 3 < x < 27.
XPBD verification mode: physical GOH_SKIN, rho = 1.1e-9 t/mm^3 (no mass scaling), dt_sub = DT_H * h_min,
one damage update per substep (sim/damage_nb.step_coupled), cosine-eased pull to U_MAX over T_LOAD.
Refinement between substeps, checked every K_REF substeps: mark alive zone elements with
r = max(max_i E_i / E0, (I1 - 3) / c0) >= r_ref and longest material edge > h_target, bisect
(sim.rivara.refine, children inherit every damage array), re-lump masses with momentum conservation
(sim.rivara.relump), rebuild the XPBD and damage state, repeat until nothing is marked.
Teaser: G = 20, Langer 0, interactive mass-scaled mode (60 Hz, N_SUB substeps per frame), refinement on.
Usage: python experiments/e5_xpbd.py run [tag ...] | report | plot | teaser | teaser_plot
(plot, teaser_plot: figures only, from the stored runs and results/e5x_teaser_snaps.npz)
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import glob  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import e5_adaptive as E5  # noqa: E402  (specimen constants, indicator inputs)
from sim import xpbd  # noqa: E402
from sim.damage import DamageParams  # noqa: E402
from sim.damage_nb import DamageNB, step_coupled  # noqa: E402
from sim.material import GOH_SKIN, energy_parts, fibre_dirs  # noqa: E402
from sim.mesh import sent  # noqa: E402
from sim.rivara import edge_lengths_material, refine, relump  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figs"
RHO, DT_H = 1.1e-9, 4e-7     # dt_sub / h_min (s/mm): < 0.5 % solver error in E1
K_REF = 50                   # substeps per row and W_ext step (refinement checks every k_ref of them)
T_LOAD, U_MAX = 0.03, 10.0   # s, mm (Newton peak at u ~ 8 mm)
WORKERS = int(os.environ.get("E5X_PROCS", "6"))  # shared machine: <= 6 processes
FRAME, N_SUB = 1 / 60, K_REF  # teaser: one step_coupled call per 60 Hz frame
SNAPS = []                    # teaser frames of the last run in this process


def setup(h_base, phi_deg, G, rho, seed=0):
    X, T = sent(E5.L, E5.W, E5.A0, h=h_base, band=E5.L, seed=seed, tip_radius=E5.RTIP)
    A = fibre_dirs(np.deg2rad(phi_deg), GOH_SKIN["gamma"], len(T))
    c = X[T].mean(1)
    zone = (c[:, 0] > 3.0) & (c[:, 0] < E5.L - 3.0)
    pd = DamageParams(E0=E5.E0, c0=E5.C0, Gf=G, band=E5.BETA)
    fixed = (X[:, 0] < 2.0) | (X[:, 0] > E5.L - 2.0)
    return xpbd.make_state(X, T, A, rho, fixed), DamageNB(X, T, A, GOH_SKIN, pd, zone=zone)


def indicator(st, dmg):
    F = xpbd.element_F(st)
    _, _, _, _, J, E = energy_parts(F, st.A, GOH_SKIN)
    I1 = np.einsum("mij,mij->m", F, F) + 1.0 / J**2
    return np.maximum(E.max(1) / E5.E0, (I1 - 3.0) / E5.C0)


def refine_until_done(st, dmg, rho, r_ref, h_target, stats):
    """Refine marked elements, relump, rebuild; repeat until nothing is marked. Returns (st, dmg)."""
    for _ in range(12):
        size = edge_lengths_material(st.X, st.T).max(1)
        mark = dmg.alive & dmg.zone & (indicator(st, dmg) >= r_ref) & (size > h_target)
        if not mark.any():
            break
        m0, fixed_node = len(st.T), st.fixed[:, 0]
        ref = refine(st.X, st.x, st.v, st.T, mark,
                     elem={k: getattr(dmg, k) for k in E5.DAMAGE_ARRAYS} | {"A": st.A})
        P0, K0 = st.mass @ st.v, 0.5 * st.mass @ (st.v ** 2).sum(1)
        m, v, w = relump(ref, rho, st.mass, fixed_node)
        st2 = xpbd.make_state(ref.X, ref.T, ref.elem["A"], rho, w == 0.0)
        assert np.allclose(st2.mass, m, rtol=1e-12)
        st2.x[:], st2.v[:] = ref.x, v
        st2.substeps, st2.n_inverted = st.substeps, st.n_inverted
        dmg2 = DamageNB(ref.X, ref.T, ref.elem["A"], GOH_SKIN, dmg.pd)
        for k in E5.DAMAGE_ARRAYS:
            setattr(dmg2, k, np.ascontiguousarray(ref.elem[k]))
        dmg2.acc[:] = dmg.acc
        stats["n_split"] += ref.n_split
        stats["n_closure"] += ref.n_closure
        stats["split_damaged"] += int(dmg.on_f.any(1)[np.unique(ref.parent[m0:])].sum())
        stats["dP_max"] = max(stats["dP_max"], float(np.abs(st2.mass @ st2.v - P0).max()))
        stats["dK_total"] += 0.5 * float(st2.mass @ (st2.v ** 2).sum(1)) - float(K0)
        stats["n_refinements"] += 1
        st, dmg = st2, dmg2
    return st, dmg


def run(job):
    """job = (tag, h_base, h_target or None, r_ref, phi_deg, G, mass_factor, T_load, frames, k_ref[, c_damp]).
    k_ref: substeps between refinement checks (divides K_REF); frames: snapshot every `frames` rows;
    c_damp (1/s): optional mass-proportional viscous damping (teaser only; verification runs use 0)."""
    tag, h_base, h_target, r_ref, phi, G, ms, T_load, frames, k_ref, *rest = job
    c_damp = rest[0] if rest else 0.0
    rho = RHO * ms
    st, dmg = setup(h_base, phi, G, rho)
    dt = DT_H * (h_target or h_base) * np.sqrt(ms)  # mass scaling keeps w * dt^2, i.e. the verified dt_eff
    n_tot = int(round(T_load / dt))
    stats = dict(n_split=0, n_closure=0, split_damaged=0, misses=0, onsets=0, dP_max=0.0, dK_total=0.0,
                 n_refinements=0)
    rows, k, Wext, F0, u0, t0, snaps = [], 0, 0.0, 0.0, 0.0, time.time(), []
    if h_target:
        st, dmg = refine_until_done(st, dmg, rho, r_ref, h_target, stats)
    while k < n_tot:
        k += K_REF
        u = U_MAX * 0.5 * (1 - np.cos(np.pi * min(k, n_tot) / n_tot))
        right = st.X[:, 0] > E5.L - 2.0
        tg = st.x.copy()
        tg[right, 0] = st.X[right, 0] + u
        for j in range(K_REF // k_ref):
            on0 = dmg.on_f.any(1)
            x0 = st.x[right].copy()
            tj = st.x.copy()
            tj[right] = x0 + (tg[right] - x0) / (K_REF // k_ref - j)  # same linear grip path as one call
            step_coupled(st, dmg, k_ref * dt, k_ref, tj)
            st.v *= np.exp(-c_damp * k_ref * dt)
            new = dmg.on_f.any(1) & ~on0
            if new.any():
                stats["onsets"] += int(new.sum())
                if h_target:
                    stats["misses"] += int((edge_lengths_material(st.X, st.T)[new].max(1) > h_target * 1.0001).sum())
            if h_target:
                st, dmg = refine_until_done(st, dmg, rho, r_ref, h_target, stats)
                right = st.X[:, 0] > E5.L - 2.0
                tg = np.concatenate([tg, st.x[len(tg):]])  # new nodes: grip midpoints follow their ends
                tg[right, 0] = st.X[right, 0] + u
        s_m, s_f, alive = dmg.factors()
        right = st.X[:, 0] > E5.L - 2.0
        F = xpbd.reaction_force(st, GOH_SKIN, s_m, s_f, alive, right)[0]
        Wext += 0.5 * (F + F0) * (u - u0)
        F0, u0 = F, u
        U = xpbd.energies(st, GOH_SKIN, s_m, s_f, alive)[0]
        K = 0.5 * float((st.mass[:, None] * st.v ** 2 * ~st.fixed).sum())
        cc = st.X[st.T].mean(1)
        dead = ~alive
        ytip = float(cc[dead, 1].max()) if dead.any() else E5.TIP_Y
        rows.append(dict(u=u, t=k * dt, F=F, Wext=Wext, U=U, K=K, D=dmg.dissipated, Er=dmg.eroded,
                         n_dead=int(dead.sum()), ytip=ytip, m=len(st.T), wall=time.time() - t0))
        if frames and len(rows) % frames == 0:
            snaps.append(snapshot(st, dmg, u))
        if ytip > E5.W / 2 - 1.5 or (len(rows) > 20 and F < 0.05 * max(q["F"] for q in rows)):
            break
    cc = st.X[st.T].mean(1)
    out = dict(tag=tag, h_base=h_base, h_target=h_target, r_ref=r_ref, phi=phi, G=G, mass_factor=ms, dt=dt,
               K_REF=K_REF, k_ref=k_ref, c_damp=c_damp, T_load=T_load, rows=rows, stats=stats, dead_xy=cc[~dmg.alive].tolist(),
               oversized=int(dmg.oversized.sum()), inverted=st.n_inverted, wall=time.time() - t0)
    json.dump(out, open(RES / f"e5x_{tag}.json", "w"))
    SNAPS[:] = snaps
    return f"{tag}: m_final={len(st.T)} wall={out['wall']:.0f}s substeps={st.substeps} stats={stats}"


def snapshot(st, dmg, u):
    return dict(X=st.X.copy(), x=st.x.copy(), T=st.T.copy(), d=dmg.d_f.max(1).copy(), alive=dmg.alive.copy(),
                F=xpbd.element_F(st), A=st.A.copy(), u=u)


def summarise(r, path_ref=None):
    R = r["rows"]
    F, D, yt = (np.array([q[k] for q in R]) for k in ("F", "D", "ytip"))
    span = yt.max() - E5.TIP_Y
    s = dict(peakF=float(F.max()), u_peak=R[int(F.argmax())]["u"], crack=float(span),
             D_per_len_over_G=float(D[-1] / max(span, 1e-9) / r["G"]), m_final=R[-1]["m"],
             m_max=max(q["m"] for q in R), m_peak=R[int(F.argmax())]["m"], wall=r["wall"], **r["stats"])
    q = R[-1]
    s["budget_resid"] = (q["Wext"] - q["U"] - q["K"] - q["D"] - q["Er"]) / q["Wext"]
    s["K_end_over_Wext"] = q["K"] / q["Wext"]
    s["dK_over_Wext"] = r["stats"]["dK_total"] / q["Wext"]
    pre = [q for q in R if q["D"] == 0 and q["u"] >= 2.0]  # loaded (strain >= 8 %), before any damage
    s["KU_pre"] = max((q["K"] / q["U"] for q in pre), default=np.nan)
    s["KU_peak"] = R[int(F.argmax())]["K"] / R[int(F.argmax())]["U"]
    if path_ref is not None and len(r["dead_xy"]):
        from scipy.spatial import cKDTree
        s["path_dist_mm"] = float(np.mean(cKDTree(path_ref).query(np.array(r["dead_xy"]))[0]))
    return s


def report(write=True):
    """write=False: only redraw figs/e5x_adaptive.pdf from the stored runs (no summary)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.figstyle import C1, C2, C3, INK2, W2, panel_labels  # applies the shared figure style
    runs = {Path(p).stem[4:]: json.load(open(p)) for p in sorted(glob.glob(str(RES / "e5x_*.json")))
            if "teaser" not in p}
    ref = runs.get("uniform0.4")
    path_ref = np.array(ref["dead_xy"]) if ref else None
    S = {t: summarise(r, path_ref) for t, r in runs.items()}
    cols = ["peakF", "u_peak", "D_per_len_over_G", "crack", "path_dist_mm", "m_peak", "m_max", "wall", "misses",
            "onsets", "split_damaged", "n_split", "n_refinements", "dP_max", "dK_total", "dK_over_Wext", "KU_pre", "KU_peak",
            "K_end_over_Wext", "budget_resid"]
    L = ["# E5x summary: Rivara refinement inside XPBD (generated by experiments/e5_xpbd.py report)", "",
         f"U-notched SENT as experiments/e5_adaptive.py. XPBD verification mode, rho = {RHO:g} t/mm^3 (no mass "
         f"scaling), dt_sub = {DT_H:g} s/mm x h_min, refinement checked every k substeps (run tag _k<k>), "
         f"cosine-eased pull to u = {U_MAX:g} mm over {T_LOAD:g} s. dP_max: largest |change of total momentum| "
         "at a refinement (N s per unit thickness); dK_total: summed kinetic-energy change from re-lumping "
         "(N mm per unit thickness).", "", "| run | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for t, s in S.items():
        L.append(f"| {t} | " + " | ".join(f"{s.get(c, np.nan):.4g}" for c in cols) + " |")
    for nt, xt in (("uniform0.4", "uniform0.4"), ("uniform1.2", "uniform1.2"), ("adapt_r0.8", "adapt_r0.8_k2")):
        pn = RES / f"e5_{nt}.json"
        if pn.exists() and xt in S:
            rn = json.load(open(pn))
            Fn = max(q["F"] for q in rn["rows"])
            L.append(f"- Newton {nt}: peak F {Fn:.2f} N/mm vs XPBD {S[xt]['peakF']:.2f} "
                     f"({100 * (S[xt]['peakF'] / Fn - 1):+.1f} %)")
    gate = []
    for t in [t for t in S if t.startswith("adapt")]:
        if "uniform0.4" not in S:
            break
        dF = S[t]["peakF"] / S["uniform0.4"]["peakF"] - 1
        fp, fm = (S[t][k] / S["uniform0.4"]["m_final"] for k in ("m_peak", "m_max"))
        ok = abs(dF) < 0.05 and S[t]["misses"] == 0 and S[t]["split_damaged"] == 0
        gate.append(f"- {t}: peak F {100 * dF:+.1f} % vs uniform 0.4; elements {fp:.2f} of uniform at the peak, "
                    f"{fm:.2f} at the end; misses {S[t]['misses']}, damaged splits {S[t]['split_damaged']} -> "
                    f"{'PASS' if ok and fp <= 1 / 3 else 'FAIL'} up to the peak, "
                    f"{'PASS' if ok and fm <= 1 / 3 else 'FAIL'} over the whole run")
    L += ["", "## Gate (within 5 % of uniform-fine peak force, <= 1/3 of its elements, zero misses, zero damaged "
          "splits)", "", *gate]
    if (RES / "e5x_teaser.json").exists():
        tz = json.load(open(RES / "e5x_teaser.json"))
        L += ["", f"Teaser (figs/teaser.pdf, results/teaser.mp4): G = {tz['G']:g}, Langer {tz['phi']:g} deg, interactive "
              f"mass-scaled mode (60 Hz frames, {K_REF} substeps per frame, mass factor {tz['mass_factor']:.3g}), "
              f"refinement r_ref = {tz['r_ref']} checked every {tz['k_ref']} substeps, viscous damping "
              f"{tz['c_damp']:g} 1/s; stats {tz['stats']}."]
    L += ["", "## Notes",
          "- k: with checks every 50 substeps the dynamically running crack outruns refinement (misses and damaged "
          "splits); every 10 still misses at r_ref = 0.8; every 2 substeps gives zero misses and zero damaged splits "
          "for both r_ref, at about twice the wall time of k = 50 (indicator evaluation).",
          "- Momentum change per refinement is roundoff (dP_max); re-lumping changes the kinetic energy by dK_total "
          "(summed over the run, a small fraction of W_ext).",
          "- Elements: up to the force peak the adaptive mesh stays small; after initiation the crack runs "
          "dynamically and its stress field marks most of the ligament, and refinement never coarsens, so the "
          "final count approaches the uniform mesh.",
          "- D per crack length inherits the E3x caveat: XPBD damage dissipation is not mesh-objective "
          "(results/e3x_summary.md), so these dissipation numbers are indicative only; peak force is the "
          "reliable comparison.",
          "- Teaser: the XPBD tear is blunt (an eroded band several elements wide) rather than the narrow "
          "fibre-following zig-zag of the Newton E4 runs, consistent with the band broadening diagnosed in E3x; "
          "without the damping the running crack fragments the specimen."]
    if write:
        (RES / "e5x_summary.md").write_text("\n".join(L) + "\n")
        print("\n".join(L))
    style = {"adapt_r0.7_k2": (r"Adaptive, $r_\mathrm{ref}$ = 0.7", C1, "-"),
             "adapt_r0.8_k2": (r"Adaptive, $r_\mathrm{ref}$ = 0.8", C3, "--"),
             "uniform0.4": ("Uniform, 0.4 mm", C2, "-."), "uniform1.2": ("Uniform, 1.2 mm", INK2, ":")}
    fig = plt.figure(figsize=(W2, 3.2), layout="constrained")
    gs = fig.add_gridspec(2, 4, width_ratios=[2, 2, 1, 1])
    # ax[2] is an invisible frame around the four path panels: it carries their common x label and (c)
    ax = [fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[:, 1]),
          fig.add_subplot(gs[:, 2:], frameon=False, xticks=[], yticks=[])]
    for i, (t, (lab, c, ls)) in enumerate(style.items()):
        if t not in runs:
            continue
        R = runs[t]["rows"]
        ax[0].plot([q["u"] for q in R], [q["F"] for q in R], ls, c=c, label=lab)
        ax[1].plot([q["t"] * 1e3 for q in R], [q["m"] for q in R], ls, c=c)
        d = np.array(runs[t]["dead_xy"]).reshape(-1, 2)
        a = fig.add_subplot(gs[i // 2, 2 + i % 2])  # one panel per run: eroded centroids
        a.plot(d[:, 0], d[:, 1], ".", ms=1.5, c=c)
        a.set(aspect="equal", xlim=(8, 22), ylim=(-E5.W / 2, E5.W / 2), xticks=[10, 15, 20], yticks=[-5, 0, 5],
              ylabel="" if i % 2 else "y (mm)")
        a.set_title(lab.replace("Adaptive, ", ""), fontsize=8, pad=3)  # run label (the legend gives the full name)
        a.tick_params(labelleft=i % 2 == 0, labelbottom=i // 2 == 1)
    ax[0].set(xlabel="Clamp displacement (mm)", ylabel="Force per unit thickness (N/mm)")
    ax[1].set(xlabel="Time (ms)", ylabel="Number of elements", yscale="log")
    ax[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].set_yticks([500, 1000, 2000, 5000], ["500", "1000", "2000", "5000"])
    ax[2].set_xlabel("x (mm)")  # panel_labels aligns it with the x labels of (a) and (b)
    fig.legend(loc="outside upper center", ncol=4, fontsize=8)
    panel_labels(ax)
    fig.savefig(FIG / "e5x_adaptive.pdf")
    plt.close(fig)


def render(snap, ax, grid=(13, 7)):
    """Deformed mesh coloured by fibre damage (larger of the two families), eroded elements removed; cyan
    crosses: the two fibre directions carried by the deformation (F a_i, drawn at fixed length) on a grid of
    material points. Returns the colour mappable and a caption string."""
    from matplotlib.collections import LineCollection
    x, T, al = snap["x"], snap["T"], snap["alive"]
    pc = ax.tripcolor(x[:, 0], x[:, 1], T[al], facecolors=snap["d"][al], cmap="magma_r", vmin=0, vmax=1,
                      edgecolors="none", rasterized=True)
    ax.triplot(x[:, 0], x[:, 1], T[al], lw=0.15, c="0.55")
    X, cm = snap["X"], snap["X"][T].mean(1)
    gx, gy = np.meshgrid(np.linspace(3, E5.L - 3, grid[0]), np.linspace(-E5.W / 2 + 1, E5.W / 2 - 1, grid[1]))
    segs = []
    for p in np.column_stack([gx.ravel(), gy.ravel()]):
        e = np.argmin(((cm - p) ** 2).sum(1))
        if not al[e]:
            continue
        c = x[T[e]].mean(0)
        for a in snap["A"][e]:
            f = snap["F"][e] @ a
            f *= 0.45 / np.linalg.norm(f)
            segs.append([c - f, c + f])
    ax.add_collection(LineCollection(segs, colors="tab:cyan", lw=0.8))
    ax.set(aspect="equal", xticks=[], yticks=[], xlim=(-0.5, E5.L + U_MAX + 0.5), ylim=(-E5.W / 2 - 0.5, E5.W / 2 + 0.5))
    ax.spines[:].set_visible(False)
    return pc, f"$u$ = {snap['u']:.1f} mm, {int(al.sum())} elements"


SNAP_KEYS = ("X", "x", "T", "d", "alive", "F", "A", "u")


def teaser(T_load=6.0, h_target=0.4, c_damp=20.0):
    """G = 20, Langer 0, interactive mass-scaled (60 Hz, N_SUB substeps per frame), refinement on,
    viscous damping c_damp (1/s, in the mass-scaled time; keeps the running crack from fragmenting)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = (FRAME / N_SUB / (DT_H * h_target)) ** 2   # gives dt_sub = FRAME / N_SUB
    print(run(("teaser", 1.2, h_target, 0.8, 0.0, 20.0, ms, T_load, 1, 2, c_damp)))
    snaps = list(SNAPS)
    r = json.load(open(RES / "e5x_teaser.json"))
    F = np.array([q["F"] for q in r["rows"]])
    i_pk = int(F.argmax())
    pick = sorted({0, i_pk, (i_pk + len(snaps) - 1) // 2, len(snaps) - 1})
    np.savez_compressed(RES / "e5x_teaser_snaps.npz",  # the figure's frames, so it can be redrawn without the run
                        **{f"{k}{j}": snaps[i][k] for j, i in enumerate(pick) for k in SNAP_KEYS})
    plot_teaser()
    tmp = RES / "frames"  # git-ignored
    tmp.mkdir(exist_ok=True)
    for j, sn in enumerate(snaps[::2]):  # 30 fps video of the 60 Hz simulation
        fig, a = plt.subplots(figsize=(6.4, 3.2), dpi=150, layout="tight")
        a.set_title(render(sn, a)[1])
        fig.savefig(tmp / f"f{j:04d}.png")
        plt.close(fig)
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", str(tmp / "f%04d.png"),
                        "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(RES / "teaser.mp4")],
                       check=True)
    else:
        from PIL import Image
        ims = [Image.open(p) for p in sorted(tmp.glob("f*.png"))]
        ims[0].save(RES / "teaser.gif", save_all=True, append_images=ims[1:], duration=33, loop=0)
    shutil.rmtree(tmp)


def plot_teaser():
    """figs/teaser.pdf from the frames stored by teaser(): same scale in every panel, specimen centred."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.figstyle import W2  # applies the shared figure style
    z = np.load(RES / "e5x_teaser_snaps.npz")
    snaps = [{k: z[f"{k}{j}"] for k in SNAP_KEYS} for j in range(len(z.files) // len(SNAP_KEYS))]
    half = 0.5 * (E5.L + max(float(sn["u"]) for sn in snaps)) + 0.5
    fig, ax = plt.subplots(2, 2, figsize=(W2, 3.1), layout="constrained")
    for a, sn, s in zip(ax.ravel(), snaps, "abcd"):
        pc, txt = render(sn, a)
        mid = 0.5 * (E5.L + float(sn["u"]))
        a.set(xlim=(mid - half, mid + half), xlabel=f"({s}) {txt}")
    fig.colorbar(pc, ax=ax, label="Fiber damage", shrink=0.6, aspect=25, pad=0.01)
    fig.savefig(FIG / "teaser.pdf", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        jobs = [("uniform0.4", 0.4, None, None, E5.PHI, E5.G, 1.0, T_LOAD, 0, K_REF),
                ("uniform1.2", 1.2, None, None, E5.PHI, E5.G, 1.0, T_LOAD, 0, K_REF)]
        jobs += [(f"adapt_r{r:g}_k{k}", 1.2, E5.H_TARGET, r, E5.PHI, E5.G, 1.0, T_LOAD, 0, k)
                 for r in (0.8, 0.7) for k in (50, 10, 2)]
        jobs = [j for j in jobs if len(sys.argv) < 3 or j[0] in sys.argv[2:]]
        with Pool(min(WORKERS, len(jobs))) as p:
            for msg in p.imap_unordered(run, jobs):
                print(msg, flush=True)
    elif sys.argv[1] == "report":
        report()
    elif sys.argv[1] == "plot":
        report(write=False)
    elif sys.argv[1] == "teaser_plot":
        plot_teaser()
    else:
        teaser()
