"""Demo video: three notched skin sheets pulled to failure side by side, with the solver and damage
model (quasi-static Newton, crack band, adaptive refinement r_ref = 0.9 from 1.2 to 0.4 mm; setup of E5).
  fibres along the pull (Langer 0), fibres across it (Langer 90), isotropic fibre dispersion (kappa = 1/3).
Writes results/demo/{e5_demo<i>.json, snaps.pkl, demo.mp4, poster.png}.
Usage: python experiments/demo.py [run] [render]   (default: both)
"""
import os, sys, pickle
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
OUT = ROOT / "results" / "demo"
RUNS = [("Langer line along the pull", 0.0, False), ("Langer line across the pull", 90.0, False),
        ("Isotropic fibre dispersion", 0.0, True)]
SUB = ["fibre families at \u00b141\u00b0 to the pull", "fibre families at \u00b149\u00b0 to the pull",
       "same matrix, fibre stiffness spread evenly"]
C = ["#257de0", "#f47230", "#00b894"]  # one per run
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"


def sim(i):
    import e5_adaptive as E5
    from sim.material import GOH_SKIN
    _, phi, iso = RUNS[i]
    E5.PHI, E5.OUT, E5.SNAPS = phi, OUT, []  # spawn-safe: set inside the worker; OUT keeps the demo runs out of results/
    if iso:
        E5.GOH_SKIN = dict(GOH_SKIN, kappa=1.0 / 3.0)
    E5.run((f"demo{i}", 1.2, E5.H_TARGET, 0.9))
    return i, E5.SNAPS


def render():
    import shutil, subprocess
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.collections import PolyCollection
    import e5_adaptive as E5
    S = pickle.load(open(OUT / "snaps.pkl", "rb"))
    assert all((~S[i][-1]["alive"]).any() for i in range(3)), "a demo sheet did not tear; rerun `demo.py run`"
    cmap = LinearSegmentedColormap.from_list("skin", ["#f4dfcf", "#c0392b", "#5c0d0d"])
    key = lambda s: (round(s["u"], 3), s["it"])  # timeline: pull, then solver iteration at that pull
    keep = set()  # every new pull step, plus every iteration in which some element tears
    for i in range(3):
        for a, b in zip([None] + S[i][:-1], S[i]):
            if b["it"] == 0 or (~b["alive"]).sum() != (~a["alive"]).sum():
                keep.add(key(b))
    keys = sorted(keep)
    u_end = max(S[i][-1]["u"] for i in range(3))
    ymax = 1.08 * max(s["F"] for i in range(3) for s in S[i])
    frames = [k for k in keys for _ in range(2 if k[1] > 0 else 1)] + [keys[-1]] * 75  # tearing at half speed
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 13, "axes.edgecolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK})
    tmp = OUT / "frames"; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    for j, uf in enumerate(frames):
        if j and uf == frames[j - 1]:  # held frame: copy instead of redrawing
            shutil.copy(tmp / f"f{j - 1:05d}.png", tmp / f"f{j:05d}.png"); continue
        fig.clf()
        fig.text(0.03, 0.95, "Skin tearing with fibre-resolved damage", fontsize=26, weight="bold", color=INK)
        fig.text(0.03, 0.915, "Notched skin sheets (30 \u00d7 15 mm) pulled sideways. Colour = damage; gaps = torn. "
                 "The mesh refines itself just ahead of the tear.", fontsize=14, color=INK2)
        for i, (name, phi, iso) in enumerate(RUNS):
            s = [q for q in S[i] if key(q) <= uf][-1]
            ax = fig.add_axes([0.03, 0.59 - i * 0.285, 0.47, 0.235]); ax.set_anchor("W")
            x, T, al = s["x"], s["T"], s["alive"]
            P = x[T[al]]; cx = P[:, :, 0].mean(1)
            grip = (cx < 2.0) | (cx > E5.L - 2.0 + s["u"])
            col = cmap(np.clip(s["d"][al], 0, 1)); col[grip] = (0.72, 0.72, 0.72, 1)
            ax.add_collection(PolyCollection(P, facecolors=col, edgecolors=(0.45, 0.25, 0.15, 0.35), linewidths=0.3))
            xr = E5.L + u_end + 6.0  # room for the fibre icon right of the stretched sheet
            ax.set(aspect="equal", xlim=(-0.5, xr), ylim=(-E5.W / 2 - 0.5, E5.W / 2 + 0.5))
            ax.axis("off")
            ax.annotate(name, (0, 1), xycoords="axes fraction", xytext=(0, 22), textcoords="offset points",
                        fontsize=16, weight="bold", color=C[i], va="bottom")
            ax.annotate(f"{SUB[i]}   \u00b7   {int(al.sum()):,} triangles", (0, 1), xycoords="axes fraction",
                        xytext=(0, 5), textcoords="offset points", fontsize=12, color=INK2, va="bottom")
            # fibre icon: the two families at Langer +- 41 deg
            ox, oy = xr - 2.4, 0.0
            if iso:
                ax.text(ox, oy, "no\nfibres", fontsize=11, color=INK2, ha="center", va="center")
            else:
                for g in (41, -41):
                    a = np.deg2rad(phi + g)
                    ax.plot([ox - 1.6 * np.cos(a), ox + 1.6 * np.cos(a)], [oy - 1.6 * np.sin(a), oy + 1.6 * np.sin(a)],
                            color=INK, lw=2, solid_capstyle="round")
                ax.text(ox, oy - 2.4, "fibres", fontsize=11, color=INK2, ha="center", va="top")
            ax.annotate("", xy=(E5.L + s["u"] + 0.2, 0), xytext=(E5.L + s["u"] - 1.6, 0),
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=2))
        ax = fig.add_axes([0.5, 0.15, 0.47, 0.66])
        for i, (name, _, _) in enumerate(RUNS):
            uu = [q["u"] for q in S[i] if key(q) <= uf]; FF = [q["F"] for q in S[i] if key(q) <= uf]
            ax.plot(uu, FF, color=C[i], lw=2.5, label=name)
            ax.plot(uu[-1], FF[-1], "o", color=C[i], ms=9, mec="white", mew=1.5)
        ax.set(xlim=(0, u_end + 0.3), ylim=(0, ymax), xlabel="Pull (mm)", ylabel="Force per thickness (N/mm)")
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(loc="upper left", frameon=False, fontsize=12)
        fig.text(0.5, 0.05, "Quasi-static Newton solver (not real time). Published human-skin parameters\n"
                 "(Ni Annaidh et al. 2012), fracture energy 5 N/mm.", fontsize=11, color=INK2)
        fig.savefig(tmp / f"f{j:05d}.png")
    plt.close(fig)
    shutil.copy(tmp / f"f{len(frames) - 1:05d}.png", OUT / "poster.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", str(tmp / "f%05d.png"),
                    "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "20", str(OUT / "demo.mp4")], check=True)
    shutil.rmtree(tmp)
    print("wrote", OUT / "demo.mp4", f"({len(frames) / 30:.1f} s)")


if __name__ == "__main__":
    steps = sys.argv[1:] or ["run", "render"]
    OUT.mkdir(parents=True, exist_ok=True)
    if "run" in steps:
        S = [None] * 3
        with Pool(3) as p:
            for i, snaps in p.imap_unordered(sim, range(3)):
                S[i] = snaps
                print(RUNS[i][0], len(snaps), "solver iterations", flush=True)
        pickle.dump(S, open(OUT / "snaps.pkl", "wb"))
    if "render" in steps:
        render()
