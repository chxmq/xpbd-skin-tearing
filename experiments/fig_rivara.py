"""Rivara refinement figure, figs/rivara_demo.pdf: the mesh that tests/test_rivara.py::test_demo_mesh checks.
Prints the counts and angles for the caption.
Usage: python experiments/fig_rivara.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from experiments.figstyle import C2, INK, W1, panel_labels  # noqa: E402  (applies the shared figure style)
from test_rivara import demo_mesh, min_angle  # noqa: E402

X0, T0, X, T, n_closure = demo_mesh()
print(f"{len(T0)} triangles before, {len(T)} after 4 rounds, {n_closure} closure splits; minimum angle "
      f"{min_angle(X0, T0).min():.1f} deg before, {min_angle(X, T).min():.1f} deg after")
fig, axs = plt.subplots(2, 1, figsize=(W1, 2.9), sharex=True, layout="constrained")
for ax, (Y, E) in zip(axs, [(X0, T0), (X, T)]):
    ax.triplot(Y[:, 0], Y[:, 1], E, lw=0.3, color=INK)
    ax.axhline(0.0, color=C2, lw=0.9, ls="--")  # the marking line
    ax.set(aspect="equal", ylabel="y (mm)")
axs[1].set_xlabel("x (mm)")
panel_labels(axs)
fig.savefig(ROOT / "figs" / "rivara_demo.pdf")
