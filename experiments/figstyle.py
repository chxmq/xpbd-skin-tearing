"""One matplotlib style for every figure: importing this module applies it.

Draw each figure at its final width (W1 one column, W2 two columns) with
layout="constrained" and save it untrimmed, so sizes in the PDF are the printed sizes: 8 pt text,
7 pt legends and sub/superscripts, nothing smaller. No bbox="tight" here: the crop changes the width.
"""
import matplotlib._mathtext as _mathtext
import matplotlib.pyplot as plt

W1, W2 = 3.36, 6.99  # figure widths in inches: one and two columns
# categorical slots 1-3 of the validated reference palette (all-pairs safe); text stays in text inks
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.size": 8, "legend.fontsize": 7, "font.family": "serif",
                     "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],  # Times-compatible
                     "mathtext.fontset": "stix", "pdf.fonttype": 42,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.linewidth": 0.6, "lines.linewidth": 1.4, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300})
# sub/superscripts of 8 pt text print at 7 pt (the default 0.7 gives 5.6 pt)
# shortcut: private matplotlib constant, a no-op if a release renames it; then check script sizes again
_mathtext.SHRINK_FACTOR = 0.875


def panel_labels(axs, letters="abcdefgh"):
    """(a), (b), ... centred below each panel, as a last line of its x label."""
    for ax, s in zip(axs, letters):
        ax.set_xlabel("\n".join(filter(None, [ax.get_xlabel(), f"({s})"])), linespacing=1.5)
    axs[0].figure.align_xlabels(axs)
