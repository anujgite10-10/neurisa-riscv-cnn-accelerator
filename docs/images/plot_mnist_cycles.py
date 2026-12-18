"""NeurISA: cycles per MNIST inference in three modes and two CPU configurations.

Writes neurisa_mnist_cycles.png next to this script. Data: per-inference averages
over 20 digits from docs/results/mnist_board.log and
docs/results/mnist_fast_multiplier.log.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

CYCLES = {  # software, custom instructions, CNN accelerator
    "Bit-serial multiplier (board)": (10_429_858, 5_649_556, 548_044),
    "DSP multiplier": (5_008_330, 5_431_936, 547_672),
}
MODES = ("Software", "Custom instructions", "CNN accelerator")
COLORS = ("#0072BD", "#D95319", "#7E2F8E")  # MATLAB default colors 1, 2 and 4
TEXT = "#1f2328"
GRID = "#d0d7de"

installed = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = "Liberation Sans" if "Liberation Sans" in installed else "DejaVu Sans"
plt.rcParams["text.color"] = TEXT
plt.rcParams["axes.labelcolor"] = TEXT
plt.rcParams["xtick.color"] = TEXT
plt.rcParams["ytick.color"] = TEXT

fig, ax = plt.subplots(figsize=(10, 5.2), dpi=200)
groups = list(CYCLES)
offsets = (-0.25, 0.0, 0.25)
width = 0.22

for k, (mode, color) in enumerate(zip(MODES, COLORS)):
    xs = [g + offsets[k] for g in range(len(groups))]
    ys = [CYCLES[name][k] / 1e6 for name in groups]
    ax.bar(xs, ys, width, color=color, edgecolor="black", linewidth=0.5, label=mode, zorder=3)
    for x, y, name in zip(xs, ys, groups):
        ax.text(x, y + 0.15, f"{y:.2f} M", ha="center", va="bottom", fontsize=11)
        if k > 0:
            speedup = CYCLES[name][0] / CYCLES[name][k]
            ax.text(x, y + 0.72, f"{speedup:.2f}×", ha="center", va="bottom", fontsize=11,
                    fontweight="bold" if k == 2 else "normal")

ax.set_xticks(range(len(groups)), groups, fontsize=11)
ax.set_xlim(-0.5, len(groups) - 0.5)
ax.set_ylim(0, 12.5)
ax.tick_params(axis="both", direction="in", labelsize=11)
ax.tick_params(axis="x", length=0)
ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
ax.set_axisbelow(True)
for spine in ax.spines.values():
    spine.set_color("#57606a")
    spine.set_linewidth(0.8)
ax.set_ylabel("Cycles per inference (millions)", fontsize=11)
ax.set_title("MNIST inference on NEORV32", fontsize=13, fontweight="bold", pad=10)
ax.legend(loc="upper right", fontsize=10.5, frameon=True, fancybox=False, edgecolor="#57606a")

fig.tight_layout()
fig.savefig(Path(__file__).with_name("neurisa_mnist_cycles.png"), facecolor="white")
