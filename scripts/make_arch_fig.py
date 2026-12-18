"""Architecture diagram of the baseline search (figs/arch_baseline.png).

Usage: .venv/bin/python scripts/make_arch_fig.py
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path("experiments/03_baseline_bench_simulated/figs")
BLUE, GRAY, INK, INK2, FILL = "#257de0", "#b3b3b3", "#191919", "#666666", "#f1f1f1"
cm = 1 / 2.54
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 7, "savefig.dpi": 300, "savefig.bbox": "tight"})


def box(ax, x, y, w, h, title, sub="", edge=INK, fill="white", dashed=False, tcolor=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fill, ec=edge,
                                lw=0.8, ls=(0, (3, 2)) if dashed else "-"))
    if sub:
        ax.text(x + w / 2, y + h - 0.33, title, ha="center", va="center", fontsize=7, color=tcolor, weight="bold")
        ax.text(x + w / 2, y + (h - 0.6) / 2, sub, ha="center", va="center", fontsize=6, color=INK2,
                linespacing=1.3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=7, color=tcolor, weight="bold")


def arrow(ax, p, q, color=INK2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=color, lw=0.8,
                                 shrinkA=0, shrinkB=0))


def main():
    fig, ax = plt.subplots(figsize=(18 * cm, 8.8 * cm))
    ax.set_xlim(0, 17.6); ax.set_ylim(0, 8.6); ax.axis("off")
    top, th = 4.8, 1.5                       # search row
    bot, bh = 0.9, 2.3                       # evaluator row

    # search row, left to right
    box(ax, 3.4, top, 3.0, th, "Beam", "4 best candidates\nso far", edge=BLUE)
    box(ax, 7.1, top, 4.3, th, "Proposer", "6 random single edits: replace,\nadd, remove, move, 2-switch", edge=BLUE)
    box(ax, 12.1, top, 5.4, th, "Filters", "plausible flat aromatic;\nformula on the list", edge=BLUE)
    arrow(ax, (6.4, top + th / 2), (7.1, top + th / 2), BLUE)
    arrow(ax, (11.4, top + th / 2), (12.1, top + th / 2), BLUE)

    # evaluator row, right to left
    w, gap = 2.45, 0.32
    xs = [3.4 + i * (w + gap) for i in range(5)]           # Match, Simulate, Charges, Relax, Conformers
    steps = [("Match", "high-pass NCC\nover rotation,\nmirror, shift, height"),
             ("Simulate \u0394f", "ppafm, CO tip,\nboth faces,\n26 heights"),
             ("Charges", "GFN2-xTB\n(tblite)"),
             ("Relax", "MACE-OFF;\na soft wall keeps\nthe core flat"),
             ("3D conformers", "RDKit ETKDG\n+ MMFF,\n3 per candidate")]
    for x, (t_, s) in zip(xs, steps):
        box(ax, x, bot, w, bh, t_, s)
    for a, b in zip(xs[1:], xs[:-1]):
        arrow(ax, (a, bot + bh / 2), (b + w, bot + bh / 2))

    # loop arrows
    xc = xs[4] + w / 2
    arrow(ax, (xc, top), (xc, bot + bh), BLUE)
    ax.text(xc + 0.15, (top + bot + bh) / 2, "new SMILES", fontsize=6, color=BLUE, va="center")
    xm = xs[0] + w / 2
    arrow(ax, (xm, bot + bh), (xm, top), BLUE)
    ax.text(xm + 0.15, (top + bot + bh) / 2, "score", fontsize=6, color=BLUE, va="center")
    ax.text((xm + xc) / 2, (top + bot + bh) / 2, "Search loop: repeat until 40 simulations",
            fontsize=7, color=BLUE, ha="center", va="center", weight="bold")
    ax.text((xs[0] + xs[4] + w) / 2, 0.45, "Evaluator: one candidate takes about 3\u201315 s",
            fontsize=7, color=INK, ha="center", va="center", weight="bold")

    # inputs on the left, formula list and output on top
    box(ax, 0.0, top, 2.8, th, "Seed structures", "SMILES", fill=FILL, edge=FILL)
    arrow(ax, (2.8, top + th / 2), (3.4, top + th / 2))
    box(ax, 0.0, bot + 0.75, 2.8, 1.55, "Measured \u0394f", "4 constant-height\nplanes", fill=FILL, edge=FILL)
    arrow(ax, (2.8, bot + 1.5), (3.4, bot + 1.5))
    box(ax, 0.0, 0.1, 2.8, 1.25, "Current (I) map", "not used yet", edge=GRAY, dashed=True, tcolor=INK2)
    box(ax, 12.1, 7.0, 5.4, 1.2, "Formula list", "FT-ICR mass spectrometry", fill=FILL, edge=FILL)
    arrow(ax, (14.8, 7.0), (14.8, top + th))
    box(ax, 3.4, 7.0, 3.0, 1.2, "Output", "ranked candidates", fill=FILL, edge=FILL)
    arrow(ax, (4.9, top + th), (4.9, 7.0))
    fig.savefig(OUT / "arch_baseline.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
