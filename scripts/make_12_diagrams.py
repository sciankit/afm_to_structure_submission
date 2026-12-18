"""Experiment 12 diagrams (user, 17 Dec about 16:15: four images, workflow, bond-ridge logic, forward pass, GA loop).

  experiments/12_ridge_agent_loop/figures/diag1_workflow.png
  experiments/12_ridge_agent_loop/figures/diag2_bond_ridges.png   (M1 data)
  experiments/12_ridge_agent_loop/figures/diag3_forward_pass.png  (final model, charges off; TOAT truth from the charges-off cache)
  experiments/12_ridge_agent_loop/figures/diag4_ga_loop.png

Code steps black, Claude agent calls blue (one accent). Usage: .venv/bin/python -I scripts/make_12_diagrams.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import PowerNorm  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

from make_arch_fig import BLUE, FILL, INK, INK2, arrow, box, cm  # noqa: E402

EXP = ROOT / "experiments/12_ridge_agent_loop"
OUT = EXP / "figures"
raw = lambda a: a.T[::-1]                      # raw scan orientation (as the collaborator's panels)


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w * cm, h * cm))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def label(ax, x, y, s, color=INK2, size=6, **kw):
    ax.text(x, y, s, fontsize=size, color=color, ha=kw.pop("ha", "center"), va=kw.pop("va", "center"), **kw)


def curve(ax, p, q, rad, color=INK2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=color, lw=0.8,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def thumb(ax, x, y, w, h, img, **kw):
    a = ax.inset_axes([x, y, w, h], transform=ax.transData)
    a.imshow(img, **kw); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
    return a


def key(ax, x, y):
    box(ax, x, y, 0.35, 0.3, "", edge=BLUE)
    label(ax, x + 0.5, y + 0.15, "Claude agent call", ha="left")
    box(ax, x + 3.0, y, 0.35, 0.3, "", edge=INK)
    label(ax, x + 3.5, y + 0.15, "code", ha="left")


# ------------------------------------------------------------------------------------------------------ 1 workflow
def fig_workflow():
    fig, ax = canvas(18, 8.2)
    yt, ht = 4.7, 2.8
    box(ax, 0.0, yt, 2.7, ht, "Inputs", "Δf scans at\nmany heights,\ncurrent maps,\nFT-ICR formulas", fill=FILL, edge=FILL)
    box(ax, 3.3, yt, 2.7, ht, "Ingest", "find molecule,\nregister heights,\nhold out one\nplane", edge=INK)
    box(ax, 6.6, yt + 1.55, 3.0, 1.25, "Bond-ridge map", "Hessian ridges,\nmean over heights", edge=INK)
    box(ax, 6.6, yt, 3.0, 1.25, "ASD-AFM network", "atom positions", edge=INK)
    box(ax, 10.2, yt, 2.7, ht, "First guess", "ASD atoms,\nridge-checked\nbonds", edge=INK)
    box(ax, 15.3, yt, 2.7, ht, "Output", "ranked\nstructures,\nanswer overlay", fill=FILL, edge=FILL)
    arrow(ax, (2.7, yt + ht / 2), (3.3, yt + ht / 2))
    arrow(ax, (6.0, yt + ht / 2 + 0.7), (6.6, yt + 2.17))
    arrow(ax, (6.0, yt + ht / 2 - 0.7), (6.6, yt + 0.62))
    arrow(ax, (9.6, yt + 2.17), (10.2, yt + ht / 2 + 0.7))
    arrow(ax, (9.6, yt + 0.62), (10.2, yt + ht / 2 - 0.7))

    # GA loop
    yb, hb = 1.0, 2.2
    ax.add_patch(Rectangle((3.0, 0.15), 15.0, 3.55, fc="none", ec=INK2, lw=0.6, ls=(0, (3, 2))))
    label(ax, 3.15, 0.4, "GA loop, at most 10 generations", ha="left", color=INK, weight="bold")
    xs, ws = [3.3, 6.9, 10.55, 14.75], [2.6, 2.6, 3.15, 3.1]
    box(ax, xs[0], yb, ws[0], hb, "Design agent", "generation 0:\n5 phenotypes\n(SMILES)", edge=BLUE, tcolor=BLUE)
    box(ax, xs[1], yb, ws[1], hb, "Forward pass", "SMILES → Δf,\nbest pose,\nscore", edge=INK)
    box(ax, xs[2], yb, ws[2], hb, "Comparison agent", "mismatches\nby region,\nper candidate", edge=BLUE, tcolor=BLUE)
    box(ax, xs[3], yb, ws[3], hb, "Review agent", "keeps the elite;\nedit, crossover,\ngrow, jump", edge=BLUE, tcolor=BLUE)
    for a, b, t in ((0, 1, "5\nSMILES"), (1, 2, "scores,\nsim Δf"), (2, 3, "mismatch\nlists")):
        arrow(ax, (xs[a] + ws[a], yb + hb / 2), (xs[b], yb + hb / 2))
        label(ax, (xs[a] + ws[a] + xs[b]) / 2, yb + hb / 2 + 0.5, t, size=5.5)
    xr, xf = xs[3] + 0.8, xs[1] + ws[1] / 2
    ax.plot([xr, xr, xf], [yb, 0.55, 0.55], color=INK2, lw=0.8)
    arrow(ax, (xf, 0.55), (xf, yb))
    label(ax, (xf + xr) / 2, 0.75, "next 4 + elite", size=5.5)
    # feeds into the loop
    arrow(ax, (11.55, yt), (xs[0] + 2.0, yb + hb))
    label(ax, 8.6, 4.5, "images + atom picks", size=5.5)
    arrow(ax, (1.35, yt), (xs[0] + 0.5, yb + hb))
    label(ax, 1.3, 3.2, "formulas,\noutline size", size=5.5, ha="center")
    arrow(ax, (xs[3] + 2.3, yb + hb), (16.65, yt))
    label(ax, 17.45, 4.2, "best after\nstop", size=5.5)
    box(ax, 0.0, 0.75, 0.35, 0.3, "", edge=BLUE); label(ax, 0.5, 0.9, "Claude agent call", ha="left")
    box(ax, 0.0, 0.2, 0.35, 0.3, "", edge=INK); label(ax, 0.5, 0.35, "code", ha="left")
    fig.savefig(OUT / "diag1_workflow.png"); plt.close(fig)


# -------------------------------------------------------------------------------------------- 2 bond-ridge logic
def fig_ridges():
    from exp12 import asd, combine as cb
    from exp12.fuse import mask_of
    from afm2struct.score import highpass
    S = dict(np.load(EXP / "processing/M1/stack.npz")); px = float(S["px"]); z = np.asarray(S["z"])
    C = asd.clean_stack(S, smooth_A=0.0)
    m = mask_of(C["df"][:, :, -1], px, 2.0)
    mu = ndi.zoom(m.astype(float), 2, order=1) > 0.5
    far = int(np.argmin(np.abs(z - 0.5)))

    def per_height(j):
        a = ndi.zoom(ndi.gaussian_filter(C["df"][:, :, j], 0.15 / px), 2, order=3)
        r = cb.ridge_strength(a, px / 2, (0.35, 0.5))
        return a, np.where(mu, r / (np.percentile(r[mu], 99.5) + 1e-12), 0)

    a_close, r_close = per_height(-1)
    _, r_far = per_height(far)
    rid = np.load(EXP / "processing/M1/ridge_map.npy")
    one = S["df"][:, :, -1]
    gray = lambda a: dict(cmap="gray", vmin=np.percentile(a, 0.5), vmax=np.percentile(a, 99.5))
    hp_raw = highpass(one, 2.5 / px)
    hp_cl = highpass(a_close, 5.0 / px)
    panels = [(raw(hp_raw), gray(hp_raw), f"Δf at each height\n({len(z)} heights, registered)"),
              (raw(hp_cl), gray(hp_cl), "fill scan edges, remove\nline offsets, blur 0.15 Å,\nupsample ×2"),
              (raw(r_close), dict(cmap="magma", norm=PowerNorm(0.7, vmin=0, vmax=1)), "ridge strength −λmin\nof the Hessian,\nσ 0.35 and 0.5 Å"),
              (raw(r_far), dict(cmap="magma", norm=PowerNorm(0.7, vmin=0, vmax=1)), f"same at +{z[far]:.1f} Å;\neach height scaled\nto its 99.5th pct"),
              (raw(rid), dict(cmap="magma", norm=PowerNorm(0.7, vmin=0, vmax=1)), "mean over heights\n= bond-ridge map")]
    fig, ax = canvas(18, 6.4)
    w, gap, y0, h = 3.0, 0.75, 1.75, 4.4
    for k, (img, kw, t) in enumerate(panels):
        x = k * (w + gap)
        thumb(ax, x, y0, w, h, img, **kw)
        label(ax, x + w / 2, 1.05, t, size=6, color=INK, linespacing=1.3)
        if k < 4:
            arrow(ax, (x + w + 0.12, y0 + h / 2), (x + w + gap - 0.12, y0 + h / 2))
    H = raw(one).shape
    fig.savefig(OUT / "diag2_bond_ridges.png"); plt.close(fig)


# ------------------------------------------------------------------------------------------------- 3 forward pass
def fig_forward():
    """Forward pass of the final model (user, 17 Dec about 20:15: "Update the forward pass diagram"; the charges-off
    evaluator): no charge step, ppafm without point charges. Example: the TOAT truth, from the charges-off cache."""
    from afm2struct.score import highpass
    sys.path.insert(0, str(ROOT / "src"))
    from rdkit import Chem
    name = "TOAT"
    fwd = EXP / "processing" / name / "forward_wall0.2_dfoutline_noq"
    truth = Chem.MolToSmiles(Chem.MolFromSmiles((EXP / "input/known" / name / "ground_truth/truth.smi").read_text().split()[0]))
    idx = {Chem.MolToSmiles(Chem.MolFromSmiles(k)): v for k, v in json.load(open(fwd / "index.json")).items() if v}
    rec = idx[truth]
    d = np.load(fwd / f"{rec['key']}.npz")
    meas = np.load(EXP / "processing" / name / "ingest/planes.npz")["planes"]
    px = json.load(open(EXP / "processing" / name / "ingest/info.json"))["px_A"]
    fig, ax = canvas(18, 8.2)
    y, h, w, gap = 5.3, 2.5, 3.0, 0.75
    steps = [("SMILES", "canonical,\nRDKit check", FILL),
             ("3D conformers", "RDKit ETKDG,\n3 per molecule", "white"),
             ("Relax", "MACE-OFF23;\nsoft wall keeps\nthe core flat", "white"),
             ("Simulate Δf", "ppafm, CO tip,\nLennard-Jones,\nno point charges", "white"),
             ("Match + score", "rotate, mirror,\nshift, height;\nmasked high-pass\nNCC → V0", "white")]
    xs = [i * (w + gap) for i in range(5)]
    for x, (t, s_, f) in zip(xs, steps):
        box(ax, x, y, w, h, t, s_, fill=f, edge=FILL if f == FILL else INK)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + w, y + h / 2), (b, y + h / 2))
    xyz, Z = d["xyz"], d["Z"]
    a = ax.inset_axes([xs[1] + 0.2, 0.9, 2 * w + gap - 0.4, 3.6], transform=ax.transData)
    A = d["atoms_px"]; Wm = meas.shape[1]
    P = np.c_[A[:, 0], Wm - 1 - A[:, 1]]                 # the fitted pose, in the same orientation as the images
    D = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    for i in range(len(xyz)):
        for j in range(i + 1, len(xyz)):
            if D[i, j] < 1.75:
                a.plot(P[[i, j], 0], P[[i, j], 1], color=INK, lw=1.0)
    col = {6: INK, 7: BLUE, 8: "#d9534f"}
    a.scatter(P[:, 0], P[:, 1], s=10, c=[col.get(int(q), INK) for q in Z], zorder=3)
    a.set_aspect("equal"); a.invert_yaxis(); a.axis("off")
    hs, hm = highpass(d["sim"][:, :, -1], 2.5 / px), highpass(meas[:, :, -1], 2.5 / px)
    for x, im in ((xs[3], hs), (xs[4], hm)):
        v = np.percentile(np.abs(im), 99.5)
        thumb(ax, x - 0.1, 0.9, w + 0.2, 3.6, raw(im), cmap="gray", vmin=-v, vmax=v)
    label(ax, xs[1] + w + gap / 2, 0.45, "TOAT, heavy atoms at the fitted pose")
    label(ax, xs[3] + w / 2, 0.45, "simulated, at best pose")
    label(ax, xs[4] + w / 2, 0.45, f"measured TOAT, V0 {rec['V0']['score']:.2f}")
    for x in (xs[1] + w + gap / 2, xs[3] + w / 2, xs[4] + w / 2):
        ax.plot([x, x], [y - 0.1, 4.6], color=FILL, lw=0.8)
    fig.savefig(OUT / "diag3_forward_pass.png"); plt.close(fig)


def fig_loop():
    fig, ax = canvas(18, 8.6)
    ya, yc, h, w = 5.3, 1.5, 2.3, 2.7          # agent lane, code lane
    for y0, t in ((ya - 0.3, "Claude agent calls"), (yc - 0.3, "code (tools)")):
        ax.add_patch(Rectangle((0.5, y0), 17.5, h + 0.6, fc="#f6f6f6", ec="none", zorder=0))
        label(ax, 0.2, y0 + (h + 0.6) / 2, t, rotation=90, color=INK2, size=6)
    A = {"design": (0.8, ya), "compare_a": (7.95, ya), "review": (12.8, ya)}
    C = {"forward": (2.6, yc), "compare_c": (6.0, yc), "rank": (10.5, yc), "validate": (15.1, yc)}
    txt = {"design": ("Design agent", "gen 0 only:\n5 seeds"),
           "forward": ("Forward pass", "RDKit check,\nsimulate, score;\n≈45 s each"),
           "compare_c": ("Compare code", "ridge skeletons,\n3×3 region table,\nimages"),
           "compare_a": ("Comparison agent", "×5 in parallel:\nmismatches\nby region"),
           "rank": ("Rank", "V0, overlap ≥ 0.5;\nkeep the elite;\nstop check"),
           "review": ("Review agent", "×1: 4 children,\nedit, crossover,\ngrow, jump"),
           "validate": ("Validate", "RDKit, no repeats,\ngrow/jump not too\nsimilar; 1 retry")}
    for k, (x, y) in {**A, **C}.items():
        ag = k in A
        box(ax, x, y, w + (0.4 if k == "compare_a" else 0), h, txt[k][0], txt[k][1], edge=BLUE if ag else INK, tcolor=BLUE if ag else INK)
    bot = lambda k, f=0.5: ({**A, **C}[k][0] + f * w, {**A, **C}[k][1])
    top = lambda k, f=0.5: ({**A, **C}[k][0] + f * w, {**A, **C}[k][1] + h)
    arrow(ax, bot("design", 0.6), top("forward", 0.3))
    arrow(ax, (C["forward"][0] + w, yc + h / 2), (C["compare_c"][0], yc + h / 2))
    arrow(ax, top("compare_c", 0.7), bot("compare_a", 0.3))
    arrow(ax, bot("compare_a", 0.7), top("rank", 0.3))
    arrow(ax, top("rank", 0.7), bot("review", 0.3))
    arrow(ax, bot("review", 0.7), top("validate", 0.3))
    for (p, q), t in (((bot("design", 0.6), top("forward", 0.3)), "SMILES"), ((top("compare_c", 0.7), bot("compare_a", 0.3)), "images,\ntable"),
                      ((bot("compare_a", 0.7), top("rank", 0.3)), "mismatch\nlists"), ((top("rank", 0.7), bot("review", 0.3)), "population,\nscores"),
                      ((bot("review", 0.7), top("validate", 0.3)), "4 SMILES")):
        label(ax, (p[0] + q[0]) / 2 + 0.25, (p[1] + q[1]) / 2, t, size=5.5, ha="left", color=INK)
    xv, xf = C["validate"][0] + w / 2, C["forward"][0] + w / 2
    ax.plot([xv, xv, xf], [yc, 0.65, 0.65], color=INK2, lw=0.8)
    arrow(ax, (xf, 0.65), (xf, yc))
    label(ax, (xf + xv) / 2, 0.35, "next generation: 4 new + elite", size=6, color=INK)
    label(ax, 14.15, yc + h / 2, "stop: 10 gens,\nno gain in 3,\nor $10", size=5.5, color=INK)
    fig.savefig(OUT / "diag4_ga_loop.png"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or ["1", "2", "3", "4"]
    for k, f in (("1", fig_workflow), ("2", fig_ridges), ("3", fig_forward), ("4", fig_loop)):
        if k in which:
            f(); print("ok", k, flush=True)
