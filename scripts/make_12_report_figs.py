"""Figures for the 2-page report and the 6-slide deck (experiment 12). No paper figures are used.

    .venv/bin/python -I scripts/make_12_report_figs.py

Writes submission/figs/:
  fig_data.png         M1 input: Δf at three heights and the current map (slide 2)
  fig_first_guess.png  first guess on the three known molecules and the M1 bond-ridge map (report Fig. 2, slide 3)
  fig_m1_runs.png      M1 loop: best score per generation for each run (report Fig. 3a, slide 5)
  fig_m1_best.png      M1 loop: best structure of each run at its pose on the measured Δf (report Fig. 3b, slide 5)
  fig_numbers.json     the numbers plotted
Runs without a run.json yet are skipped.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import PowerNorm  # noqa: E402

from exp12 import EXP  # noqa: E402

PROC = EXP / "processing"
OUT = ROOT / "submission" / "figs"
CM = 1 / 2.54
CYAN = "#35c4e8"
RUNS = [  # run, label, colour (runs 1 and 2 are context, 3 and 4 are the Opus / Fable comparison)
    ("run1", "run 1, Opus", "#9a9a9a"),
    ("run2", "run 2, Opus", "#c4c4c4"),
    ("run3", "run 3, Opus", "#257de0"),
    ("run4", "run 4, Fable", "#f47230"),
]
matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def raw(a):
    """09 orientation to raw scan orientation (as the paper and the collaborator show the images)."""
    return a.T[::-1]


def bare(a):
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)


def crop_box(mask, pad):
    r, c = np.where(mask)
    return max(r.min() - pad, 0), r.max() + pad, max(c.min() - pad, 0), c.max() + pad


def fig_data():
    from afm2struct.score import highpass
    from exp12 import asd
    S = dict(np.load(PROC / "M1" / "stack.npz")); px = float(S["px"]); z = S["z"]
    cl = asd.clean_stack(S)["df"]
    picks = [int(np.argmin(abs(z - h))) for h in (1.0, 0.4, 0.0)]
    fig, ax = plt.subplots(1, 4, figsize=(17 * CM, 5.6 * CM))
    for k, j in enumerate(picks):
        h = raw(highpass(cl[:, :, j], 2.5 / px)); v = np.percentile(abs(h), 99.5)
        ax[k].imshow(h, cmap="gray", vmin=-v, vmax=v)
        ax[k].set_title(f"Δf, +{z[j]:.1f} Å", fontsize=8)
    cur = raw(S["cur"][:, :, -1]); lo, hi = np.percentile(cur, [1, 99.5])
    ax[3].imshow(cur, cmap="gray_r", vmin=lo, vmax=hi); ax[3].set_title("current, +0.0 Å", fontsize=8)
    H = cur.shape[0]
    ax[0].plot([8, 8 + 5 / px], [H - 10] * 2, color="white", lw=2)
    for a in ax:
        bare(a)
    fig.savefig(OUT / "fig_data.png", dpi=250); plt.close(fig)


def fig_first_guess(nums):
    from afm2struct.score import highpass
    from exp12 import asd
    names = ["TOAT", "TOAT-Cl-2Br", "H2Pc", "M1"]
    fig, ax = plt.subplots(1, 4, figsize=(17.8 * CM, 5.2 * CM), gridspec_kw=dict(width_ratios=[1, 1, 1, 0.82]))
    for k, n in enumerate(names):
        S = dict(np.load(PROC / n / "stack.npz")); px = float(S["px"])
        cl = highpass(asd.clean_stack(S)["df"][:, :, -1], 2.5 / px); H, W = cl.shape
        res = json.load(open(PROC / n / "first_guess.json"))
        nums.setdefault("first_guess", {})[n] = dict(n_atoms=res["n_atoms"], n_bonds=res["n_bonds"], eval=res.get("eval"),
                                                    asd_only=res["asd_only"])
        P = np.array(res["atoms_px"]).reshape(-1, 2); X = np.c_[P[:, 0], W - 1 - P[:, 1]]
        a = ax[k]
        if n == "M1":                                   # the bond-ridge map, where the meteorite's rings show
            rid = np.load(PROC / n / "ridge_map.npy"); Hz = rid.shape[0]; hz = 0.5 * (H - 1) / (Hz - 1)
            a.imshow(raw(rid), cmap="magma", norm=PowerNorm(0.7, vmin=0, vmax=1), extent=(-hz, H - 1 + hz, W - 1 + hz, -hz))
            col = "white"
        else:
            v = np.percentile(np.abs(cl), 99.5)
            a.imshow(raw(cl), cmap="gray", vmin=-v, vmax=v); col = CYAN
        for b in res["bonds"]:
            a.plot(X[list(b), 0], X[list(b), 1], color=col, lw=0.9)
        a.plot(X[:, 0], X[:, 1], "o", ms=2.2, mfc=col, mec="none")
        a.set_xlim(-0.5, H - 0.5); a.set_ylim(W - 0.5, -0.5)
        if n == "M1":                                   # crop to the molecule
            m = raw(np.load(PROC / n / "ridge_map.npy")) > 0.05
            r0, r1, c0, c1 = crop_box(m, 6)
            s = (W - 1) / (m.shape[0] - 1)
            a.set_xlim(c0 * s, c1 * s); a.set_ylim(r1 * s, r0 * s)
        a.set_title(n, fontsize=8)
        bare(a)
        if k == 0:
            a.plot([W * 0.06, W * 0.06 + 5 / px], [H * 0.93] * 2, color="white", lw=2)
    fig.tight_layout(w_pad=0.4)
    fig.savefig(OUT / "fig_first_guess.png", dpi=300); plt.close(fig)


def load_runs():
    out = []
    for run, lab, col in RUNS:
        f = EXP / "runs" / "M1" / run / "run.json"
        if f.exists():
            out.append((run, lab, col, json.load(open(f))))
    return out


def key(r):
    return r["V0"] if (r.get("iou") or 0) >= 0.5 else r["V0"] - 1


def fig_runs(runs, nums, fs=1.0, h=5.4, tag=""):
    fig, ax = plt.subplots(figsize=(8.6 * CM, h * CM))
    ends = []
    for run, lab, col, R in runs:
        pop = list(R["population"].values()); G = max(r["gen"] for r in pop)
        bs = [max(key(r) for r in pop if r["gen"] <= g) for g in range(G + 1)]
        ax.plot(range(G + 1), bs, "-o", color=col, lw=1.6, ms=3, zorder=3 if run in ("run3", "run4") else 2)
        ends.append([bs[-1], G, lab, col])
        nums.setdefault("runs", {})[run] = dict(best_so_far=[round(b, 4) for b in bs], n_candidates=len(pop),
                                                 cost_usd=R.get("cost_usd"), generations=G + 1)
    ends.sort(key=lambda e: e[0])                       # direct labels in the right margin, spread apart
    ys = [e[0] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + 0.013 * fs)
    for (y, G, lab, col), yl in zip(ends, ys):
        ax.plot([G, 9.6], [y, yl], ":", color=col, lw=0.8, zorder=1)
        ax.text(9.75, yl, lab, color="#333333", fontsize=6.5 * fs, va="center", clip_on=False)
    ax.set_xlabel("Generation"); ax.set_ylabel("Best score (V0)")
    ax.set_xlim(-0.3, 9.6); ax.set_xticks([0, 3, 6, 9])
    ax.set_ylim(0.5, 0.7); ax.set_yticks([0.5, 0.6, 0.7])
    fig.savefig(OUT / f"fig_m1_runs{tag}.png", dpi=300); plt.close(fig)


def fig_best(runs, nums, fs=1.0, hc=5.4, tag=""):
    from afm2struct.score import highpass
    planes = np.load(PROC / "M1" / "ingest/planes.npz")["planes"]
    px = json.load(open(PROC / "M1" / "ingest/info.json"))["px_A"]
    h = highpass(planes[:, :, -1], 2.5 / px); W = h.shape[1]; img = raw(h)
    v0, v1 = np.percentile(h, [0.5, 99.5])
    fig, ax = plt.subplots(1, len(runs), figsize=(4.0 * len(runs) * CM, hc * CM), squeeze=False)
    ax = ax[0]
    col = {6: CYAN, 7: "#4a7bd1", 8: "#e15759"}
    boxes = []
    for k, (run, lab, _, R) in enumerate(runs):
        best = max(R["population"].values(), key=key)
        fdir = PROC / "M1" / R.get("forward_dir", "forward")
        F = json.load(open(fdir / "index.json"))[best["smiles"]]
        z = np.load(fdir / f"{F['key']}.npz")
        A = z["atoms_px"]; X = np.c_[A[:, 0], W - 1 - A[:, 1]]
        D = np.linalg.norm(z["xyz"][:, None, :] - z["xyz"][None, :, :], axis=-1)
        a = ax[k]
        a.imshow(img, cmap="gray", vmin=v0, vmax=v1)
        for i in range(len(A)):
            for j in range(i + 1, len(A)):
                if D[i, j] < 1.75:
                    a.plot(X[[i, j], 0], X[[i, j], 1], color=CYAN, lw=0.9)
        a.scatter(X[:, 0], X[:, 1], s=5, c=[col.get(int(q), "#ff00ff") for q in z["Z"]], zorder=3, linewidths=0)
        a.set_title(lab, fontsize=7.5 * fs)
        a.set_xlabel(f"{best['formula']}, {best['V0']:.3f}", fontsize=6.5 * fs, labelpad=2)
        boxes.append(X)
        nums.setdefault("best", {})[run] = {q: best[q] for q in ("id", "V0", "V4", "held_out", "iou", "on_list", "formula", "smiles")}
        bare(a)
    m = np.abs(img) > 0  # common crop around all drawn atoms, so every panel shows the same area
    allX = np.vstack(boxes); pad = 4.0 / px
    for a in ax:
        a.set_xlim(allX[:, 0].min() - pad, allX[:, 0].max() + pad)
        a.set_ylim(allX[:, 1].max() + pad, allX[:, 1].min() - pad)
    fig.tight_layout(w_pad=0.3)
    fig.savefig(OUT / f"fig_m1_best{tag}.png", dpi=300); plt.close(fig)


def fig_ridge_m1():
    """The M1 bond-ridge map alone, for the title slide."""
    rid = raw(np.load(PROC / "M1" / "ridge_map.npy"))
    r0, r1, c0, c1 = crop_box(rid > 0.05, 6)
    fig, ax = plt.subplots(figsize=(6 * CM, 6 * CM * (r1 - r0) / (c1 - c0)))
    ax.imshow(rid[r0:r1, c0:c1], cmap="magma", norm=PowerNorm(0.7, vmin=0, vmax=1))
    bare(ax); ax.set_position([0, 0, 1, 1])
    fig.savefig(OUT / "fig_ridge_m1.png", dpi=300, bbox_inches=None, facecolor="black"); plt.close(fig)


def fig_m1_combined():
    """Report Fig. 3: the score curves (a) next to the best structures (b), same height."""
    from PIL import Image, ImageDraw, ImageFont
    a = Image.open(OUT / "fig_m1_runs.png").convert("RGB"); b = Image.open(OUT / "fig_m1_best.png").convert("RGB")
    h = max(a.height, b.height)
    a = a.resize((round(a.width * h / a.height), h)); b = b.resize((round(b.width * h / b.height), h))
    gap = 60
    c = Image.new("RGB", (a.width + gap + b.width, h + 20), "white")
    c.paste(a, (0, 20)); c.paste(b, (a.width + gap, 20))
    d = ImageDraw.Draw(c)
    try:
        f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 46)
    except OSError:
        f = ImageFont.load_default()
    d.text((0, 0), "a", fill="black", font=f); d.text((a.width + gap - 10, 0), "b", fill="black", font=f)
    c.save(OUT / "fig_m1_combined.png", dpi=(300, 300))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_ridge_m1()
    nums = {}
    fig_data()
    fig_first_guess(nums)
    runs = load_runs()
    fig_runs(runs, nums)
    fig_best(runs, nums)
    fig_m1_combined()
    shutil.copy(ROOT / "experiments/12_ridge_agent_loop/score_tests/noq_slope.png", OUT / "fig_noq_slope.png")
    shutil.copy(ROOT / "experiments/12_ridge_agent_loop/runs/TOAT/xhigh1_noq/best_vs_truth.png", OUT / "fig_toat_found.png")
    with matplotlib.rc_context({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9}):
        fig_runs(runs, {}, fs=1.45, h=7.2, tag="_slide")       # larger text for the slides
        fig_best([r for r in runs if r[0] in ("run3", "run4")], {}, fs=1.45, hc=8.0, tag="_slide")   # Opus vs Fable
    json.dump(nums, open(OUT / "fig_numbers.json", "w"), indent=1, default=float)
    print(json.dumps(nums.get("runs"), indent=1), json.dumps(nums.get("best"), indent=1))


if __name__ == "__main__":
    main()
