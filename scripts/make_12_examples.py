"""Example results for the README: the best candidate of the final runs on M1, M4 and M3, drawn on the measured
closest Δf height at its fitted pose, next to its structure. No paper structure is shown (paper figures stay private).

    .venv/bin/python -I scripts/make_12_examples.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import Draw  # noqa: E402

from afm2struct.score import highpass  # noqa: E402
from exp12 import EXP  # noqa: E402

RDLogger.DisableLog("rdApp.*")
PROC = EXP / "processing"
RUNS = [("M1", "run3"), ("M4", "run1_noq"), ("M3", "run1_noq")]
COL = {6: "#35c4e8", 7: "#4a7bd1", 8: "#e15759"}
cm = 1 / 2.54
plt.rcParams.update({"font.family": "sans-serif", "font.size": 7})


def best_of(R):
    key = lambda r: r["V0"] if (r.get("iou") or 0) >= 0.5 else r["V0"] - 1
    return max(R["population"].values(), key=key)


def main():
    fig, ax = plt.subplots(len(RUNS), 2, figsize=(12 * cm, 5.2 * len(RUNS) * cm))
    for row, (name, run) in enumerate(RUNS):
        R = json.load(open(EXP / "runs" / name / run / "run.json"))
        best = best_of(R)
        fdir = PROC / name / R.get("forward_dir", "forward")
        F = json.load(open(fdir / "index.json"))[best["smiles"]]
        z = np.load(fdir / f"{F['key']}.npz")
        planes = np.load(PROC / name / "ingest/planes.npz")["planes"]
        px = json.load(open(PROC / name / "ingest/info.json"))["px_A"]
        h = highpass(planes[:, :, -1], 2.5 / px)
        a, b = ax[row]
        a.imshow(h.T[::-1], cmap="gray", vmin=np.percentile(h, 0.5), vmax=np.percentile(h, 99.5))
        A = z["atoms_px"]; W = h.shape[1]
        X = np.c_[A[:, 0], W - 1 - A[:, 1]]
        D = np.linalg.norm(z["xyz"][:, None, :] - z["xyz"][None, :, :], axis=-1)
        for i in range(len(A)):
            for j in range(i + 1, len(A)):
                if D[i, j] < 1.75:
                    a.plot(X[[i, j], 0], X[[i, j], 1], color="#35c4e8", lw=0.8)
        a.scatter(X[:, 0], X[:, 1], s=5, c=[COL.get(int(q), "#ff00ff") for q in z["Z"]], zorder=3)
        b.imshow(Draw.MolToImage(Chem.MolFromSmiles(best["smiles"]), size=(500, 400)))
        a.set_ylabel(name, fontsize=9, fontweight="bold", rotation=0, labelpad=14, va="center")
        b.set_xlabel(f"{best['formula']}, V0 {best['V0']:.3f}", fontsize=7)
        for x in (a, b):
            x.set_xticks([]); x.set_yticks([])
            for s_ in x.spines.values():
                s_.set_visible(False)
    out = EXP / "figures" / "meteorite_best.png"
    fig.tight_layout(); fig.savefig(out, dpi=250, bbox_inches="tight"); plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
