"""Figures for the charges-off score test (experiment 12, step 6; user, 17 Dec about 20:00: "show me figures").

    .venv/bin/python -I scripts/exp12_noq_figs.py

Reads the forward caches with and without electrostatics (processing/<name>/forward_wall0.2_dfoutline[_noq]/index.json)
for the generation-0 pools plus the truth. Writes to experiments/12_ridge_agent_loop/score_tests/:
  noq_slope.png   V0 of every candidate with charges on and off; truth in colour, decoys grey
  noq_planes.png  TOAT: measured planes and the truth simulated with and without charges, high-passed as the score sees them
  noq_planes_<name>.png  the same for TOAT-Cl-2Br and H2Pc
Candidates not yet in the charges-off cache (the test may still be running) are left out.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from exp12 import EXP, INPUT  # noqa: E402

PROC = EXP / "processing"
OUT = EXP / "score_tests"
ON, OFF = "forward_wall0.2_dfoutline", "forward_wall0.2_dfoutline_noq"
CM = 1 / 2.54
TRUTH_C, DECOY_C = "#e8743b", "#b5b5b5"
matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def canon(smi):
    from rdkit import Chem
    return Chem.MolToSmiles(Chem.MolFromSmiles(smi))


def pools():
    out = {}
    for name in ("TOAT", "TOAT-Cl-2Br", "H2Pc"):
        truth = canon((INPUT / "known" / name / "ground_truth" / "truth.smi").read_text().split()[0])
        run = json.load(open(EXP / "runs" / name / "xhigh1" / "run.json"))
        smis = {canon(r["smiles"]) for r in run["population"].values() if r["gen"] == 0} | {truth}
        on = {canon(s): v for s, v in json.load(open(PROC / name / ON / "index.json")).items() if v}
        off_f = PROC / name / OFF / "index.json"
        off = {canon(s): v for s, v in json.load(open(off_f)).items() if v} if off_f.exists() else {}
        rows = [dict(smiles=s, formula=on[s]["formula"], truth=s == truth, on=on[s]["V0"]["score"],
                     off=off[s]["V0"]["score"], pp_on=on[s]["V0"]["per_plane"], pp_off=off[s]["V0"]["per_plane"])
                for s in smis if s in on and s in off]
        out[name] = dict(rows=rows, n_pool=len(smis), complete=all(s in off for s in smis))
    return out


def rank(rows, k):
    t = next((r for r in rows if r["truth"]), None)
    return None if t is None else 1 + sum(r[k] > t[k] for r in rows)


def slope(P):
    names = [n for n in P if P[n]["complete"]]
    fig, ax = plt.subplots(1, len(names), figsize=(4.2 * len(names) * CM, 5.6 * CM), sharey=True, squeeze=False)
    for a, n in zip(ax[0], names):
        rows = sorted(P[n]["rows"], key=lambda r: r["truth"])          # truth drawn last, on top
        for r in rows:
            c, lw, z = (TRUTH_C, 1.8, 3) if r["truth"] else (DECOY_C, 1.0, 2)
            a.plot([0, 1], [r["on"], r["off"]], "-o", color=c, lw=lw, ms=3.2, zorder=z)
        t = next(r for r in rows if r["truth"])
        a.text(1.08, t["off"], f"truth, rank {rank(rows, 'off')}", color="#333333", fontsize=6.5, va="center")
        a.text(-0.08, t["on"], f"rank {rank(rows, 'on')}", color="#333333", fontsize=6.5, va="center", ha="right")
        a.set_xticks([0, 1]); a.set_xticklabels(["charges on", "charges off"])
        a.set_xlim(-0.45, 1.55); a.set_title(n, fontsize=7.5)
    ax[0][0].set_ylabel("Score (V0)")
    ax[0][0].set_ylim(0.5, 0.9); ax[0][0].set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "noq_slope.png"); plt.close(fig)
    return names


def planes_fig(name="TOAT"):
    from afm2struct.score import highpass
    truth = canon((INPUT / "known" / name / "ground_truth" / "truth.smi").read_text().split()[0])
    px = json.load(open(PROC / name / "ingest/info.json"))["px_A"]
    meas = np.load(PROC / name / "ingest/planes.npz")["planes"]
    rows = [("measured", meas, None)]
    for lab, d in (("charges on", ON), ("charges off", OFF)):
        idx = {canon(s): v for s, v in json.load(open(PROC / name / d / "index.json")).items() if v}
        e = idx[truth]
        rows.append((lab, np.load(PROC / name / d / f"{e['key']}.npz")["sim"], e["V0"]["per_plane"]))
    offs = json.load(open(PROC / name / "ingest/info.json"))["z_offsets_A"]
    fig, ax = plt.subplots(3, 4, figsize=(11 * CM, 8.6 * CM))
    for i, (lab, st, pp) in enumerate(rows):
        for j in range(4):
            h = highpass(st[:, :, j], 2.5 / px); v = np.percentile(np.abs(h), 99.5)
            a = ax[i, j]
            a.imshow(h.T[::-1], cmap="gray", vmin=-v, vmax=v)
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
            if pp is not None:
                a.set_xlabel(f"{pp[j]:.2f}", fontsize=6.5, labelpad=1.5)
            if i == 0:
                a.set_title(f"+{offs[j]:.1f} Å", fontsize=7)
        ax[i, 0].set_ylabel(lab, fontsize=7)
    fig.tight_layout(h_pad=0.4, w_pad=0.2)
    fig.savefig(OUT / ("noq_planes.png" if name == "TOAT" else f"noq_planes_{name}.png")); plt.close(fig)


def main():
    P = pools()
    names = slope(P)
    for n in P:
        if P[n]["complete"]:
            planes_fig(n)
    summ = {n: dict(n_scored=len(P[n]["rows"]), n_pool=P[n]["n_pool"], complete=P[n]["complete"],
                    truth_rank_on=rank(P[n]["rows"], "on"), truth_rank_off=rank(P[n]["rows"], "off"),
                    rows=[{k: r[k] for k in ("formula", "truth", "on", "off", "pp_on", "pp_off")} for r in P[n]["rows"]])
            for n in P}
    json.dump(summ, open(OUT / "noq_summary.json", "w"), indent=1)
    for n, s in summ.items():
        print(n, f"{s['n_scored']}/{s['n_pool']} scored", "rank on", s["truth_rank_on"], "off", s["truth_rank_off"])
    print("plotted:", names)


if __name__ == "__main__":
    main()
