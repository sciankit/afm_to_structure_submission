"""Score the best M1 structures of runs 1, 2 and 4 (and run 4's top 3) with the charges-off evaluator, in the run 3
setting (wall 0.2 eV/A^2, Δf outline), so the M1 results can be reported on the final score. Cache shared with run 3.

    .venv/bin/python -I scripts/exp12_noq_m1_best.py
Writes experiments/12_ridge_agent_loop/score_tests/noq_m1_best.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]


def main():
    from exp12 import EXP
    from exp12.forward import Forward
    F = Forward("M1", 0.2, df_outline=True, noq=True)
    out = {}
    for run, n in (("run1", 1), ("run2", 1), ("run4", 3)):
        S = json.load(open(EXP / "runs/M1" / run / "summary.json"))
        for t in S["top5"][:n]:
            rec = F(t["smiles"])
            out[f"{run}/{t['id']}"] = dict(formula=t["formula"], smiles=t["smiles"], V0_charged=t["V0"],
                                           V0=rec["V0"]["score"], per_plane=rec["V0"]["per_plane"], iou=rec["iou"])
            print(run, t["id"], t["formula"], t["V0"], "->", rec["V0"]["score"], flush=True)
            json.dump(out, open(EXP / "score_tests/noq_m1_best.json", "w"), indent=1)


if __name__ == "__main__":
    main()
