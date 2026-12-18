"""Charges-off view of the reference-molecule runs (user, 17 Dec about 20:12: "get me images like best vs truth,
evolution structure, evolution but with evaluation with charge off").

    .venv/bin/python -I scripts/exp12_noq_known_runs.py

For each of TOAT, TOAT-Cl-2Br and H2Pc, copies runs/<name>/xhigh1/ (same candidates, same agent logs) to
runs/<name>/xhigh1_noq/, replaces every candidate's V0, V4, held-out and IoU with the charges-off scores from
processing/<name>/forward_wall0.2_dfoutline_noq/ (written by scripts/exp12_noq_test.py; the charged scores are kept
under scores_forward_wall0.2_dfoutline), and runs loop_report on the copy: summary.json, evolution.png,
evolution_structures.png and best_vs_truth.png, all ranked by the charges-off V0. No Claude call, no new simulation
beyond what the cache lacks.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

OLD, NEW = "forward_wall0.2_dfoutline", "forward_wall0.2_dfoutline_noq"


def main():
    import exp12_run as X
    from exp12.forward import Forward
    for name in X.KNOWN:
        src = X.EXP / "runs" / name / "xhigh1"
        dst = X.EXP / "runs" / name / "xhigh1_noq"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src / "claude", dst / "claude")
        R = json.load(open(src / "run.json"))
        F = Forward(name, R["wall_k"], df_outline=R["v3"], noq=True)
        for cid, r in R["population"].items():
            rec = F(r["smiles"])
            r["scores_" + OLD] = {k: r.get(k) for k in ("V0", "V4", "held_out", "iou")}
            r.update(V0=rec["V0"]["score"], V4=rec["V4"]["score"], held_out=rec["V0"]["held_out"], iou=rec["iou"])
            print(name, cid, r["formula"], f"{r['scores_' + OLD]['V0']:.3f} -> {r['V0']:.3f}", flush=True)
        R.update(forward_dir=NEW, noq=True, note="copy of xhigh1 rescored with the charges-off evaluator")
        best = max(R["population"].values(), key=lambda r: r["V0"] if (r.get("iou") or 0) >= 0.5 else r["V0"] - 1)
        R["best_history"] = [dict(gen=0, id=best["id"], V0=best["V0"], smiles=best["smiles"], rescored=True)]
        json.dump(R, open(dst / "run.json", "w"), indent=1, default=str)
        X.loop_report(name, "xhigh1_noq")
        s = json.load(open(dst / "summary.json"))
        print(name, "best", s["top5"][0]["id"], s["top5"][0]["formula"], s["top5"][0]["V0"], "| truth rank",
              s.get("truth_rank"), "of", s.get("n_ranked"), "| verdict", s.get("verdict"), flush=True)


if __name__ == "__main__":
    main()
