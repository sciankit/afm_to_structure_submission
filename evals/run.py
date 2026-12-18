"""Run the experiment 12 checks without calling Claude and write a report to evals/results/<time>/.

    .venv/bin/python -I evals/run.py                      # all checks
    .venv/bin/python -I evals/run.py --only known_prompts # one check

  input          T0  every raw file is in input/ once, with the bytes listed in manifest.json
                     (needs the raw data and scripts/exp12_build_input.py)
  known_prompts  T9  known-molecule prompts name only the elements, never the truth; a prompt with the truth is refused
                     (needs `scripts/exp12_run.py process known` first; no Claude call, no simulation)

T1 (ingest against experiment 09) and T2 (bond recall against experiment 11 truth poses) need outputs of the research
repository that are not shipped here; their recorded results are in experiments/12_ridge_agent_loop/processing/T1.json
and T2.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, Result  # noqa: E402
import checks_exp12 as C  # noqa: E402

CALLS = {"input": C.input_manifest, "known_prompts": C.known_prompts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated check names: " + ", ".join(CALLS))
    a = ap.parse_args()
    names = [n for n in CALLS if not a.only or n in a.only.split(",")]
    out = ROOT / "evals/results" / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    results: list[Result] = []
    for n in names:
        t = time.time()
        print(f"== {n}", flush=True)
        try:
            r = CALLS[n]()
        except Exception as e:
            r = Result(n, "FAIL", "error", "runs", f"{type(e).__name__}: {e}")
            traceback.print_exc()
        r.data["seconds"] = round(time.time() - t, 1)
        print(f"   {r.status:4s} {r.value}  ({r.data['seconds']} s)", flush=True)
        results.append(r)
    json.dump([asdict(x) for x in results], open(out / "results.json", "w"), indent=1, default=float)
    lines = [f"# Eval report {out.name}", "", "| Check | Status | Value | Expected |", "|---|---|---|---|"]
    lines += [f"| {r.check} | {r.status} | {r.value} | {r.expected} |" for r in results]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(f"\nreport: {out / 'report.md'}")
    sys.exit(1 if any(r.status == "FAIL" for r in results) else 0)


if __name__ == "__main__":
    main()
