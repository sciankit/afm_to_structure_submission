"""Experiment 12 checks (plan 2.7 of experiments/12_ridge_agent_loop/README.md). Each one recomputes its test from the
saved outputs; none calls Claude.

  exp12.input_manifest    T0: every raw file of the 17 molecules is in input/ once, with the same bytes
  exp12.ingest_m7         T1: P1 on M7 picks the 09 scans and scores the 09 answer within 0.02
  exp12.fusion_bonds      T2: bond recall and precision of the ridge skeletons on the known molecules
  exp12.known_prompts     T9: known-molecule loop prompts name only the elements, never the truth; effort reaches run_agent
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from common import Result  # noqa: E402
import exp12_run as X  # noqa: E402


def input_manifest() -> Result:
    r = X.t0()
    return Result("exp12.input_manifest", r["T0"], f"{r['n_files']} files; {len(r['sha_mismatch'])} sha mismatches; "
                  f"{len(r['missing_raw'])} raw files missing; {r['duplicate_paths']} duplicates",
                  "every raw file once, same sha256", "", dict(r))


def ingest_m7() -> Result:
    r = X.t1()
    return Result("exp12.ingest_m7", r["T1"], f"scans {r['scans']} (09 {r['scans_09']}); score {r['score']} vs {r['score_09']}",
                  "same five scans; |score - 09| <= 0.02", "", dict(r))


def fusion_bonds() -> Result:
    r = X.t2()
    t = r["T2"]
    st = {"PASS": "PASS", "FAIL": "FAIL"}.get(t["status"], "WARN")
    detail = "; ".join(f"{n}: F0 {r[n]['F0']['recall']}/{r[n]['F0']['precision']}, F1 {r[n]['F1']['recall']}/{r[n]['F1']['precision']}, "
                       f"F2 {r[n]['F2']['recall']}/{r[n]['F2']['precision']}" for n in t["scored"])
    return Result("exp12.fusion_bonds", st, f"F2 passing on {len(t['passing'])} of {len(t['scored'])}; F2 not worse than F0: {t['no_worse_than_F0']}",
                  "F2 recall >= 0.8 and precision >= 0.7 on at least 2 of 3; not worse than F0 on any", "recall/precision " + detail, dict(r))


def known_prompts() -> Result:
    """T9 (user, 17 Dec about 18:35, known-molecule loop with Opus 5.5 xhigh, "Elements only, no size"): for each
    known molecule the seed and review prompts name only its elements, carry no FT-ICR list, no meteorite or Cu(111)
    wording, no truth SMILES, formula or name, and the effort setting reaches run_agent. A prompt with the truth
    SMILES injected must be refused. Fake backend: no Claude call, no simulation."""
    import asyncio
    import json as _j
    import exp12.loop as LP
    seen = []

    async def fake_run_agent(agent, content, **kw):
        seen.append(dict(agent=agent.name, texts=[c for c in content if isinstance(c, str)],
                         system=kw["instructions"], effort=kw.get("effort")))
        raise StopAsyncIteration

    orig = LP.run_agent
    LP.run_agent = fake_run_agent
    rows, bad = {}, []
    try:
        for name in X.KNOWN:
            seen.clear()
            L = LP.Loop(name, "t9_check", backend="api", v3=True, effort="xhigh")
            L.dir.rmdir() if L.dir.exists() and not any(L.dir.iterdir()) else None
            for coro in (L.seeds(),):
                try:
                    asyncio.run(coro)
                except StopAsyncIteration:
                    pass
            L.pop = {"g0c1": dict(id="g0c1", gen=0, smiles="c1ccc2ccccc2c1", formula="C10H8", rings=[6, 6], on_list=False,
                                  V0=0.5, V4=0.5, iou=0.8, comparison=dict(summary="s", mismatches=[]))}
            try:
                asyncio.run(L.review(0))
            except StopAsyncIteration:
                pass
            T = L.known
            els = ", ".join(T["elements"])
            for s in seen:
                text = s["system"] + " " + " ".join(s["texts"])
                checks = {"elements named": f"only these elements: {els}" in text,
                          "no FT-ICR list": "FT-ICR" not in text and "Formula list" not in text,
                          "no meteorite": "meteorite" not in text and "Cu(111)" not in text,
                          "no truth": not any(w in text for w in T["forbidden"]),
                          "effort xhigh": s["effort"] == "xhigh"}
                rows[f"{name}/{s['agent']}"] = checks
                bad += [f"{name}/{s['agent']}: {k}" for k, v in checks.items() if not v]
            try:                                        # negative control: the guard must refuse the truth
                LP.check_prompt(["x " + T["smiles"]], T["forbidden"])
                bad.append(f"{name}: truth SMILES not refused")
            except RuntimeError:
                pass
    finally:
        LP.run_agent = orig
    n = len(rows)
    return Result("exp12.known_prompts", "PASS" if not bad and n == 2 * len(X.KNOWN) else "FAIL",
                  f"{n} prompts checked on {len(X.KNOWN)} known molecules; {len(bad)} problems",
                  "elements only, no list, no meteorite wording, no truth, effort xhigh; truth injection refused",
                  "; ".join(bad), dict(rows=rows))
