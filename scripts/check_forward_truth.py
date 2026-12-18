"""Reproduce check: score a reference structure with the forward pass from scratch (about 1 min of CPU).

    .venv/bin/python -I scripts/check_forward_truth.py [TOAT|TOAT-Cl-2Br|H2Pc]

Expected V0 with the final model (wall 0.2 eV/A^2, Δf outline, no point charges): TOAT 0.853, TOAT-Cl-2Br 0.824,
H2Pc 0.842 (experiments/12_ridge_agent_loop/score_tests/noq_summary.json). Needs `scripts/exp12_run.py process known` first.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

EXPECTED = {"TOAT": 0.853, "TOAT-Cl-2Br": 0.824, "H2Pc": 0.842}


def main():
    from exp12 import INPUT
    from exp12.forward import Forward
    name = sys.argv[1] if len(sys.argv) > 1 else "TOAT"
    smi = (INPUT / "known" / name / "ground_truth" / "truth.smi").read_text().split()[0]
    rec = Forward(name, 0.2, df_outline=True, noq=True)(smi)
    v0 = rec["V0"]["score"]
    ok = abs(v0 - EXPECTED[name]) <= 0.005
    print(f"{name} truth {rec['formula']} V0 {v0:.4f} (expected {EXPECTED[name]}) iou {rec['iou']:.3f} -> {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
