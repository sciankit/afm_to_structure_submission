"""Charges-off test on the known molecules (user, 17 Dec about 19:42: "yes run the charges-off test for known cases").

The absolute-Hz misfit made TOAT worse (truth last), so the suspicion is the simulation, most likely the xTB point
charges on the molecule (strong on C=O). hrafm-search uses a density model without electrostatics and called TOAT
consistent. Here the same pools (xhigh1 generation-0 candidates plus the truth) are simulated again with
SimSettings.electrostatics = False (molecule charges zeroed; geometry, tip, pose search unchanged), in their own cache
forward_wall0.2_dfoutline_noq, then V0 and the absolute-Hz variants are ranked as in exp12_abs_misfit.py.
Pass rule (fixed before running): truth first on TOAT by V0 or by A3, and no worse than the charged V0 on
TOAT-Cl-2Br and H2Pc.

Usage: OMP_NUM_THREADS=2 .venv/bin/python -I scripts/exp12_noq_test.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

EXP = ROOT / "experiments" / "12_ridge_agent_loop"
NOQ = "forward_wall0.2_dfoutline_noq"


def main():
    from exp12.forward import Forward
    from exp12.loop import known_truth
    import exp12_abs_misfit as AM
    for name in AM.KNOWN:
        F = Forward(name, 0.2, df_outline=True)
        F.s = F.ev.s = F.s.model_copy(update=dict(electrostatics=False))
        F.fine = F.fine.model_copy(update=dict(electrostatics=False))
        F.dir = F.out / NOQ
        F.dir.mkdir(exist_ok=True)
        F.index_file = F.dir / "index.json"
        F.index = json.load(open(F.index_file)) if F.index_file.exists() else {}
        R = json.load(open(EXP / "runs" / name / "xhigh1" / "run.json"))["population"]
        smis = [r["smiles"] for r in R.values()] + [known_truth(name)["smiles"]]
        for smi in dict.fromkeys(smis):
            t = time.time()
            rec = F(smi)
            print(name, rec["formula"] if rec else None, rec and rec["V0"]["score"], f"{time.time() - t:.0f} s", flush=True)
    AM.main(fwd=NOQ, tag="_noq")


if __name__ == "__main__":
    main()
