"""Absolute-Hz misfit test on the known molecules (user, 17 Dec about 19:41: "yes run the absolute Hz misfit test
for known cases"). Idea from hrafm-search (Kumar, Bansal, Petrov): fit simulated to measured Δf in Hz, so missing or
extra material leaves a residual, which the normalised V0 pattern score hides.

Pool per molecule: the generation-0 candidates of the xhigh1 loop run plus the truth, all from the forward cache
(raw ppafm Δf in Hz at the 09 pose, the same four planes as the measurement). No new simulation, no API call.
Mask: the V0 molecule mask, widened by 1.5 Å so a too-small candidate pays for the rim it leaves empty.

Variants (lower is better except V0):
  A1  RMS in Hz, offset per plane only (amplitude fixed at 1: trusts the simulated Hz scale)
  A2  RMS in Hz, one amplitude per candidate (shared by the planes) + offset per plane
  A3  hrafm-style: 0.5 x relative RMS of the raw images + 0.5 x relative RMS of the 0.3-1.5 Å band, A2 fit
  A3c A3 with the amplitude fixed to the median fitted amplitude of the pool (one tip calibration per molecule)
Pass rule (fixed before running): the truth ranks first on all three, or at least no worse than V0 on any and
first on TOAT.

Usage: .venv/bin/python -I scripts/exp12_abs_misfit.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

EXP = ROOT / "experiments" / "12_ridge_agent_loop"
KNOWN = ["TOAT", "TOAT-Cl-2Br", "H2Pc"]
FWD = "forward_wall0.2_dfoutline"


def band(img, px, lo=0.3, hi=1.5):
    return ndi.gaussian_filter(img, lo / px) - ndi.gaussian_filter(img, hi / px)


def fit(meas, sim, mask, amp=None):
    """Least squares meas_j ~ a * sim_j + b_j over the mask; a shared by the planes (or fixed). Returns a, residuals."""
    n = meas.shape[2]
    y = np.concatenate([meas[:, :, j][mask] for j in range(n)])
    s = np.concatenate([sim[:, :, j][mask] for j in range(n)])
    k = mask.sum()
    B = np.zeros((len(y), n))
    for j in range(n):
        B[j * k:(j + 1) * k, j] = 1
    if amp is None:
        A = np.c_[s, B]
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        a = coef[0]
        r = y - A @ coef
    else:
        coef, *_ = np.linalg.lstsq(B, y - amp * s, rcond=None)
        a = amp
        r = y - amp * s - B @ coef
    return float(a), r, y


def rel(r, y, n):
    k = len(y) // n
    return float(np.sqrt(np.mean(r ** 2)) / np.mean([y[j * k:(j + 1) * k].std() for j in range(n)]))


def main(fwd: str = FWD, tag: str = ""):
    from afm2struct.score import molecule_mask
    from exp12.loop import known_truth
    from solve import canonical
    import solve
    out = {}
    for name in KNOWN:
        proc = EXP / "processing" / name
        meas, *_ = solve.load(proc)
        px = meas.px
        mask = ndi.binary_dilation(molecule_mask(meas), iterations=int(round(1.5 / px)))
        P = meas.planes
        idx = json.load(open(proc / fwd / "index.json"))
        R = json.load(open(EXP / "runs" / name / "xhigh1" / "run.json"))["population"]
        T = known_truth(name)
        pool = {cid: r["smiles"] for cid, r in R.items()}
        if not any(canonical(s) == T["smiles"] for s in pool.values()):
            pool["truth"] = T["smiles"]
        rows = {}
        for cid, smi in pool.items():
            rec = idx[canonical(smi)]
            sim = np.load(proc / fwd / f"{rec['key']}.npz")["sim"]
            n = P.shape[2]
            a2, r2, y = fit(P, sim, mask)
            _, r1, _ = fit(P, sim, mask, amp=1.0)
            Pb = np.stack([band(P[:, :, j], px) for j in range(n)], -1)
            Sb = np.stack([band(sim[:, :, j], px) for j in range(n)], -1)
            _, rb, yb = fit(Pb, Sb, mask)
            rows[cid] = dict(smiles=rec["smiles"], formula=rec["formula"], truth=canonical(smi) == T["smiles"],
                             V0=rec["V0"]["score"], amp=round(a2, 3),
                             A1=round(float(np.sqrt(np.mean(r1 ** 2))), 3), A2=round(float(np.sqrt(np.mean(r2 ** 2))), 3),
                             A3=round(0.5 * rel(r2, y, n) + 0.5 * rel(rb, yb, n), 4), _sim=sim, _Sb=Sb, _Pb=Pb)
        amp_med = float(np.median([r["amp"] for r in rows.values()]))
        for r in rows.values():
            n = P.shape[2]
            _, r2, y = fit(P, r["_sim"], mask, amp=amp_med)
            _, rb, yb = fit(r["_Pb"], r["_Sb"], mask, amp=amp_med)
            r["A3c"] = round(0.5 * rel(r2, y, n) + 0.5 * rel(rb, yb, n), 4)
            for k in ("_sim", "_Sb", "_Pb"):
                del r[k]
        ranks = {}
        t = [r for r in rows.values() if r["truth"]][0]
        for v, better in (("V0", 1), ("A1", -1), ("A2", -1), ("A3", -1), ("A3c", -1)):
            ranks[v] = 1 + sum(1 for r in rows.values() if r is not t and better * r[v] > better * t[v])
        out[name] = dict(n=len(rows), amp_median=round(amp_med, 3), truth_rank=ranks, rows=rows)
        print(f"{name}: n {len(rows)}, truth rank " + ", ".join(f"{k} {v}" for k, v in ranks.items()))
        for cid, r in sorted(rows.items(), key=lambda kv: kv[1]["A3"]):
            print(f"   {cid:6s} {r['formula']:14s} {'TRUTH' if r['truth'] else '     '} V0 {r['V0']:.3f}  A1 {r['A1']:.2f} Hz  "
                  f"A2 {r['A2']:.2f} Hz (amp {r['amp']:.2f})  A3 {r['A3']:.3f}  A3c {r['A3c']:.3f}")
    d = EXP / "score_tests"
    d.mkdir(exist_ok=True)
    json.dump(out, open(d / f"abs_misfit{tag}.json", "w"), indent=1)
    return out


if __name__ == "__main__":
    main()
