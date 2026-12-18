"""FT-ICR formula lists from the hackathon data, converted to neutral formulas.

The acetone list holds ion formulas (every N-free formula has odd H). Its ion mode is not stated, so
`mode="both"` accepts a neutral formula M when M+H or M-H is listed (user decision, 15 Dec 2026).
Formulas are written as RDKit's CalcMolFormula writes them (Hill order: C, H, then N, O; count 1 omitted).
"""
from __future__ import annotations

from pathlib import Path

ACETONE = Path("eval_dataset/raw/zenodo_18891055/Formulas-CnHnNnOn-DBE-Acetone.txt")


def hill(c: int, h: int, n: int = 0, o: int = 0) -> str:
    out = ""
    for sym, k in (("C", c), ("H", h), ("N", n), ("O", o)):
        if k > 0:
            out += sym + (str(k) if k > 1 else "")
    return out


def read_ions(path: Path = ACETONE) -> list[tuple[int, int, int, int]]:
    rows = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        c, h, n, o = (int(x) for x in line.split()[:4])
        rows.append((c, h, n, o))
    return rows


def neutral_set(path: Path = ACETONE, mode: str = "both") -> set[str]:
    """mode: 'both' (M = ion +/- H), 'pos' ([M+H]+, so M = ion - H) or 'neg' ([M-H]-, so M = ion + H)."""
    shifts = {"both": (-1, 1), "pos": (-1,), "neg": (1,)}[mode]
    return {hill(c, h + d, n, o) for c, h, n, o in read_ions(path) for d in shifts if h + d >= 0}


def dbe(c: int, h: int, n: int = 0) -> float:
    return c - h / 2 + n / 2 + 1
