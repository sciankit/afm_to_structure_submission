"""Experiment 12: ridge-seeded agent loop. Plan: experiments/12_ridge_agent_loop/README.md.
This package imports the 09 modules (afm2struct) and never changes them (09 code fingerprint)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/12_ridge_agent_loop"
INPUT = EXP / "input"
SEALED = "paper_sealed"
# Opened by the user's decision (17 Dec about 15:35, "yes" to adding the paper structures to M1 and M3 asd.png).
# From then on M1 and M3 are not blind tests. Every other molecule stays sealed.
UNSEALED = {"M1", "M3", "M4"}            # M4 added on the user's "do for m4" (17 Dec about 15:38); M4 was already
                                         # compared with the paper in experiment 09, so it was not blind before either


def guard(path) -> Path:
    """Every path the run code opens goes through here: the sealed paper references are refused (decision D3)."""
    p = Path(path)
    if SEALED in p.parts or SEALED in str(p):
        raise PermissionError(f"{p} is a sealed paper reference; open it only after the answer card (plan 2.2, D3)")
    return p


def unsealed(name: str) -> Path:
    """The sealed folder of a molecule the user has opened (UNSEALED); refused for every other molecule."""
    if name not in UNSEALED:
        raise PermissionError(f"{name}: paper reference still sealed (decision D3)")
    return INPUT / "unknown" / name / SEALED


def mol_dir(name: str) -> Path:
    for kind in ("known", "unknown"):
        d = INPUT / kind / name
        if d.exists():
            return guard(d)
    raise FileNotFoundError(name)
