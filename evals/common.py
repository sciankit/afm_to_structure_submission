"""Shared result record for the checks in this folder."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Result:
    check: str
    status: str                  # PASS, FAIL, WARN or INFO
    value: str
    expected: str
    detail: str = ""
    data: dict = field(default_factory=dict)
