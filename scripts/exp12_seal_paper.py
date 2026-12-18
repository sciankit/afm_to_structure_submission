"""Experiment 12, decision D3 (user, 17 Dec): put the Frye-Jones paper structures of the meteorite molecules in a
sealed folder, input/unknown/<M>/paper_sealed/. Git-ignored (paper figures, copyright). The run code must refuse
this path, and evals check that no prompt used it. Open only after the molecule's answer card exists (09 plan 3.8).

Panels are cropped from the paper figures kept in research/landscape/papers/09_2026_FryeJones_murchison-ftms-afm/crops/.
M4, M5 and M7 also get the 09 paper_gt files (our SMILES traces, checked by eye against the drawings).

Usage: .venv/bin/python -I scripts/exp12_seal_paper.py
"""
from __future__ import annotations

import json
import shutil
import stat
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/12_ridge_agent_loop/input/unknown"
CROPS = ROOT / "research/landscape/papers/09_2026_FryeJones_murchison-ftms-afm/crops"
GT09 = ROOT / "experiments/09_final_run_v1/molecules"
SRC = "Frye-Jones et al., Planet. Sci. J. 7:213 (2026). The paper calls its structures potential assignments."
S10 = 2550 / 2324                                            # Fig. 10 boxes were measured on a 2324 px wide display
FIG10 = {1: (207, 30, 493, 268), 4: (1060, 27, 1375, 292), 5: (1381, 30, 1616, 300), 6: (1621, 28, 1897, 297),
         13: (1601, 324, 1893, 592), 14: (1905, 300, 2113, 598)}
FIGC2 = {1: (20, 10, 467, 356), 2: (472, 10, 900, 378)}      # original pixels

# molecule -> (figure, structure, confidence, evidence)
MAP = {
    "M0": ("Fig. 10", 5, "strong", "colour bar -8.8 to 14.3 Hz equals our scan 593 r8 render"),
    "M1": ("Fig. 10", 13, "strong", "colour bar -8.8 to 22.2 Hz equals our scan 617 r8 render"),
    "M3": ("Fig. 10", 1, "strong", "colour bar -14.2 to 24.6 Hz equals our scan 696 r8 render"),
    "M4": ("Fig. 10", 4, "strong", "colour bar -11.6 to 13.9 Hz equals our scan 736 r8 render"),
    "M5": ("Fig. 10", 6, "visual", "image matches our scans 766 and 764 by eye; no colour bar match"),
    "M7": ("Fig. C2", 2, "strong", "colour bar -10.5 to 11.1 Hz equals our scan 827 r8 render"),
    "M10": ("Fig. 10", 14, "weak", "scans 910 and 911 look similar; not confirmed"),
    "M11": ("Fig. C2", 1, "visual", "image matches our scan 981 by eye"),
}
NO_MATCH = ["M2", "M2b", "M6", "M8", "M9"]


def smiles_09(m: str) -> list[str]:
    p = GT09 / m / "paper_gt/README.md"
    if not p.exists():
        return []
    out, on = [], False
    for line in p.read_text().splitlines():
        if line.startswith("Traced SMILES"):
            on = True
        elif on and line.startswith("- "):
            out.append(line[2:].strip())
        elif on and line.strip() == "":
            break
    return out


def unlock(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    for f in d.iterdir():                                     # a rerun rewrites the files this script made
        f.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)


def main():
    for m, (fig, k, conf, ev) in MAP.items():
        d = OUT / m / "paper_sealed"
        unlock(d)
        if fig == "Fig. 10":
            img = Image.open(CROPS / "FryeJones2026_Fig10.png").crop(tuple(int(v * S10) for v in FIG10[k]))
        else:
            img = Image.open(CROPS / "FryeJones2026_FigC2.png").crop(FIGC2[k])
        img.convert("RGB").save(d / f"paper_panel_{fig.replace('. ', '')}_{k}.png")
        if (GT09 / m / "paper_gt").exists():
            for f in (GT09 / m / "paper_gt").glob("*.png"):
                shutil.copy2(f, d / f.name)
        json.dump(dict(molecule=m, figure=fig, structure=k, mapping_confidence=conf, mapping_evidence=ev,
                       traced_smiles=smiles_09(m), source=SRC), open(d / "paper.json", "w"), indent=1)
    for m in NO_MATCH:
        d = OUT / m / "paper_sealed"
        unlock(d)
        json.dump(dict(molecule=m, figure=None, structure=None, mapping_confidence="none",
                       mapping_evidence="no Fig. 10 or Fig. C2 panel matched by colour bar or by eye", source=SRC),
                  open(d / "paper.json", "w"), indent=1)
    for d in OUT.glob("*/paper_sealed"):
        (d / "SEALED.txt").write_text("Paper reference for the blind comparison. Open only after this molecule's answer "
                                      "card exists. Experiment 12 run code refuses this path.\n")
        for f in d.iterdir():                                 # read-only, so nothing overwrites it by accident
            f.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        print(d.relative_to(ROOT), sorted(f.name for f in d.iterdir()))


if __name__ == "__main__":
    main()
