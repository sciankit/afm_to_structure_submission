"""Draw the candidates of each generation of an experiment-12 loop run, one strip per generation.

Usage: python -I scripts/make_12_candidates.py RUN [MOLECULE]
Reads runs/<MOLECULE>_<RUN>.log (lines "  gNcK V0 x V4 y FORMULA SMILES") and writes
runs/<MOLECULE>/<RUN>/candidates_gN.png in the same style as seeds_g0.png, with the score added.
"""
import re
import sys
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import Draw

RDLogger.DisableLog("rdApp.*")
EXP = Path(__file__).resolve().parents[1] / "experiments" / "12_ridge_agent_loop"
run = sys.argv[1]
mol_name = sys.argv[2] if len(sys.argv) > 2 else "M1"
log = EXP / "runs" / f"{mol_name}_{run}.log"
out = EXP / "runs" / mol_name / run

pat = re.compile(r"^\s+(g(\d+)c\d+) V0 ([\d.]+) V4 [\d.]+ (\S+) (\S+)$")
gens = {}
for line in log.read_text().splitlines():
    m = pat.match(line)
    if m:
        cid, g, v0, formula, smi = m.groups()
        gens.setdefault(int(g), []).append((cid, float(v0), formula, smi))

# seeds as the design agent proposed them (before scoring); for a known molecule the truth is added as a last panel,
# drawn after the run from the input folder (it never reaches a prompt)
design = out / "claude" / "g0_design.json"
if design.exists():
    import json
    seeds = json.loads(json.load(open(design))["response"])["seeds"]
    mols = [Chem.MolFromSmiles(s["smiles"]) for s in seeds]
    legends = [f"seed {i + 1}  {s['formula']}" for i, s in enumerate(seeds)]
    info = EXP / "input" / "known" / mol_name / "info.json"
    if info.exists():
        gt = json.load(open(info))["ground_truth"]
        mols.append(Chem.MolFromSmiles(gt["smiles"])); legends.append(f"truth  {gt['formula']}")
    keep = [(m, l) for m, l in zip(mols, legends) if m is not None]
    img = Draw.MolsToGridImage([m for m, _ in keep], molsPerRow=len(keep), subImgSize=(300, 260),
                               legends=[l for _, l in keep])
    img.save(out / "seeds_g0.png")
    print(out / "seeds_g0.png", len(keep))

for g, cands in sorted(gens.items()):
    mols = [Chem.MolFromSmiles(c[3]) for c in cands]
    legends = [f"{c[0]}  {c[2]}  {c[1]:.3f}" for c in cands]
    img = Draw.MolsToGridImage(mols, molsPerRow=5, subImgSize=(300, 260), legends=legends)
    img.save(out / f"candidates_g{g}.png")
    print(out / f"candidates_g{g}.png", len(cands))
