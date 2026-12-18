"""Experiment 12: build input/ from the raw downloads. Plan: experiments/12_ridge_agent_loop/README.md.

Every data file is a hard link to the raw download (no second copy on disk, same bytes). Layout:

  input/known/<name>/scans/<scan>/      every file of that scan (Δf, Topo, current, Ampl, Phase, renders)
  input/known/<name>/ground_truth/      truth.smi, truth.json, truth_rdkit.png, organisers' structure images
  input/known/<name>/other/             files that belong to no single scan
  input/unknown/<M>/scans/<scan>/       same as known
  input/unknown/<M>/formulas/           FT-ICR formula lists of the Murchison extract
  input/unknown/<M>/other/              organisers' overview PDFs, GIFs
  input/<kind>/<name>/info.json         per-scan metadata read from the files + organisers' Auto-Z verdict
  input/manifest.json                   every file: source path, sha256, bytes
  input/README.md                       generated summary table

No paper structure is put here: the meteorite molecules stay blind (plan 3.8 of 09).

Usage: .venv/bin/python -I scripts/exp12_build_input.py
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

import numpy as np  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import Draw, rdMolDescriptors  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402

from afm2struct.data import read_scan  # noqa: E402

EXP = ROOT / "experiments/12_ridge_agent_loop"
OUT = EXP / "input"
BNL = ROOT / "eval_dataset/raw/bnlbox_KYHRaHm9jJLqWpr"
ZEN = ROOT / "eval_dataset/raw/zenodo_18891055"
FORMULA_FILES = ["Formulas-CnHnNnOn-DBE-Acetone.txt",            # the list 09 used (acetone extract)
                 "Murchison_combined_formulas_final.csv", "Murchison_combined_formulas_final_negESI.csv"]
SCAN_RE = re.compile(r"(\d+)-(?:M-)?Xp-")


def h2pc_trans() -> str:
    """Same as scripts/exp11_known.py: free-base phthalocyanine, the two NH on opposite isoindole units."""
    base = "C1=CC=C2C(=C1)C3=NC4=C5C=CC=CC5=C(N4)N=C6C7=CC=CC=C7C(=N6)N=C8C9=CC=CC=C9C(=N8)N=C2N3"
    best = None
    for t in rdMolStandardize.TautomerEnumerator().Enumerate(Chem.MolFromSmiles(base)):
        nh = [a.GetIdx() for a in t.GetAtoms() if a.GetSymbol() == "N" and a.GetTotalNumHs() == 1]
        if len(nh) == 2:
            d = Chem.GetDistanceMatrix(t)[nh[0], nh[1]]
            if best is None or d > best[0]:
                best = (d, Chem.MolToSmiles(t))
    return best[1]


# name -> (raw folder, organisers' Auto-Z key, truth SMILES); SMILES as in scripts/exp11_known.py TRUTH
KNOWN = {
    "TOAT": (BNL / "TOAT_exp", "TOAT_exp", "O=C1c2cccc3C(=O)c4cccc5C(=O)c6cccc1c6n(c23)c45"),
    "TOAT-Cl-2Br": (BNL / "TOAT-Cl-2Br", "TOAT-Cl-2Br", "O=C1c2cc(Br)cc3C(=O)c4cc(Br)cc5C(=O)c6cc(Cl)cc1c6n(c23)c45"),
    "H2Pc": (BNL / "H2Pc", "H2Pc", None),
    "PTCDA": (BNL / "PTCDA", "PTCDA", "O=C1OC(=O)c2ccc3c4ccc5C(=O)OC(=O)c6ccc(c7ccc1c2c37)c4c56"),
}
UNKNOWN = {m: (ZEN / "maps" / m, "Meteorite-" + (m[1:].zfill(2) if m != "M2b" else "02b"))
           for m in ["M0", "M1", "M2", "M2b", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10", "M11"]}


def channel(name: str) -> str:
    for tag, ch in (("-M-Xp-Topo.nc", "topo"), ("-Xp-McBSP-FreqX1.nc", "freq_crop"), ("-Xp-McBSP-Freq.nc", "freq"),
                    ("-Xp-MixmIn-0mITunnel.nc", "current"), ("-Xp-McBSP-Ampl.nc", "amplitude"),
                    ("-Xp-McBSP-Phase.nc", "phase"), ("-Xp-McBSP-Exec.nc", "excitation")):
        if name.endswith(tag):
            return ch
    if "_Aligned_" in name and name.endswith(".png"):
        return "freq_aligned_layer_png"
    return "render_" + name.rsplit(".", 1)[-1]


def link(src: Path, dst: Path, manifest: list):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if os.stat(dst).st_ino != os.stat(src).st_ino:
            raise SystemExit(f"{dst} exists and is not a link to {src}")
    else:
        os.link(src, dst)
    manifest.append(dict(path=str(dst.relative_to(OUT)), source=str(src.relative_to(ROOT)),
                         bytes=src.stat().st_size, sha256=hashlib.sha256(src.read_bytes()).hexdigest()))


def nc_meta(p: Path, ch: str) -> dict:
    s = read_scan(p)
    m = dict(shape=list(s.data.shape), dx_A=round(s.dx, 5), dy_A=round(s.dy, 5), bias_V=round(s.bias, 4),
             unit=s.unit, date=s.date)
    if ch == "topo":
        vals, cnt = np.unique(np.round(s.data, 3), return_counts=True)
        m.update(z_mode_A=float(vals[np.argmax(cnt)]), z_mode_frac_frame=round(float(cnt.max() / s.data.size), 3))
    elif ch in ("freq", "freq_crop", "current"):
        m.update(min=round(float(s.data.min()), 4), max=round(float(s.data.max()), 4))
    return m


def build(name: str, kind: str, src: Path, autoz_key: str, autoz: dict, manifest: list) -> dict:
    d = OUT / kind / name
    scans, other = {}, []
    for f in sorted(src.iterdir()):
        if f.is_dir() or f.name in ("folder-icon.png",):
            continue
        m = SCAN_RE.search(f.name)
        if m and not (kind == "known" and f.name.startswith("structure-")):
            n = m.group(1)
            link(f, d / "scans" / n / f.name, manifest)
            e = scans.setdefault(n, dict(scan=n, files={}, notes=[]))
            ch = channel(f.name)
            e["files"].setdefault(ch, []).append(f.name)
            if f.suffix == ".nc":
                try:
                    e.setdefault("meta", {})[ch] = nc_meta(f, ch)
                except Exception as ex:                          # keep going: record the failure
                    e["notes"].append(f"could not read {f.name}: {ex}")
        elif kind == "known" and (f.name.startswith("structure-") or f.name == f"{name}.png"):
            link(f, d / "ground_truth" / ("organisers_" + f.name), manifest)
        else:
            link(f, d / "other" / f.name, manifest)
            other.append(f.name)
    for k, v in autoz.items():                                   # organisers' Auto-Z image verdicts
        folder, fname = k.split("/", 1)
        m = SCAN_RE.search(fname)
        if folder == autoz_key and m and m.group(1) in scans:
            scans[m.group(1)].setdefault("organisers_autoz", {})[fname] = dict(verdict=v["verdict"], frac=v["frac"])
    for e in scans.values():
        stems = {fn.split(e["scan"] + "-")[0] for fs in e["files"].values() for fn in fs}
        e["name_stem"] = sorted(stems)
        if name == "TOAT-Cl-2Br" and any("COR-TOAT" in s for s in stems):
            e["notes"].append("file name says COR-TOAT, not TOAT-CL-2BR; filed under TOAT-Cl-2Br by the organisers")
        e["has_freq_topo_current"] = all(c in e["files"] for c in ("freq", "topo", "current"))
    info = dict(molecule=name, kind=kind, source=str(src.relative_to(ROOT)), n_scans=len(scans),
                n_full_scans=sum(e["has_freq_topo_current"] for e in scans.values()),
                n_with_authors_crop=sum("freq_crop" in e["files"] for e in scans.values()),
                bias_V=dict(Counter(e.get("meta", {}).get("freq", {}).get("bias_V") for e in scans.values() if "freq" in e["files"])),
                other_files=other, scans=sorted(scans.values(), key=lambda e: int(e["scan"])))
    return info


def ground_truth(name: str, smi: str | None, manifest: list) -> dict:
    g = OUT / "known" / name / "ground_truth"
    g.mkdir(parents=True, exist_ok=True)
    smi = Chem.MolToSmiles(Chem.MolFromSmiles(smi or h2pc_trans()))
    mol = Chem.MolFromSmiles(smi)
    t = dict(name=name, smiles=smi, formula=rdMolDescriptors.CalcMolFormula(mol), heavy_atoms=mol.GetNumHeavyAtoms(),
             source="scripts/exp11_known.py TRUTH, drawn by hand from the organisers' structure image and checked "
                    "against it with RDKit (17 Dec 2026, experiment 11)")
    (g / "truth.smi").write_text(f"{smi} {name}\n")
    json.dump(t, open(g / "truth.json", "w"), indent=1)
    Draw.MolToFile(mol, str(g / "truth_rdkit.png"), size=(500, 500))
    return t


def main():
    autoz = json.load(open(BNL / "afm-scores.json"))
    manifest, rows = [], []
    for name, (src, key, smi) in KNOWN.items():
        info = build(name, "known", src, key, autoz, manifest)
        info["ground_truth"] = ground_truth(name, smi, manifest)
        json.dump(info, open(OUT / "known" / name / "info.json", "w"), indent=1)
        rows.append(info)
    for m, (src, key) in UNKNOWN.items():
        info = build(m, "unknown", src, key, autoz, manifest)
        for f in FORMULA_FILES:
            link(ZEN / f, OUT / "unknown" / m / "formulas" / f, manifest)
        info["formulas"] = dict(files=FORMULA_FILES, used_in_09=FORMULA_FILES[0])
        info["ground_truth"] = None
        json.dump(info, open(OUT / "unknown" / m / "info.json", "w"), indent=1)
        rows.append(info)
    json.dump(manifest, open(OUT / "manifest.json", "w"), indent=0)
    lines = ["# Experiment 12 input", "",
             "Built by `scripts/exp12_build_input.py` from `eval_dataset/raw/` (hard links, no copies). "
             "Data files are git-ignored; this README, the `info.json` files, `truth.smi`, `truth.json` and `manifest.json` are kept.", "",
             "| Molecule | Kind | Scans | With Δf + Topo + current | With authors' crop | Bias (V): scans | Ground truth |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        gt = f"{r['ground_truth']['formula']}" if r["ground_truth"] else "none (blind)"
        bias = ", ".join(f"{b}: {n}" for b, n in r["bias_V"].items())
        lines.append(f"| {r['molecule']} | {r['kind']} | {r['n_scans']} | {r['n_full_scans']} | {r['n_with_authors_crop']} | {bias} | {gt} |")
    lines += ["", f"{len(manifest)} files, {sum(x['bytes'] for x in manifest) / 1e6:.0f} MB (linked, not copied)."]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
