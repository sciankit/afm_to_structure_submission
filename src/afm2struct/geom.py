"""Candidate geometry: SMILES -> 3D conformers -> MACE-OFF relax (+ soft wall) -> GFN2-xTB charges.

xTB runs in a separate spawned process: tblite and torch each ship an OpenMP runtime and
crash when both load into one process.
"""
from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp
from dataclasses import dataclass, field

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

BOHR = 0.52917721


@dataclass
class Geometry:
    smiles: str
    Z: np.ndarray            # (n,) atomic numbers
    xyz: np.ndarray          # (n, 3) Å, core plane at z = 0, core centred at x = y = 0
    q: np.ndarray | None = None
    conformer: int = 0
    face: int = 1            # +1 as built, -1 flipped upside down
    energy: float | None = None
    meta: dict = field(default_factory=dict)


def canonical(smiles: str) -> str | None:
    m = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(m) if m is not None else None


def core_atoms(mol: Chem.Mol) -> list[int]:
    """Indices of aromatic (or, failing that, ring) heavy atoms: the core used to define the plane."""
    idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetIsAromatic()]
    if len(idx) < 3:
        idx = [a.GetIdx() for a in mol.GetAtoms() if a.IsInRing()]
    if len(idx) < 3:
        idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    return idx


def orient(xyz: np.ndarray, core: list[int]) -> np.ndarray:
    """Rotate so the best-fit plane of the core is z = 0 and its long axis is x."""
    c = xyz[core].mean(0)
    x = xyz - c
    _, _, vt = np.linalg.svd(x[core])
    R = vt.copy()                       # rows: long axis, short axis, normal
    if np.linalg.det(R) < 0:
        R[2] *= -1
    return x @ R.T


def build_conformers(smiles: str, n: int = 3, seed: int = 7) -> tuple[Chem.Mol, list[np.ndarray]]:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.maxIterations = 200                    # fail fast on strained graphs (RDKit default 0 = 10x atoms)
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=max(n * 3, 3), params=params))
    if not cids:
        raise ValueError(f"embedding failed for {smiles}")
    res = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=500)
    order = sorted(range(len(cids)), key=lambda i: res[i][1] if res[i][0] == 0 else 1e9)
    # keep up to n distinct conformers (RMSD > 0.3 Å on heavy atoms)
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    kept: list[np.ndarray] = []
    for i in order:
        p = mol.GetConformer(cids[i]).GetPositions()
        if all(_rmsd(p[heavy], k[heavy]) > 0.3 for k in kept):
            kept.append(p)
        if len(kept) >= n:
            break
    return mol, kept


def _rmsd(a, b):
    a = a - a.mean(0); b = b - b.mean(0)
    u, _, vt = np.linalg.svd(b.T @ a)
    d = np.sign(np.linalg.det(u @ vt))
    R = u @ np.diag([1, 1, d]) @ vt
    return float(np.sqrt(((a - b @ R) ** 2).sum(1).mean()))


# ---------------------------------------------------------------- MACE-OFF relaxation

_MACE = None


def _mace():
    global _MACE
    if _MACE is None:
        import warnings
        warnings.filterwarnings("ignore")
        from mace.calculators import mace_off
        _MACE = mace_off(model="small", device="cpu", default_dtype="float64")
    return _MACE


def relax(Z, xyz, core, wall_k: float = 0.0, fmax: float = 0.1, steps: int = 300):
    """MACE-OFF relaxation. wall_k (eV/Å²) adds a harmonic pull of heavy atoms toward the core plane
    (z = 0 after orient), a stand-in for adsorption. Returns (xyz, energy_eV)."""
    from ase import Atoms
    from ase.calculators.calculator import Calculator, all_changes
    from ase.optimize import BFGS

    base = _mace()
    heavy = np.asarray(Z) > 1

    class Walled(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            a = atoms.copy(); a.calc = base
            e = a.get_potential_energy(); f = a.get_forces().copy()
            if wall_k > 0:
                z = atoms.positions[:, 2]
                e += 0.5 * wall_k * float((z[heavy] ** 2).sum())
                f[heavy, 2] -= wall_k * z[heavy]
            self.results = {"energy": e, "forces": f}

    at = Atoms(numbers=Z, positions=orient(np.asarray(xyz), core))
    at.calc = Walled()
    BFGS(at, logfile=None).run(fmax=fmax, steps=steps)
    e = at.get_potential_energy()
    return orient(at.positions, core), float(e)


# ---------------------------------------------------------------- xTB charges (worker process)

_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        _POOL = cf.ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
    return _POOL


def xtb_charges(Z, xyz, charge: int = 0) -> np.ndarray:
    from afm2struct.xtb_worker import charges
    return _pool().submit(charges, np.asarray(Z), np.asarray(xyz), charge).result()


# ---------------------------------------------------------------- pipeline

_CACHE: dict[tuple, list[Geometry]] = {}


def prepare(smiles: str, n_conf: int = 3, wall_k: float = 0.05, faces=(1, -1), seed: int = 7) -> list[Geometry]:
    """All poses (conformer x face) for one candidate, relaxed and charged. Cached by canonical SMILES."""
    smi = canonical(smiles)
    if smi is None:
        raise ValueError(f"bad SMILES {smiles}")
    key = (smi, n_conf, wall_k, tuple(faces), seed)
    if key in _CACHE:
        return _CACHE[key]
    mol, confs = build_conformers(smi, n_conf, seed)
    Z = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
    core = core_atoms(mol)
    out = []
    for ci, p in enumerate(confs):
        xyz, e = relax(Z, p, core, wall_k=wall_k)
        q = xtb_charges(Z, xyz)
        for f in faces:
            g = xyz.copy()
            if f < 0:
                g[:, 1] *= -1; g[:, 2] *= -1      # rotate 180° about x: other face up
            out.append(Geometry(smi, Z, g, q, ci, f, e))
    _CACHE[key] = out
    return out
