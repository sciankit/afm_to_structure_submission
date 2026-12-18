"""Typed structure edits on heavy-atom graphs.

Each edit returns a new canonical SMILES or None. `neighbors()` enumerates every valid edit of
a candidate, with a short description the Reasoner can cite. The 2-switch follows GEMS
(Acikalin et al. 2026, Type A): remove one bond unit from bonds (u,v) and (w,x), add one unit
to (u,w) and (v,x). Each atom keeps its total valence, so the formula is unchanged.
"""
from __future__ import annotations

import itertools

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ALLOWED_RINGS = {5, 6, 7, 8}
SUBSTITUENTS = {"C": 6, "O": 8, "N": 7, "F": 9}
RING_SWAPS = {6: [7], 7: [6]}                       # aromatic C <-> N
ATOM_SWAPS = {6: [7, 8], 7: [6, 8], 8: [6, 7], 9: [8, 6]}
# Prior for flat aromatic molecules (draft, switch off with plausible=False): no cumulenes,
# no triple bond in a ring, no sp3 atom shared by two or more rings, no quaternary sp3 ring carbon
# (bridged cages and sp3 ring junctions do not embed flat).
IMPLAUSIBLE = [Chem.MolFromSmarts(s) for s in ("*=*=*", "*#;@*", "[X4;!R0;!R1]", "[CX4;R;H0]")]


def plausible(smiles: str) -> bool:
    m = Chem.MolFromSmiles(smiles)
    if m is None or any(m.HasSubstructMatch(q) for q in IMPLAUSIBLE):
        return False
    rings = [set(r) for r in m.GetRingInfo().AtomRings()]       # fused rings share one bond at most;
    return all(len(r & s) <= 2 for i, r in enumerate(rings) for s in rings[i + 1:])  # more = bridged


def _kekule(smiles: str) -> Chem.RWMol | None:
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    Chem.Kekulize(m, clearAromaticFlags=True)
    return Chem.RWMol(m)


def _finish(rw: Chem.RWMol) -> str | None:
    try:
        m = rw.GetMol()
        for a in m.GetAtoms():
            a.SetNoImplicit(False)
        Chem.SanitizeMol(m)
        if len(Chem.GetMolFrags(m)) != 1:
            return None
        if any(len(r) not in ALLOWED_RINGS for r in m.GetRingInfo().AtomRings()):
            return None
        smi = Chem.MolToSmiles(m)
        return smi if Chem.MolFromSmiles(smi) is not None else None
    except Exception:
        return None


def _freeze_h(rw: Chem.RWMol):
    """Fix each atom's H count so the 2-switch cannot change the formula."""
    for a in rw.GetAtoms():
        a.SetNumExplicitHs(a.GetTotalNumHs())
        a.SetNoImplicit(True)


def replace_atom(smiles, i, Znew):
    rw = _kekule(smiles)
    if rw is None or rw.GetAtomWithIdx(i).GetAtomicNum() == Znew:
        return None
    a = rw.GetAtomWithIdx(i)
    a.SetAtomicNum(Znew); a.SetNumExplicitHs(0); a.SetFormalCharge(0)
    return _finish(rw)


def add_group(smiles, i, sym):
    rw = _kekule(smiles)
    if rw is None or rw.GetAtomWithIdx(i).GetTotalNumHs() == 0:
        return None
    j = rw.AddAtom(Chem.Atom(SUBSTITUENTS[sym]))
    rw.AddBond(i, j, Chem.BondType.SINGLE)
    rw.GetAtomWithIdx(i).SetNumExplicitHs(0)
    return _finish(rw)


def remove_atom(smiles, i):
    rw = _kekule(smiles)
    if rw is None or rw.GetAtomWithIdx(i).GetDegree() != 1:
        return None
    nb = rw.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx()
    rw.RemoveAtom(i)
    rw.GetAtomWithIdx(nb if nb < i else nb - 1).SetNumExplicitHs(0)
    return _finish(rw)


def move_group(smiles, i, j):
    """Move terminal heavy atom i (with its H) to atom j."""
    rw = _kekule(smiles)
    if rw is None:
        return None
    a = rw.GetAtomWithIdx(i)
    if a.GetDegree() != 1 or rw.GetAtomWithIdx(j).GetTotalNumHs() == 0 or i == j:
        return None
    nb = a.GetNeighbors()[0].GetIdx()
    if nb == j:
        return None
    btype = rw.GetBondBetweenAtoms(i, nb).GetBondType()
    rw.RemoveBond(i, nb)
    rw.AddBond(i, j, btype)
    rw.GetAtomWithIdx(nb).SetNumExplicitHs(0)
    rw.GetAtomWithIdx(j).SetNumExplicitHs(0)
    return _finish(rw)


def two_switch(smiles, b1, b2, flip=False):
    """GEMS Type-A 2-switch on bond indices b1=(u,v), b2=(w,x): (u,v),(w,x) -> (u,w),(v,x) [or (u,x),(v,w) if flip]."""
    rw = _kekule(smiles)
    if rw is None:
        return None
    _freeze_h(rw)
    B1, B2 = rw.GetBondWithIdx(b1), rw.GetBondWithIdx(b2)
    u, v = B1.GetBeginAtomIdx(), B1.GetEndAtomIdx()
    w, x = B2.GetBeginAtomIdx(), B2.GetEndAtomIdx()
    if flip:
        w, x = x, w
    if len({u, v, w, x}) < 4:
        return None
    order = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3}
    btype = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}

    def change(p, q, d):
        b = rw.GetBondBetweenAtoms(p, q)
        n = (order[b.GetBondType()] if b else 0) + d
        if n < 0 or n > 3:
            raise ValueError
        if b is not None:
            rw.RemoveBond(p, q)
        if n > 0:
            rw.AddBond(p, q, btype[n])

    try:
        change(u, v, -1); change(w, x, -1); change(u, w, +1); change(v, x, +1)
    except ValueError:
        return None
    m = rw.GetMol()
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    if len(Chem.GetMolFrags(m)) != 1 or any(len(r) not in ALLOWED_RINGS for r in m.GetRingInfo().AtomRings()):
        return None
    return Chem.MolToSmiles(m)


def neighbors(smiles: str, kinds=("replace", "add", "remove", "move", "switch"),
              only_plausible: bool = True) -> list[tuple[str, str]]:
    """All valid single edits: list of (description, canonical SMILES), deduplicated.
    Atom and bond indices in descriptions follow the atom order of the input SMILES."""
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return []
    can = Chem.MolToSmiles(m)
    out: dict[str, str] = {}

    def put(desc, smi):
        if smi and smi != can and smi not in out and (not only_plausible or plausible(smi)):
            out[smi] = desc

    n = m.GetNumAtoms()
    for i, a in enumerate(m.GetAtoms()):
        Z, s = a.GetAtomicNum(), a.GetSymbol()
        if "replace" in kinds:
            for Zn in (RING_SWAPS if a.IsInRing() else ATOM_SWAPS).get(Z, []):
                put(f"replace_atom {i}{s}->{Chem.GetPeriodicTable().GetElementSymbol(Zn)}", replace_atom(smiles, i, Zn))
        if "add" in kinds and a.GetTotalNumHs() > 0:
            for g in SUBSTITUENTS:
                put(f"add_group {g} on {i}{s}", add_group(smiles, i, g))
        if "remove" in kinds and a.GetDegree() == 1:
            put(f"remove_atom {i}{s}", remove_atom(smiles, i))
        if "move" in kinds and a.GetDegree() == 1:
            for j in range(n):
                put(f"move_group {i}{s} from {a.GetNeighbors()[0].GetIdx()} to {j}", move_group(smiles, i, j))
    if "switch" in kinds:
        nb = m.GetNumBonds()
        for b1, b2 in itertools.combinations(range(nb), 2):
            for flip in (False, True):
                put(f"two_switch bonds {b1},{b2}{' flip' if flip else ''}", two_switch(smiles, b1, b2, flip))
    return [(d, s) for s, d in out.items()]
