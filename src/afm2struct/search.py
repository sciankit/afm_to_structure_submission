"""Beam search over candidate structures with a pluggable proposer (random baseline or Claude)."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict

import numpy as np

from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from afm2struct.edits import neighbors
from afm2struct.geom import canonical, prepare
from afm2struct.score import Measurement, atom_discs, iou, match, molecule_mask, pose_image
from afm2struct.sim import SimSettings, simulate


@dataclass
class Scored:
    smiles: str
    score: float
    per_plane: list
    angle: float
    mirror: bool
    face: int
    parent: str | None = None
    edit: str | None = None
    reason: str | None = None
    round: int = 0
    seconds: float = 0.0
    z0_index: int | None = None
    iou: float | None = None           # footprint overlap with the current map (experiment 06, P4)
    rank: float | None = None          # score after the complexity and formula costs (P5, P6); None = vetoed


def pose_seeds(a: float) -> list[float]:
    """Coarse angles for a related pose: the angle, +180, and their mirror images (a flipped face mirrors y)."""
    return sorted({round(x % 360, 1) for x in (a, a + 180, -a, 180 - a)})


def best_over_poses(sims, evs, angle_seeds=None, propagate=True, n_refine=1):
    """The one scoring path (E9). sims: iterable of (geometry, simulated stack). evs: Evaluators (one per
    measurement). For each measurement: angle_seeds=None runs the full rotation search on the first pose, and
    later poses start from pose_seeds() of that angle (propagate=False: every pose gets the given angle_seeds,
    the experiment 03/04 behaviour). Returns [(Match, geometry, stack)] per measurement."""
    best = [None] * len(evs)
    seeds = [angle_seeds] * len(evs)
    for g, X in sims:
        for i, ev in enumerate(evs):
            m = match(ev.meas, X, sim_px=ev.s.px, sim_dz=ev.s.dz, z0_range=ev.z0_range, mask=ev.mask,
                      angle_seeds=seeds[i], n_refine=n_refine)
            if seeds[i] is None and propagate:
                seeds[i] = pose_seeds(m.angle)
            if best[i] is None or m.score > best[i][0].score:
                best[i] = (m, g, X)
    return best


class Evaluator:
    """Scores SMILES against one measurement. Caches results; counts evaluated candidates."""

    def __init__(self, meas: Measurement, settings: SimSettings | None = None, z0_min: int = 0,
                 per_seed_rotation: bool = False, footprint=None, conf_seed: int = 7, full_rotation: bool = False,
                 n_refine: int = 1):
        """per_seed_rotation (experiment 06, P2): every seed gets the full rotation search, and a descendant
        starts from its parent's angle. False keeps the old behaviour (the first candidate's angle for all).
        footprint: boolean outline in measurement pixels; each candidate's IoU with it is recorded (P4)."""
        self.meas = meas
        self.per_seed_rotation = per_seed_rotation
        self.full_rotation = full_rotation      # experiment 09, P1: full rotation search for every pose, path-free
        self.n_refine = n_refine
        self.footprint = footprint
        self.conf_seed = conf_seed
        self.s = settings or SimSettings(z_far=9.5, n_planes=26)
        span = meas.offsets_idx(self.s.dz)[-1]
        # z0 = simulated index of the farthest measured plane; z0_min leaves room for a held-out farther plane
        self.z0_range = range(z0_min, self.s.n_planes - span) if meas.z_offsets is not None \
            else range(0, self.s.n_planes - 6)
        self.mask = molecule_mask(meas)
        self.cache: dict[str, Scored] = {}
        self.angle_seeds = None
        self.n_eval = 0
        self.failed: set[str] = set()          # SMILES that could not be embedded or relaxed
        self.stacks: dict[str, tuple] = {}     # smiles -> (sim stack of best pose, Match) for difference maps
        self.geoms: dict = {}                  # smiles -> Geometry of the best pose (for drawing)

    def outline(self, g, m) -> np.ndarray:
        """The candidate's atoms (van der Waals discs) in measurement pixels, in the matched pose."""
        H, W = self.meas.planes.shape[:2]
        return pose_image(atom_discs(g.Z, g.xyz, self.s.window, self.s.pix), self.s.px, self.meas.px, H, W, m) > 0.5

    def footprint_iou(self, g, m) -> float | None:
        return None if self.footprint is None else round(iou(self.outline(g, m), self.footprint), 4)

    def __call__(self, smiles, parent=None, edit=None, reason=None, rnd=0) -> Scored | None:
        smi = canonical(smiles)
        if smi is None:
            return None
        if smi in self.cache:
            return self.cache[smi]
        if smi in self.failed:
            return None
        t = time.time()
        try:
            poses = prepare(smi, seed=self.conf_seed)
        except Exception:
            self.failed.add(smi)
            return None
        if self.full_rotation:
            seeds = None
        elif self.per_seed_rotation:
            par = self.cache.get(canonical(parent)) if parent else None
            seeds = pose_seeds(par.angle) if par else None
        else:
            seeds = self.angle_seeds
        m, g, X = best_over_poses(((g, simulate(g, self.s)) for g in poses), [self], seeds,
                                  propagate=self.per_seed_rotation and not self.full_rotation,
                                  n_refine=self.n_refine)[0]
        if self.angle_seeds is None and not self.per_seed_rotation and not self.full_rotation:   # old: first candidate fixes the angle
            self.angle_seeds = [m.angle % 360, (m.angle + 180) % 360]
        self.n_eval += 1
        fp = self.footprint_iou(g, m)
        r = Scored(smi, round(m.score, 5), [round(x, 4) for x in m.per_plane], m.angle, m.mirror, g.face,
                   parent, edit, reason, rnd, round(time.time() - t, 1), z0_index=m.z0_index, iou=fp)
        self.cache[smi] = r
        self.stacks[smi] = (X, m)
        self.geoms[smi] = g
        return r


def formula(smiles: str) -> str:
    return CalcMolFormula(Chem.MolFromSmiles(smiles))


class RandomProposer:
    """Baseline: uniform random single edits of the beam members. With `formulas`, only edits
    whose product formula is in the list are drawn (the same constraint the Claude proposer sees)."""
    name = "random"

    def __init__(self, seed=0, formulas=None, off_list_per_round=0):
        """off_list_per_round > 0 (experiment 06, P6): the list is a prior, not a filter. Each round draws that
        many edits whose formula is off the list, and the rest from the list; the ranking charges off-list ones."""
        self.rng = np.random.default_rng(seed)
        self.formulas = set(formulas or [])
        self.off = off_list_per_round

    def _draw(self, pool, k):
        if not pool or k <= 0:
            return []
        idx = self.rng.choice(len(pool), size=min(k, len(pool)), replace=False)
        return [pool[i] for i in idx]

    def propose(self, beam: list[Scored], tried: set, n: int, **_) -> list[tuple]:
        if not self.off:                                   # unchanged from experiments 03 and 04
            pool = []
            for b in beam:
                pool += [(b.smiles, d, s, None) for d, s in neighbors(b.smiles)
                         if s not in tried and (not self.formulas or formula(s) in self.formulas)]
            return self._draw(pool, n)
        on, off, seen = [], [], set()
        for b in beam:
            for d, s in neighbors(b.smiles):
                if s in tried or s in seen:
                    continue
                seen.add(s)
                (on if not self.formulas or formula(s) in self.formulas else off).append((b.smiles, d, s, None))
        k_off = min(self.off, len(off), n)
        got = self._draw(on, n - k_off)
        return got + self._draw(off, n - len(got))


def posterior(results: list[Scored], T: float = 0.01, p_none: float = 0.1) -> list[tuple[str, float]]:
    """Softmax over explored candidates with a fixed 'none of these' mass. T and p_none are
    placeholders until fitted on the benchmark (PLAN: T fitted on pooled benchmark answers)."""
    s = np.array([r.score for r in results])
    w = np.exp((s - s.max()) / T)
    p = (1 - p_none) * w / w.sum()
    out = sorted(zip([r.smiles for r in results], p), key=lambda x: -x[1])
    return out + [("NONE_OF_THESE", p_none)]


def run_search(meas: Measurement, seeds: list[str], proposer, budget: int = 40, beam_k: int = 4,
               per_round: int = 6, rounds: int = 50, log=print, evaluator: Evaluator | None = None,
               target: str | None = None, rank=None) -> dict:
    """rank(Scored) -> float or None (vetoed). Default: the raw score. The beam and the final ranking use it."""
    rank = rank or (lambda r: r.score)
    ev = evaluator or Evaluator(meas)

    def key(r):
        v = rank(r)
        r.rank = None if v is None else round(v, 5)
        return -np.inf if v is None else v
    target = canonical(target) if target else None
    hist: list[Scored] = []
    first_hit = None
    n_failed = 0

    def add(r):
        nonlocal first_hit
        if r is not None and r not in hist:
            hist.append(r)
            if target and r.smiles == target and first_hit is None:
                first_hit = ev.n_eval
            log(f"  [{ev.n_eval:2d}] {r.score:.4f} {r.smiles}  <- {r.edit or 'seed'}")

    for s in seeds:
        add(ev(s, edit="seed"))
    for rnd in range(1, rounds + 1):
        if ev.n_eval >= budget:
            break
        beam = sorted((r for r in hist if key(r) > -np.inf), key=lambda r: -key(r))[:beam_k] or \
            sorted(hist, key=lambda r: -r.score)[:beam_k]
        props = proposer.propose(beam=beam, tried=set(ev.cache) | ev.failed,
                                 n=min(per_round, budget - ev.n_eval), history=hist, evaluator=ev)
        log(f"round {rnd}: {len(props)} proposals ({proposer.name})")
        if not props:
            break
        for parent, edit, smi, reason in props:
            if ev.n_eval >= budget:
                break
            r = ev(smi, parent=parent, edit=edit, reason=reason, rnd=rnd)
            if r is None:
                log(f"  [--] failed to embed {smi}  <- {edit}")
                n_failed += 1
            add(r)
    ranked = sorted(hist, key=lambda r: -key(r))
    ranked = [r for r in ranked if r.rank is not None] or ranked
    top1 = ranked[0].smiles if ranked else None
    return dict(proposer=proposer.name, n_eval=ev.n_eval, n_failed=n_failed, top1=top1, target=target,
                solved=(top1 == target) if target else None, first_hit=first_hit,
                posterior=posterior(ranked)[:6], history=[asdict(r) for r in hist])
