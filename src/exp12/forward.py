"""Forward pass (plan 2.4): one SMILES -> 3D structure, simulated Δf stack, pose and score on one molecule's data.

It calls the frozen 09 evaluator (RDKit, MACE-OFF23, GFN2-xTB, ppafm CO tip, masked high-pass NCC over rotation,
mirror, shift and height) on the experiment 12 ingest folder, then rescans height and shift with the experiment 10
scorer for the two scores D2 chooses between: V0 (the 09 score) and V4 (07 height scale 0.6, amplitude 1.5 Å).
It also puts the simulated planes and the heavy atoms into measured pixels at the 09 pose, for the comparison step.
Nothing here changes the 09 code.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy import ndimage as ndi

from . import EXP, ROOT

sys.path[:0] = [str(ROOT / "scripts")]
import diag10_scorer as d10  # noqa: E402
import solve  # noqa: E402
from afm2struct.score import pose_image  # noqa: E402
from afm2struct.search import formula  # noqa: E402
from afm2struct.sim import simulate  # noqa: E402

SYM = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 16: "S", 17: "Cl", 35: "Br"}


def index_update(index_file, smi: str, rec) -> dict:
    """Add one record to a cache index that several processes may share: under an exclusive lock, re-read the
    index on disk, merge, and replace the file atomically. Returns the merged index. (Runs 3 and 4 shared one
    cache on 17 Dec; each process rewrote the whole index from memory and numbered files by its own count, so
    they overwrote each other's simulations. Keys are now a hash of the SMILES.)"""
    index_file = str(index_file)
    with open(index_file + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            disk = json.load(open(index_file)) if os.path.exists(index_file) else {}
            disk[smi] = rec
            tmp = f"{index_file}.{os.getpid()}.tmp"
            json.dump(disk, open(tmp, "w"), indent=1)
            os.replace(tmp, index_file)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    return disk


def cache_key(smi: str) -> str:
    return hashlib.sha1(smi.encode()).hexdigest()[:16]


def ring_sizes(smi: str) -> list[int]:
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    return sorted(len(r) for r in m.GetRingInfo().AtomRings()) if m else []


class Forward:
    def __init__(self, name: str, wall_k: float | None = None, df_outline: bool = False, noq: bool = False):
        """wall_k: strength of the flattening wall in the MACE relaxation (eV/Å²). None keeps the 09 value (0.05).
        Set by patching the evaluator's prepare() in this process only; the 09 files are not changed. A run with
        another wall gets its own score cache (forward_wall<k>/). User, 17 Dec about 16:50: "set the wall"."""
        self.name = name
        self.wall_k = wall_k
        if wall_k is not None:
            import functools
            import afm2struct.geom as _geom
            import afm2struct.search as _search
            _search.prepare = functools.partial(_geom.prepare, wall_k=wall_k)
        self.out = EXP / "processing" / name
        self.c = solve.config()                                       # 09 freeze: refuses if the 09 code changed
        self.ev, self.meas, self.held, self.gap, self.info = solve.evaluator(self.out, self.c)
        self.s = self.ev.s
        self.imgs = [self.meas.planes[:, :, j] for j in range(self.meas.planes.shape[2])]
        self.offs = list(self.info["z_offsets_A"])
        self.fine = self.s.model_copy(update=dict(amplitude=1.5, dz=d10.FINE_DZ,
                                                  n_planes=int(round(self.s.n_planes * self.s.dz / d10.FINE_DZ))))
        self.dir = self.out / (("forward" if wall_k is None else f"forward_wall{wall_k}") + ("_dfoutline" if df_outline else ""))
        self.outline = None
        if df_outline:
            # run 3 (user, 17 Dec about 17:00): the current-map outline covers only part of M1, so the footprint
            # rule and the size text use the bright region of the closest Δf plane instead
            from .fuse import mask_of
            m = mask_of(self.meas.planes[:, :, -1], self.meas.px, 0.0)
            lab, n = ndi.label(m)
            m = lab == (1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1))))) if n > 1 else m
            self.ev.footprint = m
            y, x = np.nonzero(m)
            P = np.c_[y, x] * self.meas.px; P = P - P.mean(0)
            Q = P @ np.linalg.eigh(np.cov(P.T))[1]
            self.outline = dict(length_A=round(float(np.ptp(Q[:, 1])), 1), width_A=round(float(np.ptp(Q[:, 0])), 1),
                                area_A2=int(round(m.sum() * self.meas.px ** 2)))
        self.noq = noq
        if noq:
            # charges-off evaluator (user, 17 Dec about 20:06: "in the m1 run3 / Change the evaluator to this charge off
            # evaluator"): ppafm without point-charge electrostatics for both the V0 and the V4 stacks, as in
            # scripts/exp12_noq_test.py, with its own cache (<dir>_noq/)
            self.s = self.ev.s = self.s.model_copy(update=dict(electrostatics=False))
            self.fine = self.fine.model_copy(update=dict(electrostatics=False))
            self.dir = self.out / (self.dir.name + "_noq")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_file = self.dir / "index.json"
        self.index = json.load(open(self.index_file)) if self.index_file.exists() else {}

    # ------------------------------------------------------------------ scoring
    def __call__(self, smiles: str) -> dict | None:
        smi = solve.canonical(smiles)
        if smi is None:
            return None
        if smi not in self.index and self.index_file.exists():   # another process may have simulated it
            self.index = json.load(open(self.index_file))
        if smi in self.index:
            return self.index[smi]
        t = time.time()
        r = self.ev(smi, edit="exp12")
        if r is None:
            self.index = index_update(self.index_file, smi, None)
            return None
        X, m = self.ev.stacks[r.smiles]
        g = self.ev.geoms[r.smiles]
        held_img, held_off = self.held["img"], self.held["offset"]
        R0 = d10.posed(X, self.s, self.meas, m.angle, m.mirror)
        v0 = d10.scan(R0, self.imgs, self.offs, d10.W09, held_img, held_off, 1.0, self.s.dz, self.ev.mask, self.meas.px, False, 0)
        R4 = d10.posed(simulate(g, self.fine), self.fine, self.meas, m.angle, m.mirror)
        v4 = d10.scan(R4, self.imgs, self.offs, d10.W09, held_img, held_off, 0.6, d10.FINE_DZ, self.ev.mask, self.meas.px, False, 0)
        H, W, _ = self.meas.planes.shape
        idx = [m.z0_index + k for k in self.meas.offsets_idx(self.s.dz)]
        sim = np.stack([pose_image(X[:, :, i], self.s.px, self.meas.px, H, W, m) for i in idx], -1)
        heavy = [i for i, z in enumerate(g.Z) if z > 1]
        atoms = self.atoms_px([g.xyz[i] for i in heavy], m, H, W)
        key = cache_key(r.smiles)
        np.savez_compressed(self.dir / f"{key}.npz", sim=sim, atoms_px=atoms, Z=np.asarray(g.Z)[heavy],
                            xyz=np.asarray(g.xyz)[heavy])
        rec = dict(key=key, smiles=r.smiles, formula=formula(r.smiles), rings=ring_sizes(r.smiles),
                   n_heavy=len(heavy), score09=r.score, iou=r.iou,
                   V0=dict(score=round(v0[0], 5), held_out=round(v0[1], 4), per_plane=[round(x, 4) for x in v0[2]], z=v0[3]),
                   V4=dict(score=round(v4[0], 5), held_out=round(v4[1], 4), per_plane=[round(x, 4) for x in v4[2]], z=v4[3]),
                   angle=m.angle, mirror=m.mirror, shift_px=[int(v) for v in m.shift_px], z0_index=m.z0_index,
                   seconds=round(time.time() - t, 1))
        self.index = index_update(self.index_file, r.smiles, rec)
        return rec

    def atoms_px(self, xyz: list, m, H: int, W: int) -> np.ndarray:
        """Heavy-atom positions in measured pixels (row, col) at the pose m: each atom is drawn as a small spot on
        the simulation grid and moved with pose_image, the transform the scorer uses (as the T2 bond check)."""
        window, pix = float(self.s.window), int(self.s.pix)
        out = []
        for p in xyz:
            img = np.zeros((pix, pix))
            r = (p[0] + window / 2) / window * (pix - 1); c = (p[1] + window / 2) / window * (pix - 1)
            ri, ci = int(round(r)), int(round(c))
            if 0 <= ri < pix and 0 <= ci < pix:
                img[ri, ci] = 1.0
            img = ndi.gaussian_filter(img, 1.0)
            P = np.clip(pose_image(img, self.s.px, self.meas.px, H, W, m), 0, None)
            if P.sum() <= 0:
                out.append([np.nan, np.nan]); continue
            rr, cc = np.indices(P.shape)
            out.append([float((rr * P).sum() / P.sum()), float((cc * P).sum() / P.sum())])
        return np.array(out)

    def load(self, smi: str) -> dict:
        rec = self.index[smi]
        z = np.load(self.dir / f"{rec['key']}.npz")
        return dict(rec, sim=z["sim"], atoms_px=z["atoms_px"], Z=z["Z"], xyz=z["xyz"])

    def sigma(self, smi: str) -> float:
        """SD of the 09 score over the six 09 tip settings (stage_sigma), for a molecule with no sigma yet."""
        from afm2struct.geom import prepare
        from afm2struct.search import Evaluator, best_over_poses
        f = self.out / "sigma.json"
        if f.exists():
            return json.load(open(f))["sigma"]
        tip = {}
        for nm, kw in solve.TIP.items():
            sv = self.s.model_copy(update=kw)
            evv = Evaluator(self.meas, settings=sv, z0_min=self.gap, full_rotation=True, n_refine=self.c["n_refine"])
            evv.mask = self.ev.mask
            sims = ((g, simulate(g, sv)) for g in prepare(smi, seed=self.c["conf_seed"]))
            tip[nm] = best_over_poses(sims, [evv], None, propagate=False, n_refine=self.c["n_refine"])[0][0].score
        s = float(np.std(list(tip.values()), ddof=1))
        json.dump(dict(sigma=s, tip=tip, on=smi), open(f, "w"), indent=1)
        return s
