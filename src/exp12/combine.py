"""P4 first guess: ASD-AFM atoms + multi-height bond-ridge map -> atoms and bonds (experiment 12, 17 Dec 2026).

User, 17 Dec about 15:47: "the bond ridge map they have and the map we have can help us get those better /
Combined asd images to get a initial guess predicted atoms and bonds".

Ridge map: the collaborator-style map (ridge_panel.png). Per height: registration edges filled and lines
corrected (asd.clean_stack, no smoothing), Gaussian 0.15 A, x2 zoom, multi-scale Hessian ridge strength
(-lambda_min, scale-normalised), each height scaled to its 99.5th percentile inside the molecule mask, mean over heights.
Atoms: peaks of the ASD height map (8-fold averaged), with a local threshold (peak / local max within LOCAL_A)
so one bright spot does not hide weak atoms, and a ridge check at the peak.
Bonds: atom pairs BOND_MIN_A..BOND_MAX_A apart whose connecting line is bright on the ridge map
(mean over the middle 60 %), at most MAX_DEG bonds per atom (weakest dropped).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import asd
from .fuse import mask_of

UP = 2


def ridge_strength(img: np.ndarray, px: float, scales: tuple) -> np.ndarray:
    best = np.zeros_like(img)
    for s in scales:
        sp = s / px
        hrr = ndi.gaussian_filter(img, sp, order=(2, 0))
        hcc = ndi.gaussian_filter(img, sp, order=(0, 2))
        hrc = ndi.gaussian_filter(img, sp, order=(1, 1))
        lmin = (hrr + hcc) / 2 - np.sqrt(((hrr - hcc) / 2) ** 2 + hrc ** 2)
        best = np.maximum(best, sp ** 2 * np.maximum(0, -lmin))
    return best


def ridge_map(S: dict, scales: tuple = (0.35, 0.5), zmax: float | None = None) -> np.ndarray:
    """Ridge map on the measured grid zoomed xUP (09 orientation), 0 outside the molecule mask, ~[0, 1]."""
    px = float(S["px"])
    C = asd.clean_stack(S, smooth_A=0.0)
    df, z = C["df"], np.asarray(S["z"])
    m = mask_of(df[:, :, -1], px, 2.0)
    mu = ndi.zoom(m.astype(float), UP, order=1) > 0.5
    R = []
    for j in range(df.shape[2]):
        if zmax is not None and z[j] > zmax:
            continue
        a = ndi.zoom(ndi.gaussian_filter(df[:, :, j], 0.15 / px), UP, order=3)
        r = ridge_strength(a, px / UP, scales)
        R.append(np.where(mu, r / (np.percentile(r[mu], 99.5) + 1e-12), 0))
    rid = np.mean(R, 0)
    return rid / (np.percentile(rid[mu], 99.5) + 1e-12)


def ridge_on_model(rid: np.ndarray, g: dict, shape: tuple) -> np.ndarray:
    """Resample the zoomed ridge map onto the ASD model grid (same mapping as asd.model_to_meas)."""
    Hm, Wm = int(g["H_meas"]), int(g["W_meas"])
    rr, cc = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    P = asd.model_to_meas(np.c_[rr.ravel(), cc.ravel()], g)
    zr = P[:, 0] * (rid.shape[0] - 1) / (Hm - 1)
    zc = P[:, 1] * (rid.shape[1] - 1) / (Wm - 1)
    return ndi.map_coordinates(rid, [zr, zc], order=1, mode="constant").reshape(shape)


def pick_atoms(height: np.ndarray, ridge: np.ndarray, thr: float, local_A: float | None, ridge_min: float) -> np.ndarray:
    """Peaks on the ASD height map (model grid). local_A None -> global threshold (thr x map max)."""
    r = int(round(asd.PEAK_SEP_A / asd.RES_A))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    sm = ndi.gaussian_filter(height, 0.6)
    loc = sm == ndi.maximum_filter(sm, footprint=yy ** 2 + xx ** 2 <= r * r)
    if local_A is None:
        loc &= sm > thr * sm.max()
    else:
        L = int(round(local_A / asd.RES_A))
        ly, lx = np.mgrid[-L:L + 1, -L:L + 1]
        loc &= sm > thr * ndi.maximum_filter(sm, footprint=ly ** 2 + lx ** 2 <= L * L)
        loc &= sm > 0.1 * sm.max()                      # floor: no peaks in the empty background
    if ridge_min > 0:
        k = int(round(0.3 / asd.RES_A))
        loc &= ndi.maximum_filter(ridge, size=2 * k + 1) >= ridge_min
    return np.argwhere(loc).astype(float)


def bond_score(ridge: np.ndarray, a: np.ndarray, b: np.ndarray, n: int = 15) -> float:
    t = np.linspace(0.2, 0.8, n)
    pts = a[None] + t[:, None] * (b - a)[None]
    return float(ndi.map_coordinates(ridge, pts.T, order=1).mean())


def ridge_bonds(P: np.ndarray, ridge: np.ndarray, bond_min: float, max_deg: int = 4,
                bond_max_A: float = asd.BOND_MAX_A) -> list[tuple[int, int]]:
    """P on the model grid. Pairs in the bond length window with ridge support; per-atom degree cap."""
    cand = []
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            d = np.hypot(*(P[i] - P[j])) * asd.RES_A
            if asd.BOND_MIN_A <= d <= bond_max_A:
                s = bond_score(ridge, P[i], P[j]) if bond_min > 0 else 1.0
                if s >= bond_min:
                    cand.append((s, i, j))
    deg = np.zeros(len(P), int)
    out = []
    for s, i, j in sorted(cand, reverse=True):
        if deg[i] < max_deg and deg[j] < max_deg:
            out.append((i, j)); deg[i] += 1; deg[j] += 1
    return out


def first_guess(pred: dict, ridge_model: np.ndarray, p: dict) -> dict:
    """pred: asd.predict output (or saved asd.npz with a grid). Returns atoms (model grid and measured px) and bonds."""
    Pm = pick_atoms(pred["height"], ridge_model, p["thr"], p["local_A"], p["ridge_atom"])
    bmax = p.get("bond_max_A", asd.BOND_MAX_A)
    if p.get("thr2"):                                   # gap filling: weaker peaks joined to the graph by ridges
        C = pick_atoms(pred["height"], ridge_model, p["thr2"], p["local_A"], 0.0)
        C = [c for c in C if len(Pm) == 0 or np.hypot(*(Pm - c).T).min() * asd.RES_A > 0.9]
        changed = True
        while changed and C:
            changed = False
            for k, c in enumerate(C):
                d = np.hypot(*(Pm - c).T) * asd.RES_A
                nb = [i for i in np.where((d >= asd.BOND_MIN_A) & (d <= bmax))[0]
                      if bond_score(ridge_model, Pm[i], c) >= p["rb2"]]
                if len(nb) >= p.get("links", 2) and d.min() > 0.9:
                    Pm = np.vstack([Pm, c]); C.pop(k); changed = True
                    break
    B = ridge_bonds(Pm, ridge_model, p["ridge_bond"], p.get("max_deg", 4), bmax)
    Pmeas = asd.model_to_meas(Pm, pred["grid"]) if len(Pm) else np.zeros((0, 2))
    return dict(P_model=Pm, P=Pmeas, bonds=B)


# ------------------------------------------------------------------ ring centres (run 3, user 17 Dec about 17:00:
# "ridge mapping to fused should be taken care"). A ring centre is an enclosed low-ridge hole inside the molecule.
# Two fused rings share a bond, so their centres are about 2.4-2.9 Å apart; two rings joined by a single bond are
# about 4.3 Å apart with no ring between them.
FUSED_A = (2.0, 3.1)
LINKED_A = (3.6, 5.2)


def ring_centres(rid: np.ndarray, pf: float, rim: float = 0.10, need: int = 11, r_A: float = 1.8) -> np.ndarray:
    """rid: ridge map (zoomed grid, 0 outside the molecule), pf its pixel size. A ring centre is a local minimum
    (at least 1.6 Å from another) whose surroundings rise by at least `rim` within r_A on `need` of 12 rays.
    Returns ring centres (row, col)."""
    sm = ndi.gaussian_filter(rid, 0.12 / pf)
    mol = ndi.binary_erosion(ndi.binary_fill_holes(rid > 0.02), iterations=max(1, int(round(0.8 / pf))))
    r = int(round(0.8 / pf))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    loc = (sm == ndi.minimum_filter(sm, footprint=yy ** 2 + xx ** 2 <= r * r)) & mol
    ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    t = np.linspace(0.3, r_A, 12) / pf
    out = []
    for (y, x) in np.argwhere(loc):
        v0 = sm[y, x]
        ok = 0
        for a in ang:
            pts = np.c_[y + t * np.sin(a), x + t * np.cos(a)]
            ok += ndi.map_coordinates(sm, pts.T, order=1).max() >= v0 + rim
        if ok >= need:
            out.append((float(y), float(x)))
    return np.array(out).reshape(-1, 2)


def ring_pairs(C: np.ndarray, pf: float) -> list[dict]:
    """Neighbouring ring centres: 'fused' (shared bond) or 'single-bond link?' (no common fused neighbour)."""
    D = np.hypot(C[:, None, 0] - C[None, :, 0], C[:, None, 1] - C[None, :, 1]) * pf
    fused = (D >= FUSED_A[0]) & (D <= FUSED_A[1])
    out = []
    for i in range(len(C)):
        for j in range(i + 1, len(C)):
            if fused[i, j]:
                out.append(dict(a=i + 1, b=j + 1, d_A=round(float(D[i, j]), 2), kind="fused"))
            elif LINKED_A[0] <= D[i, j] <= LINKED_A[1] and not (fused[i] & fused[j]).any():
                mid = (C[i] + C[j]) / 2
                if np.hypot(*(C - mid).T).min() * pf > 1.2:          # no ring in between
                    out.append(dict(a=i + 1, b=j + 1, d_A=round(float(D[i, j]), 2), kind="single-bond link?"))
    return out
