"""T2 (plan 2.6): how many true bonds lie on a ridge, and how much ridge lies on a true bond.

The truth sits at the pose the 09 scorer found for it in experiment 11 (truth_pose.npz). Each bond is drawn as a
line on the simulation grid and moved into measured pixels with afm2struct.score.pose_image, the exact transform the
scorer applies to simulated images. A heavy-atom bond is found if at least 70% of its pixels lie within 0.4 Å of a
ridge pixel (recall). A ridge pixel inside the mask is correct if it lies within 0.4 Å of any bond, X-H included
(precision), because CO-tip images also show ridges along C-H bonds.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from afm2struct.score import Match, pose_image

from .fuse import UP

TOL_A, FRAC = 0.4, 0.7
COV = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 16: 1.05, 17: 1.02, 35: 1.20}


def bonds(Z, xyz):
    out = []
    for i in range(len(Z)):
        for j in range(i + 1, len(Z)):
            if np.linalg.norm(xyz[i] - xyz[j]) < 1.2 * (COV.get(int(Z[i]), 0.8) + COV.get(int(Z[j]), 0.8)):
                out.append((i, j, bool(Z[i] > 1 and Z[j] > 1)))
    return out


def bond_masks(tp) -> tuple[list[np.ndarray], list[bool]]:
    """One boolean mask per bond on the measured grid."""
    Z, xyz = tp["Z"], tp["xyz"]
    window, pix = float(tp["window"]), int(tp["pix"])
    m = Match(0.0, [], int(tp["z0_index"]), float(tp["angle"]), bool(tp["mirror"]), tuple(int(v) for v in tp["shift_px"]))
    H, W = int(tp["H"]), int(tp["W"])
    out, heavy = [], []
    for i, j, hv in bonds(Z, xyz):
        img = np.zeros((pix, pix))
        for t in np.linspace(0, 1, 60):
            x, y = xyz[i][:2] * (1 - t) + xyz[j][:2] * t
            r = int(round((x + window / 2) / window * (pix - 1))); c = int(round((y + window / 2) / window * (pix - 1)))
            if 0 <= r < pix and 0 <= c < pix:
                img[r, c] = 1.0
        P = pose_image(img, float(tp["sim_px"]), float(tp["meas_px"]), H, W, m)
        out.append(P > 0.25 * max(P.max(), 1e-9)); heavy.append(hv)
    return out, heavy


def to_fine(a: np.ndarray) -> np.ndarray:
    """Measured-grid mask -> fine grid (ndi.zoom keeps the corners, as fuse.up does)."""
    return ndi.zoom(a.astype(float), UP, order=1) > 0.5


def score(sk: np.ndarray, mask: np.ndarray, px_fine: float, bm: list, heavy: list) -> dict:
    d_ridge = ndi.distance_transform_edt(~sk) * px_fine
    found = []
    for b, hv in zip(bm, heavy):
        if hv:
            f = to_fine(b)
            found.append(bool(f.any() and (d_ridge[f] <= TOL_A).mean() >= FRAC))
    allb = np.zeros_like(sk)
    for b in bm:
        allb |= to_fine(b)
    d_bond = ndi.distance_transform_edt(~allb) * px_fine
    rp = sk & mask
    prec = float((d_bond[rp] <= TOL_A).mean()) if rp.any() else 0.0
    return dict(recall=round(float(np.mean(found)) if found else 0.0, 3), precision=round(prec, 3),
                n_heavy_bonds=len(found), n_found=int(sum(found)), ridge_px=int(rp.sum()))
