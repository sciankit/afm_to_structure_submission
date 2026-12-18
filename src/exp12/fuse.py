"""P2 fusion (plan 2.3, decision D1): one image that keeps the sharpest detail from every height and from the current maps.

All sources are on the registered window, put on a grid twice as fine (cubic), high-passed (σ 2.5 Å, as the scorer)
and normalised inside the molecule mask. A molecule that is not flat is sharp at different heights in different places,
so the fusion works like focus stacking: an undecimated Laplacian pyramid, where each band takes a weighted mix of the
sources with weight ∝ (local band energy)^2, so the source with the most local detail dominates.
The held-out plane is never a source (plan 1: it is never shown to an agent).

  F0  closest Δf plane only (baseline)
  F1  pyramid fusion of the Δf planes
  F2  F1 + the current maps (sign matched to Δf), the design
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from afm2struct.score import highpass

UP = 2                        # the fused grid is UP times finer than the measurement
SIGMAS_A = (0.15, 0.3, 0.6, 1.2)  # band edges in Å; finer than 0.15 Å is noise (TOAT check, 17 Dec about 15:00)


def up(a: np.ndarray) -> np.ndarray:
    return ndi.zoom(a, UP, order=3)


def mask_of(img: np.ndarray, px: float, dilate_A: float = 1.5) -> np.ndarray:
    """As afm2struct.score.molecule_mask, on one image: |Δf - median| above 15% of its maximum, largest blob."""
    d = np.abs(img - np.median(img))
    m = ndi.binary_fill_holes(ndi.gaussian_filter(d, 0.5 / px) > 0.15 * d.max())
    lab, n = ndi.label(m)
    if n > 1:
        m = lab == (1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1)))))
    return ndi.binary_dilation(m, iterations=max(1, int(round(dilate_A / px))))


def hp_norm(img: np.ndarray, px: float, mask: np.ndarray) -> np.ndarray:
    h = highpass(img, 2.5 / px)
    v = h[mask]
    return (h - v.mean()) / (v.std() + 1e-12)


def pyramid(srcs: list[np.ndarray], px: float, mask: np.ndarray, p: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Fuse same-size images. Returns the fused image and the per-source weight at the finest band.
    Weights use the band energy above each source's own noise (band energy off the molecule), so a far plane whose
    noise was scaled up by the normalisation does not win (TOAT check, 17 Dec about 15:00)."""
    sp = [sg / px for sg in SIGMAS_A]
    G = [[ndi.gaussian_filter(s, sp[0] / 2, mode="nearest")] + [ndi.gaussian_filter(s, sg, mode="nearest") for sg in sp] for s in srcs]
    fused = np.mean([g[-1] for g in G], axis=0)                       # base: the mean of the coarsest level
    off = ~ndi.binary_dilation(mask, iterations=int(round(1.0 / px)))
    w_fine = None
    for k, sg in enumerate(sp):
        bands = np.stack([g[k] - g[k + 1] for g in G])
        e = np.stack([ndi.gaussian_filter(b * b, 2 * sg, mode="nearest") for b in bands])
        noise = np.array([np.median(b[off] ** 2) if off.any() else 0.0 for b in bands])[:, None, None]
        w = np.maximum(e - 2 * noise, 0.0) ** p + 1e-12
        w /= w.sum(0, keepdims=True) + 1e-30
        fused = fused + (w * bands).sum(0)
        if k == 0:
            w_fine = w
    return fused, w_fine


def fuse(stack: dict) -> dict:
    """stack: dict from stack.npz (df, cur: H x W x n far to close; z; held_index; px). Returns F0, F1, F2, the mask on
    the fine grid, the source-height map (Å above the closest plane, weighted by the finest-band weights of F1) and the
    current sign used."""
    df, cur, z, px = stack["df"], stack["cur"], np.asarray(stack["z"], float), float(stack["px"])
    keep = [j for j in range(df.shape[2]) if j != int(stack["held_index"])]
    pf = px / UP
    mask = mask_of(up(df[:, :, -1]), pf)
    D = [hp_norm(up(df[:, :, j]), pf, mask) for j in keep]
    C, signs = [], []
    for j, dj in zip(keep, D):
        c = hp_norm(up(cur[:, :, j]), pf, mask)
        sgn = 1.0 if np.corrcoef(c[mask], dj[mask])[0, 1] >= 0 else -1.0
        C.append(sgn * c); signs.append(sgn)
    F0 = D[-1]
    F1, w1 = pyramid(D, pf, mask)
    F2, _ = pyramid(D + C, pf, mask)
    height = (w1 * z[keep][:, None, None]).sum(0)
    # ridge mask: the bright (repulsive) side of the closest plane only, so the dark halo around the molecule is out
    cl = up(df[:, :, -1])
    dpos = ndi.gaussian_filter(cl - np.median(cl), 0.5 / pf)
    rm = ndi.binary_fill_holes(dpos > 0.15 * dpos.max())
    lab, n = ndi.label(rm)
    if n > 1:
        rm = lab == (1 + int(np.argmax(ndi.sum(rm, lab, range(1, n + 1)))))
    rm = ndi.binary_dilation(rm, iterations=max(1, int(round(0.5 / pf))))
    out = dict(F0=F0, F1=F1, F2=F2, mask=mask, ridge_mask=rm, height=height, px_fine=pf, current_sign=signs,
               sources_z=[round(float(z[j]), 3) for j in keep])
    for k in ("F0", "F1", "F2"):                                      # same scale for every version
        v = out[k][mask]
        out[k] = (out[k] - v.mean()) / (v.std() + 1e-12)
    return out
