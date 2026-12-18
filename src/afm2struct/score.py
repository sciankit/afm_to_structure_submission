"""Compare a simulated Δf stack with measured Δf planes.

Score = weighted mean over measured planes of the normalised cross-correlation (NCC) inside a
mask around the measured molecule, after a high-pass filter, maximised over: height offset z0,
in-plane rotation, mirror, and lateral shift.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi


@dataclass
class Measurement:
    planes: np.ndarray            # (H, W, n) Δf in Hz, index 0 = farthest plane
    px: float                     # Å per pixel
    dz_planes: float              # Å between consecutive measured planes
    name: str = ""
    current: np.ndarray | None = None   # (H, W) I map, optional (not scored yet)
    z_offsets: list | None = None       # Å above the closest plane, per plane (far to close); overrides dz_planes

    def offsets_idx(self, sim_dz: float) -> list[int]:
        """Simulated-plane index of each measured plane relative to the farthest one."""
        n = self.planes.shape[2]
        o = self.z_offsets if self.z_offsets is not None else [(n - 1 - j) * self.dz_planes for j in range(n)]
        return [int(round((o[0] - o[j]) / sim_dz)) for j in range(n)]


@dataclass
class Match:
    score: float
    per_plane: list
    z0_index: int                 # simulated plane index matched to the farthest measured plane
    angle: float
    mirror: bool
    shift_px: tuple


def highpass(img: np.ndarray, sigma_px: float) -> np.ndarray:
    return img - ndi.gaussian_filter(img, sigma_px, mode="nearest")


def _norm(a, m):
    v = a[m]
    return (a - v.mean()) / (v.std() + 1e-12)


def molecule_mask(meas: Measurement, dilate_A: float = 1.0) -> np.ndarray:
    img = meas.planes[:, :, -1]
    d = np.abs(img - np.median(img))
    m = ndi.gaussian_filter(d, 0.5 / meas.px) > 0.15 * d.max()
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n > 1:                                   # keep the largest blob
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    return ndi.binary_dilation(m, iterations=max(1, int(round(dilate_A / meas.px))))


def plane_weights(n: int) -> np.ndarray:
    w = np.array([0.5, 1, 2, 3], float)          # PLAN: near heights weighted 3, 2, 1, 0.5
    return w[-n:] if n <= 4 else np.r_[np.full(n - 4, 0.5), w]


def match(meas: Measurement, sim: np.ndarray, sim_px: float, sim_dz: float, z0_range: range,
          hp_sigma_A: float = 2.5, angles_coarse=10.0, angle_fine=2.0, max_shift_A=3.0,
          mask: np.ndarray | None = None, angle_seeds: list | None = None, n_refine: int = 1) -> Match:
    """Best NCC of `sim` (H, W, nz) against `meas`. angle_seeds: coarse angles to try (default: full circle);
    pass the best angle of an earlier candidate (and +180) to skip the full rotation search.
    n_refine (experiment 09, P1): refine around the best n coarse (angle, mirror) pairs, not only the best one."""
    if abs(sim_px - meas.px) > 1e-6:
        sim = ndi.zoom(sim, (sim_px / meas.px, sim_px / meas.px, 1), order=1)
    H, W, n = meas.planes.shape
    sim = _fit_shape(sim, H, W)
    rel = meas.offsets_idx(sim_dz)
    mask = molecule_mask(meas) if mask is None else mask
    w = plane_weights(n)
    sig = hp_sigma_A / meas.px
    M = np.stack([_norm(highpass(meas.planes[:, :, j], sig), mask) for j in range(n)], -1)
    S = np.stack([highpass(sim[:, :, k], sig) for k in range(sim.shape[2])], -1)
    Mf = np.fft.rfft2(M * mask[..., None], axes=(0, 1))
    maxs = int(round(max_shift_A / meas.px))

    def evaluate(angle, mirror):
        R = S[:, ::-1] if mirror else S
        R = ndi.rotate(R, angle, axes=(0, 1), reshape=False, order=1, mode="constant", cval=0.0)
        best = None
        for z0 in z0_range:
            idx = [z0 + r for r in rel]
            if idx[0] < 0 or idx[-1] >= R.shape[2]:
                continue
            P = R[:, :, idx]
            c = np.fft.irfft2(Mf * np.conj(np.fft.rfft2(P, axes=(0, 1))), s=(H, W), axes=(0, 1))
            c = (c * w).sum(-1)
            c = np.roll(c, (maxs, maxs), (0, 1))[: 2 * maxs + 1, : 2 * maxs + 1]
            i, k = np.unravel_index(np.argmax(c), c.shape)
            sh = (i - maxs, k - maxs)
            Ps = np.roll(P, sh, (0, 1))
            pp = [float((_norm(Ps[:, :, j], mask)[mask] * M[:, :, j][mask]).mean()) for j in range(n)]
            sc = float((np.array(pp) * w).sum() / w.sum())
            if best is None or sc > best.score:
                best = Match(sc, pp, z0, angle, mirror, sh)
        return best

    coarse = np.arange(0, 360, angles_coarse) if angle_seeds is None else angle_seeds
    cands = sorted((c for c in [evaluate(a, m) for m in (False, True) for a in coarse] if c), key=lambda c: -c.score)
    best = cands[0]
    for start in cands[:max(1, n_refine)]:
        for a in np.arange(start.angle - angles_coarse / 2, start.angle + angles_coarse / 2 + 1e-9, angle_fine):
            c = evaluate(float(a), start.mirror)
            if c and c.score > best.score:
                best = c
    return best


def plane_score(img: np.ndarray, px: float, sim: np.ndarray, sim_px: float, index: int, m: Match,
                mask: np.ndarray, hp_sigma_A: float = 2.5) -> float:
    """NCC of one extra measured plane (e.g. a held-out height) against simulated plane `index`,
    in the pose `m` found on the other planes (same zoom, mirror, rotation and shift as match())."""
    if abs(sim_px - px) > 1e-6:
        sim = ndi.zoom(sim, (sim_px / px, sim_px / px, 1), order=1)
    H, W = img.shape
    sig = hp_sigma_A / px
    P = highpass(_fit_shape(sim, H, W)[:, :, index], sig)
    P = P[:, ::-1] if m.mirror else P
    P = ndi.rotate(P, m.angle, reshape=False, order=1, mode="constant", cval=0.0)
    P = np.roll(P, m.shift_px, (0, 1))
    M = _norm(highpass(img, sig), mask)
    return float((_norm(P, mask)[mask] * M[mask]).mean())


def pose_image(img: np.ndarray, sim_px: float, px: float, H: int, W: int, m: Match) -> np.ndarray:
    """Put a 2D image on the simulation grid into measurement pixels in the pose `m`
    (the same zoom, crop, mirror, rotation and shift that match() applies to the simulated stack)."""
    if abs(sim_px - px) > 1e-6:
        img = ndi.zoom(img, sim_px / px, order=1)
    P = _fit_shape(img[..., None], H, W)[:, :, 0]
    P = P[:, ::-1] if m.mirror else P
    P = ndi.rotate(P, m.angle, reshape=False, order=1, mode="constant", cval=0.0)
    return np.roll(P, m.shift_px, (0, 1))


VDW = {1: 1.2, 6: 1.7, 7: 1.55, 8: 1.52, 9: 1.47, 16: 1.8}


def atom_discs(Z: np.ndarray, xyz: np.ndarray, window: float, pix: int) -> np.ndarray:
    """1 inside the van der Waals disc of any atom, on the simulation grid (axis 0 = x), as simulate() places it."""
    g = np.linspace(0, window, pix)
    X, Y = np.meshgrid(g, g, indexing="ij")
    out = np.zeros((pix, pix))
    for z, (x, y, _) in zip(Z, xyz):
        out[(X - x - window / 2) ** 2 + (Y - y - window / 2) ** 2 <= VDW.get(int(z), 1.7) ** 2] = 1.0
    return out


def current_footprint(cur: np.ndarray, px: float, k_sigma: float = 10.0) -> np.ndarray:
    """Molecule outline from a current map: pixels whose current lies more than k_sigma noise SDs from the
    bare-Cu level (the median), on the side the molecule shows. Noise SD from the median absolute deviation.
    Largest blob, holes filled."""
    d = np.median(cur) - cur                          # the molecule shows a more negative current here
    if np.percentile(d, 99.5) < -np.percentile(d, 0.5):
        d = -d
    d = ndi.gaussian_filter(d, 0.5 / px)
    sig = 1.4826 * np.median(np.abs(d - np.median(d)))
    m = ndi.binary_fill_holes(d > k_sigma * sig)
    lab, n = ndi.label(m)
    if n > 1:
        m = lab == (1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1)))))
    return m


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max(1, (a | b).sum()))


def _fit_shape(a, H, W):
    """Centre-crop or zero-pad the first two axes to (H, W)."""
    out = np.zeros((H, W) + a.shape[2:], a.dtype)
    h, w_ = min(H, a.shape[0]), min(W, a.shape[1])
    ys, xs = (a.shape[0] - h) // 2, (a.shape[1] - w_) // 2
    yd, xd = (H - h) // 2, (W - w_) // 2
    out[yd:yd + h, xd:xd + w_] = a[ys:ys + h, xs:xs + w_]
    return out
