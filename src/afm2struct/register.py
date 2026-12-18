"""Lateral registration of a constant-height plane series (P1, experiment 06).

The tip drifts 2-3 px per scan in one direction, so the planes of one molecule do not line up. Each plane is
aligned to its closer neighbour by the peak of the cross-correlation of the high-passed images (with a parabolic
sub-pixel fit), and the steps are chained so every plane lines up with the closest one.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def _hp(img, sigma_px):
    return img - ndi.gaussian_filter(img, sigma_px, mode="nearest")


def _parabola(cm, c0, cp):
    d = cm - 2 * c0 + cp
    return 0.0 if abs(d) < 1e-12 else 0.5 * (cm - cp) / d


def step(a: np.ndarray, b: np.ndarray, sigma_px: float) -> np.ndarray:
    """Shift s (rows, cols), sub-pixel, such that b ≈ a moved by s."""
    A, B = _hp(a, sigma_px), _hp(b, sigma_px)
    A, B = A - A.mean(), B - B.mean()
    c = np.fft.irfft2(np.fft.rfft2(B) * np.conj(np.fft.rfft2(A)), s=a.shape)
    i, k = np.unravel_index(np.argmax(c), c.shape)
    H, W = c.shape
    di = _parabola(c[(i - 1) % H, k], c[i, k], c[(i + 1) % H, k])
    dk = _parabola(c[i, (k - 1) % W], c[i, k], c[i, (k + 1) % W])
    wrap = lambda v, n: (v + n // 2) % n - n // 2
    return np.array([wrap(i, H) + di, wrap(k, W) + dk])


def register(imgs: list[np.ndarray], sigma_px: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Align a far-to-close list of planes to the last (closest) one.
    Returns the registered planes and the shift applied to each (rows, cols; zero for the closest)."""
    steps = [step(a, b, sigma_px) for a, b in zip(imgs[:-1], imgs[1:])]
    shifts = [np.sum(steps[k:], axis=0) if k < len(steps) else np.zeros(2) for k in range(len(imgs))]
    out = [ndi.shift(im, sh, order=1, mode="nearest") if np.any(sh) else im.copy() for im, sh in zip(imgs, shifts)]
    return out, shifts
