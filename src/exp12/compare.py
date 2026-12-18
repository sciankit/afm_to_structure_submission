"""Code half of the comparison step (plan 2.4): measured against simulated, by region.

The four scored measured planes and the candidate's simulated planes at the matched heights go through the same
fusion (P2, Δf only) and ridge step (P3). Measured ridge pixels farther than 0.4 Å from any simulated ridge are
'missing' in the candidate; simulated ridge pixels farther than 0.4 Å from any measured ridge are 'extra'. The
molecule's bounding box is cut into a 3 x 3 grid (rows 1-3 top to bottom, columns A-C left to right) and each region
gets the missing and extra ridge length and the closest plane's local NCC. The images and this table are what the
comparison agent sees. The held-out plane is never used here.
"""
from __future__ import annotations

import io

import numpy as np
from scipy import ndimage as ndi

from afm2struct.score import highpass

from . import fuse, ridge

TOL_A = 0.4
ROWS, COLS = "123", "ABC"


def bright_mask(cl: np.ndarray, pf: float) -> np.ndarray:
    """The ridge mask of fuse.fuse (bright side of the closest plane, largest blob, dilated 0.5 Å)."""
    d = ndi.gaussian_filter(cl - np.median(cl), 0.5 / pf)
    rm = ndi.binary_fill_holes(d > 0.15 * max(d.max(), 1e-12))
    lab, n = ndi.label(rm)
    if n > 1:
        rm = lab == (1 + int(np.argmax(ndi.sum(rm, lab, range(1, n + 1)))))
    return ndi.binary_dilation(rm, iterations=max(1, int(round(0.5 / pf))))


def fused_ridges(planes: np.ndarray, px: float, mask: np.ndarray) -> dict:
    """planes: H x W x n (far to close) on the measured grid. Returns the fused image and skeleton on the fine grid."""
    pf = px / fuse.UP
    D = [fuse.hp_norm(fuse.up(planes[:, :, j]), pf, mask) for j in range(planes.shape[2])]
    F, _ = fuse.pyramid(D, pf, mask)
    v = F[mask]
    F = (F - v.mean()) / (v.std() + 1e-12)
    rm = bright_mask(fuse.up(planes[:, :, -1]), pf)
    sk, _ = ridge.skeleton(F, pf, rm)
    return dict(F=F, sk=sk, rm=rm, pf=pf)


def grid(mask: np.ndarray) -> list[tuple[str, slice, slice]]:
    ys, xs = np.nonzero(mask)
    r = np.linspace(ys.min(), ys.max() + 1, 4).astype(int)
    c = np.linspace(xs.min(), xs.max() + 1, 4).astype(int)
    return [(COLS[j] + ROWS[i], slice(r[i], r[i + 1]), slice(c[j], c[j + 1])) for i in range(3) for j in range(3)]


def compare(meas_planes: np.ndarray, sim_planes: np.ndarray, px: float, mask_fine: np.ndarray) -> dict:
    pf = px / fuse.UP
    simmask = fuse.mask_of(fuse.up(sim_planes[:, :, -1]), pf)
    M = fused_ridges(meas_planes, px, mask_fine)
    S = fused_ridges(sim_planes, px, mask_fine | simmask)
    dS = ndi.distance_transform_edt(~S["sk"]) * pf
    dM = ndi.distance_transform_edt(~M["sk"]) * pf
    missing = M["sk"] & (dS > TOL_A)
    extra = S["sk"] & (dM > TOL_A)
    sig = 2.5 / pf
    a = highpass(fuse.up(meas_planes[:, :, -1]), sig); b = highpass(fuse.up(sim_planes[:, :, -1]), sig)
    box = mask_fine | simmask
    regions = []
    for name, rs, cs in grid(box):
        mm = box[rs, cs]
        x, y = a[rs, cs][mm], b[rs, cs][mm]
        ncc = float(np.corrcoef(x, y)[0, 1]) if mm.sum() > 20 and x.std() > 0 and y.std() > 0 else None
        regions.append(dict(region=name, measured_ridge_A=round(float(M["sk"][rs, cs].sum() * pf), 1),
                            missing_A=round(float(missing[rs, cs].sum() * pf), 1),
                            extra_A=round(float(extra[rs, cs].sum() * pf), 1),
                            closest_plane_ncc=None if ncc is None else round(ncc, 2)))
    tot_m, tot_s = M["sk"].sum(), S["sk"].sum()
    summary = dict(ridge_recall=round(float(1 - missing.sum() / max(tot_m, 1)), 3),
                   ridge_precision=round(float(1 - extra.sum() / max(tot_s, 1)), 3),
                   measured_ridge_A=round(float(tot_m * pf), 1), simulated_ridge_A=round(float(tot_s * pf), 1))
    return dict(M=M, S=S, missing=missing, extra=extra, box=box, regions=regions, summary=summary, pf=pf)


# ------------------------------------------------------------------------------------------- images for the agent
def _png(fig) -> bytes:
    import matplotlib.pyplot as plt
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=110)
    plt.close(fig)
    return b.getvalue()


def _grid_lines(ax, box, scale=1.0, labels=True):
    ys, xs = np.nonzero(box)
    r = np.linspace(ys.min(), ys.max() + 1, 4) * scale
    c = np.linspace(xs.min(), xs.max() + 1, 4) * scale
    for v in r:
        ax.plot([c[0], c[-1]], [v, v], color="#4a90d9", lw=0.5, alpha=0.7)
    for v in c:
        ax.plot([v, v], [r[0], r[-1]], color="#4a90d9", lw=0.5, alpha=0.7)
    if labels:
        for i in range(3):
            for j in range(3):
                ax.text((c[j] + c[j + 1]) / 2, r[i] + 0.12 * (r[i + 1] - r[i]), COLS[j] + ROWS[i], color="#4a90d9",
                        fontsize=7, ha="center", va="top")


def planes_png(meas: np.ndarray, sim: np.ndarray, px: float, offs: list, box_fine: np.ndarray) -> bytes:
    """Row 1 measured, row 2 simulated, columns far to close (high-passed, each panel on its own grey scale)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = meas.shape[2]
    fig, ax = plt.subplots(2, n, figsize=(2.3 * n, 4.8))
    for j in range(n):
        for i, (A, lab) in enumerate(((meas, "measured"), (sim, "simulated"))):
            h = highpass(A[:, :, j], 2.5 / px)
            v = np.percentile(np.abs(h), 99.5) + 1e-12
            ax[i, j].imshow(h, cmap="gray", vmin=-v, vmax=v)
            _grid_lines(ax[i, j], box_fine, 1.0 / fuse.UP, labels=(j == n - 1))
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(f"+{offs[j]:.2f} Å", fontsize=8)
            if j == 0:
                ax[i, j].set_ylabel(lab, fontsize=8)
    fig.tight_layout()
    return _png(fig)


def ridges_png(c: dict, meas_close: np.ndarray, atoms_px: np.ndarray, Z: np.ndarray, px: float) -> bytes:
    """Left: measured fused image, measured ridges orange, candidate ridges cyan. Middle: candidate atoms on the
    closest measured plane. Right: closest plane, measured minus simulated (both normalised), red = measured higher."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.9))
    ax[0].imshow(c["M"]["F"], cmap="gray", vmin=-2.5, vmax=2.5)
    for sk, col in ((c["M"]["sk"], "#f28e2b"), (c["S"]["sk"], "#29c5d6")):
        yy, xx = np.nonzero(sk)
        ax[0].plot(xx, yy, ",", color=col, ms=1, alpha=0.9)
    _grid_lines(ax[0], c["box"])
    h = highpass(meas_close, 2.5 / px)
    v = np.percentile(np.abs(h), 99.5)
    ax[1].imshow(h, cmap="gray", vmin=-v, vmax=v)
    col = {6: "#bbbbbb", 7: "#4a7bd1", 8: "#e15759", 16: "#edc948", 17: "#59a14f", 35: "#9c755f"}
    ok = ~np.isnan(atoms_px[:, 0])
    ax[1].scatter(atoms_px[ok, 1], atoms_px[ok, 0], s=14, c=[col.get(int(z), "#ff00ff") for z in Z[ok]],
                  edgecolors="black", linewidths=0.3)
    _grid_lines(ax[1], c["box"], 1.0 / fuse.UP)
    mf, sf = c["M"]["F"], None
    a = highpass(fuse.up(meas_close), 2.5 / c["pf"])
    d = c.get("diff")
    if d is None:
        d = np.zeros_like(a)
    ax[2].imshow(np.where(c["box"], d, 0), cmap="RdBu_r", vmin=-3, vmax=3)
    _grid_lines(ax[2], c["box"])
    for a_ in ax:
        a_.set_xticks([]); a_.set_yticks([])
    ax[0].set_title("fused: measured ridges orange, candidate cyan", fontsize=8)
    ax[1].set_title("candidate atoms on closest measured plane (N blue, O red)", fontsize=8)
    ax[2].set_title("closest plane: measured minus simulated", fontsize=8)
    fig.tight_layout()
    return _png(fig)


def diff_closest(meas_close: np.ndarray, sim_close: np.ndarray, px: float, box: np.ndarray) -> np.ndarray:
    pf = px / fuse.UP
    a = fuse.hp_norm(fuse.up(meas_close), pf, box); b = fuse.hp_norm(fuse.up(sim_close), pf, box)
    return a - b
