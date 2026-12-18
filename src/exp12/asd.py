"""P2b: combine the Δf heights with the ASD-AFM network, then find atoms and bonds (user, 17 Dec about 15:18).

Method: Alldritt et al., "Automated structure discovery in atomic force microscopy", Sci. Adv. 6, eaay6913 (2020),
Fig. 1E-G: a 3D CNN reads a stack of CO-tip Δf images and returns image descriptors. Code: the PyTorch port in
SINGROUP/ml-spm (MIT licence, cloned to external/ml-spm, not changed). Weights: Zenodo 10514470 (CC-BY-4.0),
'light' (H, C, N, O, F) and 'heavy' (also Si, P, S, Cl, Br), in external/weights (git-ignored, never committed).

Input as in the ml-spm training and experiment scripts: ten heights 0.1 Å apart, farthest first, each resampled to
0.125 Å per pixel, cropped to a multiple of 8 pixels and normalised per height (zero mean, unit SD). Our heights are
not always 0.1 Å apart, so each target height is interpolated linearly, pixel by pixel, between the two measured
heights around it. The held-out plane is left out, as in P2. Output: atomic disks, vdW spheres, height map.

Bond analysis: atoms are the local maxima of the third output map (at least 0.7 Å apart, above a threshold); two atoms
1.1 to 1.8 Å apart are bonded. On a known molecule the truth sits at its experiment 11 scorer pose and each truth
heavy atom is matched one-to-one to the nearest predicted atom within 0.5 Å.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

from afm2struct.score import Match, pose_image

from . import EXP, ROOT

sys.path.insert(0, str(ROOT / "external/ml-spm"))
from mlspm.image.models import ASDAFMNet  # noqa: E402

WEIGHTS = ROOT / "external/weights"
RES_A, N_SLICES, DZ_A = 0.125, 10, 0.1
# atoms are picked on the third output ('height map' in ml-spm), which shows sharp dots at the atoms; the atomic-disk
# map merges neighbouring carbons at our resolution. Map, 0.7 Å and 0.35 chosen on the known molecules (17 Dec
# about 15:26, development set; ASD_peaks_sweep.json).
ATOM_MAP, PEAK_SEP_A, BOND_MIN_A, BOND_MAX_A, MATCH_A = "height", 0.7, 1.1, 1.8, 0.5
_models: dict = {}


def model(kind: str) -> ASDAFMNet:
    if kind not in _models:
        m = ASDAFMNet()                                       # default hyperparameters = the pretrained ones
        m.load_state_dict(torch.load(WEIGHTS / f"weights_asdafm_{kind}.pth", map_location="cpu", weights_only=True))
        _models[kind] = m.eval()
    return _models[kind]


def slices(stack: dict, start_A: float = 0.0, use_held: bool = False) -> np.ndarray:
    """Ten Δf images at start_A + 0.9 ... start_A Å above the closest plane (far to close), on the measured grid."""
    df, z = stack["df"], np.asarray(stack["z"], float)
    keep = [j for j in range(df.shape[2]) if use_held or j != int(stack["held_index"])]
    zk, dk = z[keep], df[:, :, keep]
    order = np.argsort(zk)
    zk, dk = zk[order], dk[:, :, order]
    out = []
    for t in start_A + DZ_A * np.arange(N_SLICES)[::-1]:
        if t <= zk[0]:
            out.append(dk[:, :, 0]); continue
        if t >= zk[-1]:
            out.append(dk[:, :, -1]); continue
        i = int(np.searchsorted(zk, t)) - 1
        w = (t - zk[i]) / (zk[i + 1] - zk[i])
        out.append((1 - w) * dk[:, :, i] + w * dk[:, :, i + 1])
    return np.stack(out, -1)


def to_model_grid(S: np.ndarray, px: float) -> tuple[np.ndarray, dict]:
    f = px / RES_A
    Z = ndi.zoom(S, (f, f, 1), order=1)
    H, W = Z.shape[:2]
    h, w = H - H % 8, W - W % 8
    r0, c0 = (H - h) // 2, (W - w) // 2
    Z = Z[r0:r0 + h, c0:c0 + w]
    Z = (Z - Z.mean((0, 1), keepdims=True)) / (Z.std((0, 1), keepdims=True) + 1e-12)
    return Z, dict(H_meas=S.shape[0], W_meas=S.shape[1], H_zoom=H, W_zoom=W, r0=r0, c0=c0)


def model_to_meas(rc: np.ndarray, g: dict) -> np.ndarray:
    """(row, col) on the model grid -> measured pixels (ndi.zoom keeps the corners)."""
    r = (rc[:, 0] + g["r0"]) * (g["H_meas"] - 1) / (g["H_zoom"] - 1)
    c = (rc[:, 1] + g["c0"]) * (g["W_meas"] - 1) / (g["W_zoom"] - 1)
    return np.c_[r, c]


SMOOTH_A = 0.2                  # Gaussian smoothing of each height before the network (user, 17 Dec about 15:45: "still full of noise")


def clean_stack(stack: dict, smooth_A: float = SMOOTH_A) -> dict:
    """Standard SPM clean-up of every Δf height, on the measured grid:
    1. the edge strips that registration filled by repetition are set to the background median;
    2. scan-line offsets: each column, then each row, has the median of its background pixels (off the molecule)
       subtracted, which removes the streaks;
    3. a Gaussian smoothing of smooth_A (0.2 Å, under a C-C bond of 1.4 Å) against pixel noise."""
    from .fuse import mask_of
    df = np.array(stack["df"], float)
    px = float(stack["px"])
    H, W, n = df.shape
    mol = mask_of(df[:, :, -1], px, dilate_A=2.0)
    sh = np.asarray(stack.get("shifts", np.zeros((n, 2))), float).reshape(n, 2)
    out = np.empty_like(df)
    for j in range(n):
        a = df[:, :, j].copy()
        valid = np.ones((H, W), bool)
        dr, dc = int(np.ceil(abs(sh[j][0]))), int(np.ceil(abs(sh[j][1])))
        if dr:
            valid[:dr] = False; valid[H - dr:] = False
        if dc:
            valid[:, :dc] = False; valid[:, W - dc:] = False
        bg = valid & ~mol
        a[~valid] = np.median(a[bg]) if bg.any() else np.median(a)
        bg = ~mol
        for axis in (0, 1):                                            # columns, then rows
            med = np.array([np.median(line[m]) if m.sum() > 5 else np.nan
                            for line, m in zip(np.moveaxis(a, axis, 0), np.moveaxis(bg, axis, 0))])
            med = np.where(np.isnan(med), np.nanmedian(med), med) - np.nanmedian(med)
            a = a - (med[:, None] if axis == 0 else med[None, :])
        out[:, :, j] = ndi.gaussian_filter(a, smooth_A / px) if smooth_A else a
    return dict(stack, df=out)


def _sym(Z, k, flip):
    Z = Z[:, ::-1] if flip else Z
    return np.rot90(Z, k, axes=(0, 1))


def _unsym(Y, k, flip):
    Y = np.rot90(Y, -k, axes=(0, 1))
    return Y[:, ::-1] if flip else Y


# Checked on the known molecules (17 Dec about 15:50, ASD_clean_tta.json): averaging over the 8 symmetries lifts TOAT
# to every atom and bond, TOAT-Cl-2Br bonds 0.21 -> 0.55 and H2Pc bonds 0.23 -> 0.48; the 0.2 Å smoothing lowers
# them a little, so the network input is not cleaned (clean_stack is used only for the displayed images).
def predict(stack: dict, kind: str, start_A: float = 0.0, clean: bool = False, tta: bool = True) -> dict:
    """clean: clean_stack first. tta: average the outputs over the 8 rotations and mirror images of the input
    (the network was trained on randomly rotated molecules), which cuts its output noise."""
    px = float(stack["px"])
    st = clean_stack(stack) if clean else stack
    Z, g = to_model_grid(slices(st, start_A), px)
    ops = [(k, f) for f in (False, True) for k in range(4)] if tta else [(0, False)]
    acc = None
    with torch.no_grad():
        for k, f in ops:
            Zs = np.ascontiguousarray(_sym(Z, k, f))
            y = model(kind)(torch.from_numpy(Zs[None, None].astype(np.float32)))
            ys = [_unsym(t[0].numpy(), k, f) for t in y]
            acc = ys if acc is None else [a + b for a, b in zip(acc, ys)]
    disks, vdw, height = [a / len(ops) for a in acc]
    return dict(disks=disks, vdw=vdw, height=height, grid=g, input=Z,
                closest_clean=st["df"][:, :, -1])


def peaks(disks: np.ndarray, thr: float) -> np.ndarray:
    """Local maxima at least PEAK_SEP_A apart and above thr x the map maximum; (row, col) on the model grid."""
    r = int(round(PEAK_SEP_A / RES_A))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    fp = yy ** 2 + xx ** 2 <= r * r
    sm = ndi.gaussian_filter(disks, 0.6)
    loc = (sm == ndi.maximum_filter(sm, footprint=fp)) & (sm > thr * sm.max())
    return np.argwhere(loc).astype(float)


def bonds_of(P_A: np.ndarray) -> list[tuple[int, int]]:
    out = []
    for i in range(len(P_A)):
        for j in range(i + 1, len(P_A)):
            d = np.hypot(*(P_A[i] - P_A[j]))
            if BOND_MIN_A <= d <= BOND_MAX_A:
                out.append((i, j))
    return out


# ------------------------------------------------------------------------------------------------ truth and scoring
def truth_atoms(name: str) -> dict | None:
    """Truth heavy atoms and heavy-atom bonds in measured pixels, at the experiment 11 scorer pose (as T2)."""
    f = ROOT / "experiments/11_known_molecules" / name / "truth_pose.npz"
    if not f.exists():
        return None
    tp = np.load(f)
    Z, xyz = tp["Z"], tp["xyz"]
    window, pix = float(tp["window"]), int(tp["pix"])
    m = Match(0.0, [], int(tp["z0_index"]), float(tp["angle"]), bool(tp["mirror"]), tuple(int(v) for v in tp["shift_px"]))
    H, W = int(tp["H"]), int(tp["W"])
    heavy = [i for i, z in enumerate(Z) if z > 1]
    P = []
    for i in heavy:
        img = np.zeros((pix, pix))
        r = int(round((xyz[i][0] + window / 2) / window * (pix - 1))); c = int(round((xyz[i][1] + window / 2) / window * (pix - 1)))
        img[r, c] = 1.0
        Pi = np.clip(pose_image(ndi.gaussian_filter(img, 1.0), float(tp["sim_px"]), float(tp["meas_px"]), H, W, m), 0, None)
        rr, cc = np.indices(Pi.shape)
        P.append([(rr * Pi).sum() / Pi.sum(), (cc * Pi).sum() / Pi.sum()])
    from .bondcheck import bonds
    hb = [(heavy.index(i), heavy.index(j)) for i, j, hv in bonds(Z, xyz) if hv]
    return dict(P=np.array(P), Z=np.asarray(Z)[heavy], bonds=hb, px=float(tp["meas_px"]))


def evaluate(pred_P: np.ndarray, pred_bonds: list, truth: dict) -> dict:
    """pred_P and truth['P'] in measured pixels. One-to-one matching within MATCH_A."""
    px = truth["px"]
    T = truth["P"]
    if len(pred_P) == 0:
        return dict(atom_recall=0.0, atom_precision=0.0, bond_recall=0.0, bond_precision=0.0, n_pred=0, n_true=len(T))
    D = np.hypot(T[:, None, 0] - pred_P[None, :, 0], T[:, None, 1] - pred_P[None, :, 1]) * px
    ri, ci = linear_sum_assignment(D)
    ok = D[ri, ci] <= MATCH_A
    t2p = {int(a): int(b) for a, b, k in zip(ri, ci, ok) if k}
    pset = {tuple(sorted(e)) for e in pred_bonds}
    found = [((i in t2p) and (j in t2p) and tuple(sorted((t2p[i], t2p[j]))) in pset) for i, j in truth["bonds"]]
    p2t = {v: k for k, v in t2p.items()}
    tset = {tuple(sorted(e)) for e in truth["bonds"]}
    correct = [((a in p2t) and (b in p2t) and tuple(sorted((p2t[a], p2t[b]))) in tset) for a, b in pred_bonds]
    return dict(atom_recall=round(len(t2p) / len(T), 3), atom_precision=round(len(t2p) / len(pred_P), 3),
                bond_recall=round(float(np.mean(found)) if found else 0.0, 3),
                bond_precision=round(float(np.mean(correct)) if correct else 0.0, 3),
                n_pred=int(len(pred_P)), n_true=int(len(T)), n_pred_bonds=len(pred_bonds), n_true_bonds=len(truth["bonds"]),
                rms_A=round(float(np.sqrt(np.mean(D[ri, ci][ok] ** 2))), 3) if ok.any() else None)


def analyse(pred: dict, px: float, thr: float) -> dict:
    pk = peaks(pred[ATOM_MAP], thr)
    P_meas = model_to_meas(pk, pred["grid"]) if len(pk) else np.zeros((0, 2))
    return dict(P=P_meas, bonds=bonds_of(P_meas * px))


def ridge_graph_atoms(name: str, k: str = "F2") -> dict:
    """The P3 ridge graph as atoms and bonds in measured pixels, for the same scoring."""
    g = json.load(open(EXP / "processing" / name / f"ridge_graph_{k}.json"))
    S = np.load(EXP / "processing" / name / "stack.npz")
    H, W = S["df"].shape[:2]
    pf = float(S["px"]) / 2
    P = np.array(g["nodes"]) / pf if g["nodes"] else np.zeros((0, 2))
    P = np.c_[P[:, 0] * (H - 1) / (2 * H - 1), P[:, 1] * (W - 1) / (2 * W - 1)] if len(P) else P
    return dict(P=P, bonds=[tuple(e) for e in g["edges"]])
