"""P1 ingest (plan 2.3). Adapted from scripts/exp11_known.py ingest(): the same molecule locator, the same checks and
the same 09-format output (processing/<name>/ingest/, read by solve.evaluator). Three differences:
  - input comes from input/<kind>/<name>/scans/<scan>/ (hard links to the raw files);
  - if the authors cropped any scan of the molecule, only those scans are used (the 09 scan set);
  - every distinct height is also kept with its current map, registered to the closest plane (stack.npz, for fusion).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from afm2struct.data import read_scan
from afm2struct.formulas import neutral_set
from afm2struct.register import register, step
from afm2struct.score import current_footprint

from . import EXP, ROOT, guard, mol_dir

FREQ, TOPO, CUR, CROP = "Xp-McBSP-Freq.nc", "M-Xp-Topo.nc", "Xp-MixmIn-0mITunnel.nc", "Xp-McBSP-FreqX1.nc"
ACETONE = ROOT / "eval_dataset/raw/zenodo_18891055/Formulas-CnHnNnOn-DBE-Acetone.txt"
MARGIN_A, N_PLANES, K_SIGMA, SINGLE, SAME_Z = 4.0, 4, 10.0, 0.95, 0.02


def chan(p: Path, tag: str) -> Path:
    return guard(p.with_name(p.name.replace(FREQ, tag)))


def num(p: Path) -> int:
    m = re.search(r"(\d+)-Xp-McBSP", p.name)
    return int(m.group(1)) if m else -1


def blob(img, px, topo):
    """As scripts/exp11_known.py blob(): molecule box and centre inside the region scanned at the set height."""
    t = np.round(topo, 3)
    vals, cnt = np.unique(t, return_counts=True)
    lab, n = ndi.label(t == vals[np.argmax(cnt)])
    valid = lab == (1 + int(np.argmax(ndi.sum(np.ones_like(t), lab, range(1, n + 1)))))
    valid = ndi.binary_erosion(valid, iterations=int(round(1.0 / px)))
    if valid.sum() < 100:
        return None
    med = np.median(img[valid])
    d = np.where(valid, np.abs(ndi.gaussian_filter(img, 0.5 / px) - med), 0.0)
    m = ndi.binary_fill_holes(d > 0.15 * np.percentile(d[valid], 99.9))
    lab, n = ndi.label(m)
    if n == 0:
        return None
    k = 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1))))
    ys, xs = np.nonzero(lab == k)
    return (int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())), ((ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2)


def window(full, centre, shape):
    """As scripts/solve.py _window(): a fixed-size window centred on the molecule, kept inside the frame."""
    r0 = int(round(centre[0] - shape[0] / 2)); c0 = int(round(centre[1] - shape[1] / 2))
    r0 = min(max(r0, 0), full.shape[0] - shape[0]); c0 = min(max(c0, 0), full.shape[1] - shape[1])
    return full[r0:r0 + shape[0], c0:c0 + shape[1]]


def ingest(name: str, out: Path | None = None) -> dict:
    out = out or EXP / "processing" / name
    d = out / "ingest"
    d.mkdir(parents=True, exist_ok=True)
    src = mol_dir(name)
    freq = sorted(src.glob("scans/*/*" + FREQ), key=num)
    # the 09 scan set: in a meteorite folder, if the authors cropped any scan, only cropped scans are used. Not for the
    # known molecules (TOAT-Cl-2Br holds one cropped COR-TOAT scan, which would drop every real scan).
    crop_any = src.parent.name == "unknown" and any(chan(p, CROP).exists() for p in freq)
    rows, skipped = [], []
    for p in freq:
        if not (chan(p, TOPO).exists() and chan(p, CUR).exists()):
            skipped.append(dict(scan=num(p), why="no Topo or current partner")); continue
        if crop_any and not chan(p, CROP).exists():
            skipped.append(dict(scan=num(p), why="the authors cropped other scans of this molecule (09 scan set)")); continue
        full = read_scan(p)
        bl = blob(full.data, full.dx, read_scan(chan(p, TOPO)).data)
        if bl is None:
            skipped.append(dict(scan=num(p), why="no molecule found")); continue
        box, centre = bl
        rows.append(dict(path=str(p), scan=num(p), bias=round(full.bias, 4), dx=full.dx, dy=full.dy, frame=list(full.data.shape),
                         box=list(box), centre=[float(centre[0]), float(centre[1])]))
    if not rows:
        raise SystemExit(f"{name}: no usable scans")
    for x in rows:                                                    # window = blob box + margin, set height inside it
        r0, r1, c0, c1 = x["box"]
        m = int(round(MARGIN_A / x["dx"]))
        x["crop_shape"] = [r1 - r0 + 1 + 2 * m, c1 - c0 + 1 + 2 * m]
        t = np.round(read_scan(chan(Path(x["path"]), TOPO)).data, 3)
        tt = window(t, x["centre"], [min(x["crop_shape"][0], t.shape[0]), min(x["crop_shape"][1], t.shape[1])])
        vals, cnt = np.unique(tt, return_counts=True)
        x["z"] = float(vals[np.argmax(cnt)]); x["z_frac"] = float(cnt.max() / tt.size)
    groups = {}
    for x in rows:
        groups.setdefault((x["bias"], round(x["dx"], 6)), []).append(x)
    key = max(groups, key=lambda k: (len({round(x["z"], 2) for x in groups[k] if x["z_frac"] >= SINGLE}), len(groups[k])))
    skipped += [dict(scan=x["scan"], why=f"bias/pixel {(x['bias'], round(x['dx'], 6))}, not the chosen {key}") for x in rows
                if (x["bias"], round(x["dx"], 6)) != key]
    rows = groups[key]
    skipped += [dict(scan=x["scan"], why=f"mixed heights in window ({x['z_frac']:.2f} at the mode)") for x in rows if x["z_frac"] < SINGLE]
    good = sorted([x for x in rows if x["z_frac"] >= SINGLE], key=lambda x: -x["z"])     # far first
    distinct = []
    for x in good:
        if distinct and abs(distinct[-1]["z"] - x["z"]) < SAME_Z:
            if x["z_frac"] > distinct[-1]["z_frac"]:
                skipped.append(dict(scan=distinct[-1]["scan"], why="same height as another scan")); distinct[-1] = x
            else:
                skipped.append(dict(scan=x["scan"], why="same height as another scan"))
            continue
        distinct.append(x)
    checks = {"at_least_5_heights": len(distinct) >= N_PLANES + 1}
    if not checks["at_least_5_heights"]:
        json.dump(dict(checks=checks, rows=rows, skipped=skipped), open(d / "checks.json", "w"), indent=1, default=float)
        raise SystemExit(f"{name}: only {len(distinct)} distinct heights; need {N_PLANES + 1}")
    use = distinct[-(N_PLANES + 1):]                                  # held-out + 4 scored, far to close (as 09)
    shape = tuple(use[-1]["crop_shape"])
    shape = (min(shape[0], min(x["frame"][0] for x in distinct)), min(shape[1], min(x["frame"][1] for x in distinct)))
    # a centre more than 3 Å off the median is a failed location: use the median centre. The five scored heights are
    # judged among themselves (as experiment 11); the extra heights against the median of all heights.
    for grp, fix in ((use, use), (distinct, [x for x in distinct if x not in use])):
        med = np.median([x["centre"] for x in grp], axis=0)
        for x in fix:
            if np.hypot(*(np.array(x["centre"]) - med)) * x["dx"] > 3.0:
                x["centre_found"] = x["centre"]; x["centre"] = [float(med[0]), float(med[1])]
    px = float(use[-1]["dx"])

    def cut(xs):
        a = [window(read_scan(Path(x["path"])).data, x["centre"], shape)[::-1].T for x in xs]          # 09 orientation
        b = [window(read_scan(chan(Path(x["path"]), CUR)).data, x["centre"], shape)[::-1].T for x in xs]
        return a, b

    # 09-format output on the five closest heights (registered among themselves, exactly as experiment 11)
    imgs, curs = cut(use)
    reg, shifts = register(imgs, 2.5 / px)
    cur = ndi.shift(curs[1], shifts[1], order=1, mode="nearest")
    resid = [float(np.hypot(*step(a, b, 2.5 / px))) for a, b in zip(reg[1:-1], reg[2:])]
    z = [x["z"] for x in use]
    off = [v - z[-1] for v in z]
    fp = current_footprint(cur, px, K_SIGMA)
    ys, xs = np.nonzero(fp)
    checks.update(
        single_height=all(x["z_frac"] >= SINGLE for x in use),
        height_steps_positive=all(off[j] - off[j + 1] >= 0.05 for j in range(N_PLANES)),
        centres_consistent=sum("centre_found" in x for x in use) <= 1,
        square_pixels=all(abs(x["dx"] - x["dy"]) < 1e-6 for x in use) and len({round(x["dx"], 6) for x in use}) == 1,
        registered_residual_le_1px=max(resid) <= 1.0,
        footprint_found=bool(fp.sum() > 50),
        footprint_inside_window=bool(fp.sum() > 0 and ys.min() > 2 and xs.min() > 2 and ys.max() < fp.shape[0] - 3
                                     and xs.max() < fp.shape[1] - 3))
    np.savez_compressed(d / "planes.npz", planes=np.stack(reg[1:], -1), held=reg[0], current=cur, footprint=fp)
    xy = np.argwhere(fp) * px
    ext = np.sort(np.ptp((xy - xy.mean(0)) @ np.linalg.eigh(np.cov(xy.T))[1], axis=0))[::-1] if len(xy) > 2 else [0, 0]
    H, W = reg[0].shape
    formulas = mol_dir(name) / "formulas" / ACETONE.name
    ffile = formulas if formulas.exists() else ACETONE
    info = dict(data=str(src), formulas_file=str(ffile), bias_V=key[0], px_A=px, window_A=[round(H * px, 1), round(W * px, 1)],
                scans=[x["scan"] for x in use[1:]], held_out_scan=use[0]["scan"], z_offsets_A=[round(v, 3) for v in off[1:]],
                held_out_offset_A=round(off[0], 3), gap=int(round((off[0] - off[1]) / 0.1)),
                registration_shifts_px=[[round(float(v), 2) for v in s] for s in shifts], residual_px=resid,
                footprint=dict(length_A=round(float(ext[0]), 1), width_A=round(float(ext[1]), 1), area_A2=round(float(fp.sum() * px ** 2))),
                n_formulas=len(neutral_set(ffile)), window_source="exp12 P1 (exp11 blob() + 4 Å margin)",
                centres=[x["centre"] for x in use], authors_crop_rule=crop_any)
    json.dump(info, open(d / "info.json", "w"), indent=1)
    json.dump(dict(checks=checks, passed=all(checks.values()), used=use, skipped=skipped), open(d / "checks.json", "w"),
              indent=1, default=float)

    # every distinct height with its current map, registered to the closest plane (for fusion, P2)
    imgs, curs = cut(distinct)
    reg_all, sh_all = register(imgs, 2.5 / px)
    cur_all = [ndi.shift(c_, s, order=1, mode="nearest") if np.any(s) else c_ for c_, s in zip(curs, sh_all)]
    z_all = [x["z"] - distinct[-1]["z"] for x in distinct]
    held_index = [x["scan"] for x in distinct].index(use[0]["scan"])
    np.savez_compressed(out / "stack.npz", df=np.stack(reg_all, -1), cur=np.stack(cur_all, -1), z=np.array(z_all),
                        scans=np.array([x["scan"] for x in distinct]), held_index=held_index, px=px,
                        shifts=np.array(sh_all))
    res = dict(name=name, scans_all=[x["scan"] for x in distinct], z_all=[round(v, 3) for v in z_all], held_index=held_index,
               px=px, shape=list(reg_all[0].shape), checks=checks, passed=all(checks.values()))
    json.dump(res, open(out / "stack.json", "w"), indent=1, default=float)
    return res
