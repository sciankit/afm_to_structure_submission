"""Experiment 10: scorer diagnosis on one 09 molecule (M7), after its answer card.

Scores a fixed pool (run top-10s, seeds, the judge isomer above the answer, decoys, literature structures) once
with the frozen 09 evaluator, keeps each structure's best geometry, angle and mirror, then rescans height index
and lateral shift under scorer variants (plane weights, held-out plane added, 07 height scale). See
experiments/10_scorer_diag_M7/README.md for the plan and the readouts fixed before the run.

Usage: .venv/bin/python -I scripts/diag10_scorer.py --out experiments/09_final_run_v1/molecules/M7 \
           --dest experiments/10_scorer_diag_M7
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import solve  # noqa: E402
from afm2struct.score import _fit_shape, _norm, highpass  # noqa: E402
from afm2struct.sim import simulate  # noqa: E402

PAPER = {"paper R=H": "Oc1cc2c3c(c4c5c(cccc5c3c1)CC=C4)CC=C2",
         "paper R=CH3": "CC1=C(C)c2c3c4c(cc(O)cc4c4cccc(c24)C1)C=CC3",
         "paper R=OH": "OC1=C(O)c2c3c4c(cc(O)cc4c4cccc(c24)C1)C=CC3",
         "perylene": "c1cc2cccc3c4cccc5cccc(c(c1)c23)c54"}
W09, WFLAT, WFAR, W5 = [0.5, 1, 2, 3], [1, 1, 1, 1], [3, 2, 1, 0.5], [0.5, 0.5, 1, 2, 3]
# id: (s_z, amplitude or None = the 09 stack, weights, held-out plane in the score)
VARIANTS = {"V0": (1.0, None, W09, False), "V1": (1.0, None, WFLAT, False), "V2": (1.0, None, WFAR, False),
            "V3": (1.0, None, W5, True), "V4": (0.6, 1.5, W09, False), "V5": (0.5, 1.0, W09, False),
            "V6": (0.6, 1.5, WFAR, False)}
FINE_DZ = 0.05
HP_A, MAX_SHIFT_A = 2.5, 3.0


def pool(out: Path) -> list[tuple[str, str]]:
    items = []
    for f in sorted((out / "runs").glob("*.json")):
        d = json.load(open(f))
        items += [(f"run {d['seed_set']}{d['repeat']}", t["smiles"]) for t in d["top10"]]
    items += [(f"seed {w}", s) for w in solve.SETS for s in solve.seeds_of(out, w)]
    j = json.load(open(out / "judge.json"))
    a = j["answer_row"]["score"]
    items += [("isomer above answer", x["smiles"]) for x in j["isomers"] if x["score"] > a]
    items += [(f"decoy {n}", s) for s, n in solve.decoys()]
    items += [(k, v) for k, v in PAPER.items()]
    seen, outl = set(), []
    for kind, s in items:
        c = solve.canonical(s)
        if c and c not in seen:
            seen.add(c); outl.append((kind, c))
    return outl


def posed(X, s, meas, angle, mirror):
    """Zoom to measurement pixels, high-pass, mirror and rotate, as score.match does."""
    H, W, _ = meas.planes.shape
    sim = ndi.zoom(X, (s.px / meas.px, s.px / meas.px, 1), order=1) if abs(s.px - meas.px) > 1e-6 else X
    sim = _fit_shape(sim, H, W)
    S = np.stack([highpass(sim[:, :, k], HP_A / meas.px) for k in range(sim.shape[2])], -1)
    R = S[:, ::-1] if mirror else S
    return ndi.rotate(R, angle, axes=(0, 1), reshape=False, order=1, mode="constant", cval=0.0)


def scan(R, imgs, offs, w, held_img, held_off, sz, dz, mask, px, use_held, z_min):
    """Best weighted NCC over height index and lateral shift. z indexes the held-out plane; every plane sits at
    z + round((held_off - off) * sz / dz). Returns (search score, held-out NCC, per-plane NCC, z)."""
    H, W = mask.shape
    planes = ([held_img] if use_held else []) + imgs
    poffs = ([held_off] if use_held else []) + offs
    w = np.asarray(w, float)
    sig = HP_A / px
    M = np.stack([_norm(highpass(p, sig), mask) for p in planes], -1)
    Mh = _norm(highpass(held_img, sig), mask)
    Mf = np.fft.rfft2(M * mask[..., None], axes=(0, 1))
    rel = [int(round((held_off - o) * sz / dz)) for o in poffs]
    maxs = int(round(MAX_SHIFT_A / px))
    best = None
    for z in range(z_min, R.shape[2]):
        idx = [z + r for r in rel]
        if idx[-1] >= R.shape[2]:
            break
        P = R[:, :, idx]
        c = np.fft.irfft2(Mf * np.conj(np.fft.rfft2(P, axes=(0, 1))), s=(H, W), axes=(0, 1))
        c = np.roll((c * w).sum(-1), (maxs, maxs), (0, 1))[: 2 * maxs + 1, : 2 * maxs + 1]
        i, k = np.unravel_index(np.argmax(c), c.shape)
        sh = (int(i - maxs), int(k - maxs))
        Ps = np.roll(P, sh, (0, 1))
        pp = [float((_norm(Ps[:, :, j], mask)[mask] * M[:, :, j][mask]).mean()) for j in range(len(planes))]
        sc = float((np.array(pp) * w).sum() / w.sum())
        if best is None or sc > best[0]:
            ho = float((_norm(np.roll(R[:, :, z], sh, (0, 1)), mask)[mask] * Mh[mask]).mean())
            best = (sc, ho, pp, z)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first n structures only")
    ap.add_argument("--summarise", action="store_true", help="only rebuild summary.md from rows.json")
    a = ap.parse_args()
    out, dest = Path(a.out), Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    c = solve.config()
    p = solve.molecule_params(out, c)
    S = solve.formulas_of(out)
    rank = solve.make_rank(p["lam"], p["off"], p["iou_min"], S)
    if a.summarise:
        return summarise(json.load(open(dest / "rows.json")), dest, p)
    ev, meas, held, gap, info = solve.evaluator(out, c)
    s09 = ev.s
    offs = list(info["z_offsets_A"])
    held_off = info["held_out_offset_A"]
    imgs = [meas.planes[:, :, j] for j in range(meas.planes.shape[2])]
    fine = {}
    items = pool(out)[: a.limit or None]
    print(f"pool {len(items)} structures", flush=True)
    rows = []
    for n, (kind, smi) in enumerate(items, 1):
        t0 = time.time()
        r = ev(smi, edit="diag10")
        if r is None:
            rows.append(dict(kind=kind, smiles=smi, error="embed or relax failed")); continue
        X, m = ev.stacks[r.smiles]
        g = ev.geoms[r.smiles]
        v = rank(r)
        row = dict(kind=kind, smiles=r.smiles, formula=solve.formula(r.smiles), on_list=solve.formula(r.smiles) in S,
                   complexity=solve.complexity(r.smiles), iou=r.iou, score09=r.score, rank09=None if v is None else round(v, 5),
                   angle=m.angle, mirror=m.mirror, variants={})
        R09 = posed(X, s09, meas, m.angle, m.mirror)
        for vid, (sz, A, w, use_held) in VARIANTS.items():
            if A is None:
                R, dz = R09, s09.dz
            else:
                if A not in fine:
                    fine[A] = s09.model_copy(update=dict(amplitude=A, dz=FINE_DZ, n_planes=int(round(s09.n_planes * s09.dz / FINE_DZ))))
                R, dz = posed(simulate(g, fine[A]), fine[A], meas, m.angle, m.mirror), FINE_DZ
            sc, ho, pp, z = scan(R, imgs, offs, w, held["img"], held_off, sz, dz, ev.mask, meas.px, use_held, 0)
            row["variants"][vid] = dict(score=round(sc, 5), held_out=round(ho, 4), per_plane=[round(x, 4) for x in pp], z=z)
        d0 = abs(row["variants"]["V0"]["score"] - r.score)
        row["c1_diff"] = round(d0, 5)
        rows.append(row)
        print(f"[{n}/{len(items)}] {kind:22s} 09 {r.score:.4f} V0 {row['variants']['V0']['score']:.4f} "
              + " ".join(f"{k} {x['score']:.3f}/{x['held_out']:.3f}" for k, x in row["variants"].items() if k != "V0")
              + f"  {r.smiles}  ({time.time() - t0:.0f} s)", flush=True)
        if d0 > 0.002:
            json.dump(rows, open(dest / "rows.json", "w"), indent=1)
            sys.exit(f"C1 FAIL: V0 {row['variants']['V0']['score']:.4f} vs 09 {r.score:.4f} for {r.smiles}")
        json.dump(rows, open(dest / "rows.json", "w"), indent=1)
    summarise(rows, dest, p)


def summarise(rows, dest, p):
    ok = [r for r in rows if "variants" in r]
    sig = p["sigma"]
    L = ["# 10: scorer variants on the M7 pool", "",
         f"{len(ok)} structures scored ({sum('decoy' in r['kind'] for r in ok)} decoys). C1 (V0 reproduces 09): "
         f"max difference {max(r['c1_diff'] for r in ok):.5f}.", "",
         "| variant | ρ(search, held-out) | Δρ vs V0 | top structure (kind) | paper best: place | perylene: place | decoys above paper | decoys in top 5 |",
         "|---|---|---|---|---|---|---|---|"]
    res = {}
    for vid in VARIANTS:
        sc = np.array([r["variants"][vid]["score"] for r in ok])
        ho = np.array([r["variants"][vid]["held_out"] for r in ok])
        rho = None if VARIANTS[vid][3] else float(spearmanr(sc, ho).statistic)
        order = [ok[i] for i in np.argsort(-sc)]
        place = {r["smiles"]: k + 1 for k, r in enumerate(order)}
        paper = [r for r in ok if r["kind"].startswith("paper")]
        pb = max(paper, key=lambda r: r["variants"][vid]["score"])
        pery = next(r for r in ok if r["smiles"] == solve.canonical(PAPER["perylene"]))   # also a decoy in evals/decoys.smi
        dec_above = sum(1 for r in ok if "decoy" in r["kind"] and r["variants"][vid]["score"] > pb["variants"][vid]["score"])
        top5_dec = sum(1 for r in order[:5] if "decoy" in r["kind"])
        res[vid] = dict(rho=rho, top=order[0]["smiles"], top_kind=order[0]["kind"], paper_best=pb["kind"],
                        paper_place=place[pb["smiles"]], paper_score=pb["variants"][vid]["score"],
                        top_score=order[0]["variants"][vid]["score"], perylene_place=place[pery["smiles"]],
                        decoys_above_paper=dec_above, decoys_top5=top5_dec, top5=[(r["kind"], r["smiles"]) for r in order[:5]])
    r0 = res["V0"]["rho"]
    for vid, x in res.items():
        rho = "n/a (uses it)" if x["rho"] is None else f"{x['rho']:.2f}"
        drho = "" if x["rho"] is None else f"{x['rho'] - r0:+.2f}"
        L.append(f"| {vid} | {rho} | {drho} | `{x['top']}` ({x['top_kind']}) | {x['paper_place']} ({x['paper_best']}, "
                 f"{(x['paper_score'] - x['top_score']) / sig:+.1f}σ from top) | {x['perylene_place']} | {x['decoys_above_paper']} | {x['decoys_top5']} |")
    L += ["", "Places are out of the pool by raw score under each variant; σ = the 09 tip-setting σ of M7.", ""]
    for vid, x in res.items():
        L.append(f"- {vid} top 5: " + "; ".join(f"{k} `{s}`" for k, s in x["top5"]))
    (dest / "summary.md").write_text("\n".join(L) + "\n")
    json.dump(res, open(dest / "summary.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
