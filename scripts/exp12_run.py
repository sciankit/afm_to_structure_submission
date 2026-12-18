"""Experiment 12: ridge-seeded agent loop. Plan: experiments/12_ridge_agent_loop/README.md.

  process <name|known|all>   P1 ingest, P2 fusion, P3 ridge map and graph -> processing/<name>/
  t0                         input complete (manifest against the raw files)
  t1                         P1 on M7 against the 09 ingest: same scans, 09 answer score
  t2                         bond recall and precision of F0, F1, F2 on the known molecules (needs exp 11 truth_pose.npz)
  asd_sweep                  ASD-AFM combination (P2b) on the known molecules: weights x start height x peak threshold,
                             atoms and bonds against the truth, with the P3 ridge graph scored the same way
  asd <name|six>             ASD-AFM maps, atoms and bonds for one molecule or the six of decision D5, with a check image
  asd_redraw <name|six>      redraw the check image from saved results (ground truth panels for known molecules)

Usage: .venv/bin/python -I scripts/exp12_run.py process known
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]   # src first: the package exp12, not this script

import numpy as np  # noqa: E402

from exp12 import EXP, INPUT, UNSEALED, guard, unsealed  # noqa: E402
from exp12 import bondcheck, fuse, ridge  # noqa: E402
from exp12.ingest import ingest  # noqa: E402

PROC = EXP / "processing"
KNOWN = ["TOAT", "TOAT-Cl-2Br", "H2Pc"]               # PTCDA: one Δf height, no 09-format ingest (plan 2.3)
UNKNOWN = ["M0", "M1", "M2", "M2b", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10", "M11"]
SIX = KNOWN + ["M1", "M2", "M3"]                      # decision D5 (user, 17 Dec about 15:15)
# ASD-AFM setting chosen by asd_sweep on the known molecules (17 Dec about 15:24, development set): the 'heavy' weights
# found more truth atoms than 'light' on all three; start 0.0 Å and threshold 0.35 were best or tied. Atoms are picked
# on the third output map (asd.ATOM_MAP).
ASD_WEIGHTS, ASD_START, ASD_THR = "heavy", 0.0, 0.35


def process(name: str) -> dict:
    out = PROC / name
    st = ingest(name, out)
    S = dict(np.load(out / "stack.npz"))
    F = fuse.fuse(S)
    res = dict(ingest=st, fusion=dict(sources_z=F["sources_z"], current_sign=F["current_sign"], px_fine=F["px_fine"]))
    for k in ("F0", "F1", "F2"):
        sk, R = ridge.skeleton(F[k], F["px_fine"], F["ridge_mask"])
        g = ridge.graph(sk, F["px_fine"])
        np.save(out / f"skeleton_{k}.npy", sk)
        json.dump(g, open(out / f"ridge_graph_{k}.json", "w"))
        res[k] = dict(n_nodes=len(g["nodes"]), n_edges=len(g["edges"]), rings=[r["size"] for r in g["rings"]],
                      median_bond_A=round(float(np.median(g["bond_lengths"])), 3) if g["bond_lengths"] else None)
    np.savez_compressed(out / "fused.npz", **{k: F[k] for k in ("F0", "F1", "F2", "mask", "ridge_mask", "height")}, px_fine=F["px_fine"])
    json.dump(res, open(out / "process.json", "w"), indent=1, default=float)
    figure(name, F)
    print(json.dumps({name: {k: res[k] for k in ("F0", "F1", "F2")}}, default=float), flush=True)
    return res


def figure(name: str, F: dict):
    """Check image for the processing of one molecule (not a paper figure): F0, F1, F2 with the ridge graph."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = PROC / name
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.2))
    for a, k in zip(ax, ("F0", "F1", "F2")):
        a.imshow(F[k], cmap="gray", vmin=-2.5, vmax=2.5)
        g = json.load(open(out / f"ridge_graph_{k}.json"))
        P = np.array(g["nodes"]) / F["px_fine"]
        for i, j in g["edges"]:
            a.plot([P[i][1], P[j][1]], [P[i][0], P[j][0]], color="#e8a33d", lw=0.8)
        if len(P):
            a.plot(P[:, 1], P[:, 0], ".", color="#d1495b", ms=2)
        a.set_title(f"{k}: {len(g['rings'])} rings", fontsize=8); a.axis("off")
    im = ax[3].imshow(np.where(F["mask"], F["height"], np.nan), cmap="viridis")
    ax[3].set_title("source height (Å)", fontsize=8); ax[3].axis("off")
    fig.colorbar(im, ax=ax[3], fraction=0.046)
    fig.tight_layout(); fig.savefig(out / "process.png", dpi=150); plt.close(fig)


def t0() -> dict:
    """Every raw file of the 17 molecules is in input/ once, with the same bytes."""
    man = json.load(open(INPUT / "manifest.json"))
    paths = [m["path"] for m in man]
    srcs = [m["source"] for m in man]
    bad = [m["path"] for m in man if hashlib.sha256(guard(INPUT / m["path"]).read_bytes()).hexdigest() != m["sha256"]]
    raw = []
    for kind, folder in [("known", "TOAT_exp"), ("known", "TOAT-Cl-2Br"), ("known", "H2Pc"), ("known", "PTCDA")]:
        raw += [p for p in (ROOT / "eval_dataset/raw/bnlbox_KYHRaHm9jJLqWpr" / folder).iterdir() if p.name != "folder-icon.png"]
    for m in UNKNOWN:
        raw += list((ROOT / "eval_dataset/raw/zenodo_18891055/maps" / m).iterdir())
    raw_rel = {str(p.relative_to(ROOT)) for p in raw if p.is_file()}
    missing = sorted(raw_rel - set(srcs))
    res = dict(n_files=len(man), sha_mismatch=bad, missing_raw=missing, duplicate_paths=len(paths) - len(set(paths)),
               T0="PASS" if not bad and not missing and len(paths) == len(set(paths)) else "FAIL")
    json.dump(res, open(PROC / "T0.json", "w"), indent=1)
    return res


def t1() -> dict:
    """P1 on M7 against the 09 ingest: the same five scans, and the 09 answer within 0.02 of its 09 score."""
    import solve
    out = PROC / "M7"
    if not (out / "ingest/info.json").exists():
        ingest("M7", out)
    m7 = ROOT / "experiments/09_final_run_v1/molecules/M7"
    used = [x["scan"] for x in json.load(open(out / "ingest/checks.json"))["used"]]
    ref = [x["scan"] for x in json.load(open(m7 / "ingest/checks.json"))["used"]]
    c = solve.config()
    ev, *_ = solve.evaluator(out, c)
    j = json.load(open(m7 / "judge.json"))
    r = ev(j["answer"], edit="exp12 t1")
    res = dict(scans=used, scans_09=ref, same_scans=used == ref, answer=j["answer"], score=round(r.score, 5),
               score_09=j["answer_row"]["score"], score_diff=round(abs(r.score - j["answer_row"]["score"]), 5))
    res["T1"] = "PASS" if res["same_scans"] and res["score_diff"] <= 0.02 else "FAIL"
    json.dump(res, open(PROC / "T1.json", "w"), indent=1)
    return res


def t2(names=KNOWN) -> dict:
    """Bond recall and precision of the ridge skeletons of F0, F1 and F2 at the fixed thresholds (plan 2.6), plus an
    exploratory threshold sweep (best F-score) so the comparison does not hang on one threshold."""
    res = {}
    for name in names:
        tpf = ROOT / "experiments/11_known_molecules" / name / "truth_pose.npz"
        if not tpf.exists():
            res[name] = dict(error="no truth pose yet (experiment 11 has not scored the truth)"); continue
        tp = dict(np.load(tpf, allow_pickle=True))
        Fz = dict(np.load(PROC / name / "fused.npz"))
        ref = dict(np.load(ROOT / "experiments/11_known_molecules" / name / "ingest/planes.npz"))
        mine = dict(np.load(PROC / name / "ingest/planes.npz"))
        same = mine["planes"].shape == ref["planes"].shape and bool(np.allclose(mine["planes"], ref["planes"]))
        bm, heavy = bondcheck.bond_masks(tp)
        r = dict(planes_equal_exp11=same)
        for k in ("F0", "F1", "F2"):
            sk = np.load(PROC / name / f"skeleton_{k}.npy")
            r[k] = bondcheck.score(sk, Fz["ridge_mask"], float(Fz["px_fine"]), bm, heavy)
            sweep = []
            for hi in (0.05, 0.08, 0.15, 0.25, 0.4):
                s2, _ = ridge.skeleton(Fz[k], float(Fz["px_fine"]), Fz["ridge_mask"], hi=hi, lo=hi / 2)
                q = bondcheck.score(s2, Fz["ridge_mask"], float(Fz["px_fine"]), bm, heavy)
                f = 2 * q["recall"] * q["precision"] / max(1e-9, q["recall"] + q["precision"])
                sweep.append(dict(hi=hi, recall=q["recall"], precision=q["precision"], f=round(f, 3)))
            r[k]["sweep_best"] = max(sweep, key=lambda x: x["f"])
        res[name] = r
    ok = [n for n in names if "F2" in res[n]]
    passing = [n for n in ok if res[n]["F2"]["recall"] >= 0.8 and res[n]["F2"]["precision"] >= 0.7]
    no_worse = all(res[n]["F2"]["recall"] >= res[n]["F0"]["recall"] for n in ok)
    res["T2"] = dict(scored=ok, passing=passing, no_worse_than_F0=no_worse,
                     status="PASS" if len(passing) >= 2 and no_worse else ("FAIL" if len(ok) == len(names) else "INCOMPLETE"))
    json.dump(res, open(PROC / "T2.json", "w"), indent=1)
    return res


def asd_sweep() -> dict:
    """P2b on the known molecules: which weights, start height and peak threshold find the truth's atoms and bonds.
    The same scoring is applied to the P3 ridge graph (F2) for comparison. Known molecules are the development set."""
    from exp12 import asd
    rows = []
    for n in KNOWN:
        S = dict(np.load(PROC / n / "stack.npz"))
        tr = asd.truth_atoms(n)
        rg = asd.ridge_graph_atoms(n, "F2")
        rows.append(dict(molecule=n, method="ridge graph F2", **asd.evaluate(rg["P"], rg["bonds"], tr)))
        for kind in ("light", "heavy"):
            for start in (0.0, 0.2, 0.4):
                pred = asd.predict(S, kind, start)
                for thr in (0.2, 0.35, 0.5):
                    a = asd.analyse(pred, float(S["px"]), thr)
                    rows.append(dict(molecule=n, method="asd", weights=kind, start_A=start, thr=thr,
                                     **asd.evaluate(a["P"], a["bonds"], tr)))
        print(n, "done", flush=True)
    json.dump(rows, open(PROC / "ASD_sweep.json", "w"), indent=1)
    return rows


def asd_one(name: str, kind: str = ASD_WEIGHTS, start: float = ASD_START, thr: float = ASD_THR) -> dict:
    from exp12 import asd
    S = dict(np.load(PROC / name / "stack.npz"))
    px = float(S["px"])
    pred = asd.predict(S, kind, start)
    a = asd.analyse(pred, px, thr)
    tr = asd.truth_atoms(name) if name in KNOWN else None
    res = dict(molecule=name, weights=kind, start_A=start, thr=thr, n_atoms=len(a["P"]), n_bonds=len(a["bonds"]),
               atoms_px=np.round(a["P"], 2).tolist(), bonds=a["bonds"])
    if tr is not None:
        res["vs_truth"] = asd.evaluate(a["P"], a["bonds"], tr)
    np.savez_compressed(PROC / name / "asd.npz", disks=pred["disks"], vdw=pred["vdw"], height=pred["height"],
                        input=pred["input"], **{k: v for k, v in pred["grid"].items()})
    json.dump(res, open(PROC / name / "asd.json", "w"), indent=1)
    asd_figure(name, S, pred, a, tr)
    return res


def asd_figure(name, S, pred, a, tr):
    """Check image (not a paper figure). Panels: closest Δf with the predicted atoms and bonds; for a known molecule,
    the ground truth at its experiment 11 scorer pose on the same image (heteroatoms labelled) and the organisers'
    structure drawing; then the three network outputs. Meteorite molecules get no truth panels: their paper
    structures stay sealed until the answer card (decision D3)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from afm2struct.score import highpass
    from exp12 import asd
    from matplotlib.colors import PowerNorm
    px = float(S["px"])
    cl = highpass(asd.clean_stack(S)["df"][:, :, -1], 2.5 / px)        # streaks removed, lightly smoothed (display only)
    v = np.percentile(np.abs(cl), 99.5)
    known = tr is not None
    paper = name in UNSEALED
    n = 6 if (known or paper) else 4
    fig, ax = plt.subplots(1, n, figsize=(3.2 * n, 3.6))
    ax[0].imshow(cl, cmap="gray", vmin=-v, vmax=v)
    P = a["P"]
    for i, j in a["bonds"]:
        ax[0].plot([P[i][1], P[j][1]], [P[i][0], P[j][0]], color="#e8a33d", lw=1.2)
    if len(P):
        ax[0].plot(P[:, 1], P[:, 0], "o", color="#d1495b", ms=3)
    titles = ["predicted atoms and bonds"]
    k0 = 1
    if known:
        ax[1].imshow(cl, cmap="gray", vmin=-v, vmax=v)
        T = tr["P"]
        for i, j in tr["bonds"]:
            ax[1].plot([T[i][1], T[j][1]], [T[i][0], T[j][0]], color="#29c5d6", lw=1.2)
        sym = {7: "N", 8: "O", 9: "F", 16: "S", 17: "Cl", 35: "Br"}
        for (r, c), z in zip(T, tr["Z"]):
            if int(z) in sym:
                ax[1].text(c, r, sym[int(z)], fontsize=6, color="#c0392b", ha="center", va="center",
                           bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="#c0392b", lw=0.6))
        gt = sorted((INPUT / "known" / name / "ground_truth").glob("organisers_structure-*.png"))
        if gt:
            import matplotlib.image as mpimg
            ax[2].imshow(mpimg.imread(guard(gt[0])))
        titles += ["ground truth at scorer pose", "ground truth (organisers)"]
        k0 = 3
    elif paper:
        import matplotlib.image as mpimg
        meta = json.load(open(unsealed(name) / "paper.json"))
        tag = f"{meta['figure'].replace('. ', '').replace('.', '')}_{meta['structure']}"
        ax[1].imshow(mpimg.imread(next(unsealed(name).glob(f"paper_panel_{tag}.png"))))
        ax[2].imshow(mpimg.imread(PROC / name / "paper_gt" / f"structure_{tag}.png"))
        titles += [f"paper Δf ({meta['figure']} #{meta['structure']})", "paper structure (potential assignment)"]
        k0 = 3
    for k, key in enumerate(("disks", "vdw", "height"), k0):
        m = np.clip(pred[key], 0, None)
        ax[k].imshow(m, cmap="viridis", norm=PowerNorm(0.5, vmin=0, vmax=np.percentile(m, 99.8)) if key == "height" else None)
    titles += ["atomic disks", "vdW spheres", "height map (atoms picked here)"]
    for x, t in zip(ax, titles):
        x.set_title(t, fontsize=8); x.axis("off")
    fig.tight_layout(); fig.savefig(PROC / name / "asd.png", dpi=140, bbox_inches="tight", pad_inches=0.1); plt.close(fig)


def asd_redraw(name: str):
    """Redraw asd.png from the saved maps and atoms (no network run)."""
    from exp12 import asd
    z = np.load(PROC / name / "asd.npz")
    r = json.load(open(PROC / name / "asd.json"))
    S = dict(np.load(PROC / name / "stack.npz"))
    a = dict(P=np.array(r["atoms_px"]).reshape(-1, 2), bonds=[tuple(b) for b in r["bonds"]])
    asd_figure(name, S, {k: z[k] for k in ("disks", "vdw", "height")}, a, asd.truth_atoms(name) if name in KNOWN else None)

# P4 first guess (user, 17 Dec about 15:47): ASD atoms + bond-ridge map. Settings from combine_sweep.json (known molecules,
# development set): no setting beat ASD alone by more than 0.02 F1 there, so this one is chosen for the meteorites:
# local threshold (one bright spot no longer hides weak atoms) and ridge-checked bonds.
FG = dict(thr=0.45, local_A=5.0, ridge_atom=0.1, ridge_bond=0.1, bond_max_A=1.8)
FG_ALL = SIX + ["M4"]


def first_guess_one(name: str) -> dict:
    from exp12 import asd, combine as cb
    z = np.load(PROC / name / "asd.npz"); S = dict(np.load(PROC / name / "stack.npz"))
    g = {k: int(z[k]) for k in ("H_meas", "W_meas", "H_zoom", "W_zoom", "r0", "c0")}
    rid = cb.ridge_map(S)
    out = cb.first_guess(dict(height=z["height"], grid=g), cb.ridge_on_model(rid, g, z["height"].shape), FG)
    old = json.load(open(PROC / name / "asd.json"))
    tr = asd.truth_atoms(name) if name in KNOWN else None
    r = dict(params=FG, atoms_px=out["P"].round(2).tolist(), bonds=[list(map(int, b)) for b in out["bonds"]],
             n_atoms=len(out["P"]), n_bonds=len(out["bonds"]), asd_only=dict(n_atoms=len(old["atoms_px"]), n_bonds=len(old["bonds"])))
    if tr is not None:
        r["eval"] = asd.evaluate(out["P"], out["bonds"], tr)
        r["asd_only"]["eval"] = asd.evaluate(np.array(old["atoms_px"]).reshape(-1, 2), [tuple(b) for b in old["bonds"]], tr)
    json.dump(r, open(PROC / name / "first_guess.json", "w"), indent=1)
    np.save(PROC / name / "ridge_map.npy", rid.astype(np.float32))
    return r


def first_guess_figure(names):
    """Check image. Raw scan orientation (as the collaborator's panels and the paper). Columns: ASD-only atoms and bonds
    on the closest Δf; ASD + ridge first guess on the same Δf; the same guess on the ridge map; the reference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    from matplotlib.colors import PowerNorm
    from afm2struct.score import highpass
    from exp12 import asd
    C = "#35c4e8"
    fig, ax = plt.subplots(len(names), 4, figsize=(8.4, 2.15 * len(names)))
    for i, n in enumerate(names):
        S = dict(np.load(PROC / n / "stack.npz")); px = float(S["px"])
        cl = highpass(asd.clean_stack(S)["df"][:, :, -1], 2.5 / px)
        H, W = cl.shape
        rid = np.load(PROC / n / "ridge_map.npy"); Hz, Wz = rid.shape
        to_raw = lambda P: np.c_[np.asarray(P)[:, 0], W - 1 - np.asarray(P)[:, 1]]       # (x, y) in raw orientation
        old = json.load(open(PROC / n / "asd.json")); new = json.load(open(PROC / n / "first_guess.json"))
        v = np.percentile(np.abs(cl), 99.5)
        hz = 0.5 * (H - 1) / (Hz - 1)
        for k, (img, res) in enumerate([(cl, old), (cl, new), (rid, new)]):
            a = ax[i, k]
            if k < 2:
                a.imshow(cl.T[::-1], cmap="gray", vmin=-v, vmax=v)
            else:
                a.imshow(rid.T[::-1], cmap="magma", norm=PowerNorm(0.7, vmin=0, vmax=1),
                         extent=(-hz, H - 1 + hz, W - 1 + hz, -hz))
            P = np.array(res["atoms_px"]).reshape(-1, 2)
            if len(P):
                X = to_raw(P)
                for b in res["bonds"]:
                    a.plot(X[list(b), 0], X[list(b), 1], color=C if k < 2 else "white", lw=1.0)
                a.plot(X[:, 0], X[:, 1], "o", ms=2.6, mfc=C if k < 2 else "white", mec="none")
            a.set_xlim(-0.5, H - 0.5); a.set_ylim(W - 0.5, -0.5)
            ev = res.get("eval")
            lab = f"{len(P)} atoms, {len(res['bonds'])} bonds" + (f"\nbond recall {ev['bond_recall']:.2f}" if ev else "")
            a.set_xlabel(lab, fontsize=6.5, labelpad=2)
        ref = None
        if n in KNOWN:
            gt = sorted((INPUT / "known" / n / "ground_truth").glob("organisers_structure-*.png"))
            ref = mpimg.imread(guard(gt[0])) if gt else None
        elif n in UNSEALED:
            meta = json.load(open(unsealed(n) / "paper.json"))
            tag = f"{meta['figure'].replace('. ', '').replace('.', '')}_{meta['structure']}"
            ref = mpimg.imread(PROC / n / "paper_gt" / f"structure_{tag}.png")
        if ref is not None:
            ax[i, 3].imshow(ref)
        else:
            ax[i, 3].text(0.5, 0.5, "no reference", ha="center", va="center", fontsize=7, color="0.5", transform=ax[i, 3].transAxes)
        ax[i, 0].plot([W * 0.06, W * 0.06 + 5 / px], [H * 0.93] * 2, color="white", lw=2)
        ax[i, 0].set_ylabel(n, fontsize=8)
        for a in ax[i]:
            a.set_xticks([]); a.set_yticks([])
            for s_ in a.spines.values(): s_.set_visible(False)
    for k, t in enumerate(["ASD only", "ASD + bond ridges", "bond ridges", "reference"]):
        ax[0, k].set_title(t, fontsize=8)
    fig.tight_layout(); fig.savefig(PROC / "first_guess.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def loop_report(name: str, run: str):
    """After a loop run: cost from the saved agent logs, leakage scan of every prompt, evolution plot, and the best
    structure against the measured Δf. For an UNSEALED molecule the paper structure is opened here, after the run,
    and shown next to the answer (it never enters the loop)."""
    import glob
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Draw
    from afm2struct.score import highpass
    RDLogger.DisableLog("rdApp.*")
    d = EXP / "runs" / name / run
    R = json.load(open(d / "run.json"))
    logs = [json.load(open(f)) for f in sorted(glob.glob(str(d / "claude/*.json")))]
    cost = sum(L["usage"]["cost_usd"] for L in logs)
    # T5 leakage scan: forbidden words and the paper SMILES (canonical) in any prompt or system text
    bad = ["paper_sealed", "paper_gt", "Frye", "Fig. 10"]
    paper_smi = []
    if name in UNSEALED:
        meta = json.load(open(unsealed(name) / "paper.json"))
        for v in meta.values():
            if isinstance(v, str) and Chem.MolFromSmiles(v) is not None and len(v) > 8:
                paper_smi.append(Chem.MolToSmiles(Chem.MolFromSmiles(v)))
            if isinstance(v, list):
                for x in v:
                    s_ = x.get("smiles") if isinstance(x, dict) else x
                    if isinstance(s_, str) and Chem.MolFromSmiles(s_) is not None and len(s_) > 8:
                        paper_smi.append(Chem.MolToSmiles(Chem.MolFromSmiles(s_)))
    hits = []
    for L in logs:
        text = " ".join(L["prompt"]) + " " + L["system"]
        hits += [(L["agent"], w) for w in bad if w in text]
        hits += [(L["agent"], "paper SMILES") for s_ in paper_smi if s_ in text]
    pop = R["population"]
    key = lambda r: r["V0"] if (r.get("iou") or 0) >= 0.5 else r["V0"] - 1
    ranked = sorted(pop.values(), key=lambda r: -key(r))
    best = ranked[0]
    summ = dict(molecule=name, run=run, cost_usd=round(cost, 3), n_candidates=len(pop), n_agent_calls=len(logs),
                stop=R.get("stop"), minutes=R.get("minutes"), leakage_hits=hits, paper_smiles_checked=len(paper_smi),
                top5=[{k: r[k] for k in ("id", "V0", "V4", "held_out", "iou", "on_list", "formula", "smiles", "operator")} for r in ranked[:5]])
    if R.get("known"):
        summ.update(known_check(name, R, logs, ranked, key))
    json.dump(summ, open(d / "summary.json", "w"), indent=1)
    # evolution: every candidate grey, best so far line
    cm = 1 / 2.54
    fig, ax = plt.subplots(figsize=(8.9 * cm, 5.5 * cm))
    G = max(r["gen"] for r in pop.values())
    for r in pop.values():
        ax.plot(r["gen"], r["V0"], "o", ms=3, color="#b3b3b3" if key(r) == r["V0"] else "#e0e0e0", zorder=1)
    bs = [max(key(r) for r in pop.values() if r["gen"] <= g) for g in range(G + 1)]
    ax.plot(range(G + 1), bs, "-", color="#257de0", lw=1.5, zorder=2)
    ax.text(G + 0.15, bs[-1], "best so far", color="#257de0", fontsize=6, va="center")
    ax.set_xlabel("Generation"); ax.set_ylabel("Score (V0)")
    ax.set_xticks(range(G + 1)); ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(d / "evolution.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    # every candidate drawn, one row per generation, best first; blue frame = best so far at that generation
    rows = [sorted([r for r in pop.values() if r["gen"] == g], key=lambda r: -key(r)) for g in range(G + 1)]
    nc = max(len(r_) for r_ in rows)
    fig, ax = plt.subplots(G + 1, nc, figsize=(3.4 * nc * cm, 3.3 * (G + 1) * cm), squeeze=False)
    best_id = None
    for g, row in enumerate(rows):
        cand = [r for r in pop.values() if r["gen"] <= g]
        best_id = max(cand, key=key)["id"]
        for k in range(nc):
            a = ax[g, k]; a.set_xticks([]); a.set_yticks([])
            if k >= len(row):
                a.axis("off"); continue
            r = row[k]
            a.imshow(Draw.MolToImage(Chem.MolFromSmiles(r["smiles"]), size=(320, 260)))
            a.set_xlabel(f"{r['id']}  {r['V0']:.3f}  {r['operator']}", fontsize=6, labelpad=1)
            for s_ in a.spines.values():
                s_.set_visible(r["id"] == best_id); s_.set_color("#257de0"); s_.set_linewidth(1.5)
        ax[g, 0].set_ylabel(f"gen {g}", fontsize=7)
        if all(r_["id"] != best_id for r_ in row):              # elite carried from an earlier generation
            ax[g, 0].set_ylabel(f"gen {g}\n(best still {best_id})", fontsize=6)
    fig.tight_layout(); fig.savefig(d / "evolution_structures.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    # best structure: atoms on measured closest Δf, 2D drawing, paper structure (after the run)
    fdir = PROC / name / R.get("forward_dir", "forward")
    F = json.load(open(fdir / "index.json"))[best["smiles"]]
    z = np.load(fdir / f"{F['key']}.npz")
    planes = np.load(PROC / name / "ingest/planes.npz")["planes"]
    px = json.load(open(PROC / name / "ingest/info.json"))["px_A"]
    h = highpass(planes[:, :, -1], 2.5 / px)
    n = 3 if (name in UNSEALED or R.get("known")) else 2
    fig, ax = plt.subplots(1, n, figsize=(18 * cm, 6 * cm))
    ax[0].imshow(h.T[::-1], cmap="gray", vmin=np.percentile(h, 0.5), vmax=np.percentile(h, 99.5))
    A = z["atoms_px"]; W = h.shape[1]
    X = np.c_[A[:, 0], W - 1 - A[:, 1]]
    D = np.linalg.norm(z["xyz"][:, None, :] - z["xyz"][None, :, :], axis=-1)
    for i in range(len(A)):
        for j in range(i + 1, len(A)):
            if D[i, j] < 1.75:
                ax[0].plot(X[[i, j], 0], X[[i, j], 1], color="#35c4e8", lw=1.0)
    col = {6: "#35c4e8", 7: "#4a7bd1", 8: "#e15759"}
    ax[0].scatter(X[:, 0], X[:, 1], s=8, c=[col.get(int(q), "#ff00ff") for q in z["Z"]], zorder=3)
    ax[1].imshow(Draw.MolToImage(Chem.MolFromSmiles(best["smiles"]), size=(500, 400)))
    ax[0].set_xlabel(f"best at its pose, V0 {best['V0']:.3f}", fontsize=7)
    ax[1].set_xlabel(f"{best['formula']} ({best['id']})", fontsize=7)
    if R.get("known"):
        ax[2].imshow(Draw.MolToImage(Chem.MolFromSmiles(summ["truth"]["smiles"]), size=(500, 400)))
        ax[2].set_xlabel(f"truth {summ['truth']['formula']}, V0 {summ['truth']['V0']:.3f}", fontsize=7)
    elif n == 3:
        meta = json.load(open(unsealed(name) / "paper.json"))
        tag = f"{meta['figure'].replace('. ', '').replace('.', '')}_{meta['structure']}"
        ax[2].imshow(mpimg.imread(PROC / name / "paper_gt" / f"structure_{tag}.png"))
        ax[2].set_xlabel(f"paper potential structure (#{meta['structure']})", fontsize=7)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
        for s_ in a.spines.values():
            s_.set_visible(False)
    fig.savefig(d / ("best_vs_truth.png" if R.get("known") else "best_vs_paper.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
    return summ


def known_check(name, R, logs, ranked, key):
    """Known molecule (plan 2.6: tell a search failure from a score failure): score the truth outside the loop with
    the run's forward settings, give its rank among the candidates, whether the loop found it, and the best
    candidate's similarity to it. Leakage: the truth SMILES, formula and name must not be in the system text or the
    seed prompt (later prompts may hold the truth's SMILES only if an agent proposed it)."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from exp12.forward import Forward
    from exp12.loop import known_truth
    T = known_truth(name)
    F = Forward(name, R["wall_k"], df_outline=R["v3"], noq=R.get("noq", False))   # same evaluator as the run
    rec = F(T["smiles"])
    tr = dict(V0=rec["V0"]["score"], V4=rec["V4"]["score"], iou=rec["iou"], formula=rec["formula"], smiles=rec["smiles"])
    tkey = key(tr)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = lambda s_: gen.GetFingerprint(Chem.MolFromSmiles(s_))
    ft = fp(T["smiles"])
    found = [r["id"] for r in ranked if Chem.MolToSmiles(Chem.MolFromSmiles(r["smiles"])) == T["smiles"]]
    sims = {r["id"]: round(DataStructs.TanimotoSimilarity(ft, fp(r["smiles"])), 3) for r in ranked}
    leaks = []
    for L in logs:
        text = L["system"] + (" ".join(L["prompt"]) if L["agent"] == "design_agent" else "")
        leaks += [(L["agent"], w) for w in T["forbidden"] if w in text]
    return dict(truth=tr, truth_found=found, truth_rank=1 + sum(1 for r in ranked if key(r) > tkey),
                n_ranked=len(ranked), best_tanimoto=sims[ranked[0]["id"]],
                max_tanimoto=max(sims.items(), key=lambda kv: kv[1]), best_minus_truth_V0=round(ranked[0]["V0"] - tr["V0"], 4),
                verdict=("found" if found else "score failure" if key(ranked[0]) > tkey else "search failure"),
                known_leakage_hits=leaks, elements=T["elements"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["process", "t0", "t1", "t2", "asd_sweep", "asd", "asd_redraw", "first_guess", "loop", "loop_report"])
    ap.add_argument("name", nargs="?")
    a = ap.parse_args()
    PROC.mkdir(parents=True, exist_ok=True)
    if a.cmd == "process":
        names = KNOWN if a.name == "known" else KNOWN + UNKNOWN if a.name == "all" else [a.name]
        for n in names:
            try:
                process(n)
            except SystemExit as e:
                print(f"{n}: {e}", flush=True)
                json.dump(dict(error=str(e)), open(PROC / n / "process.json", "w"))
    elif a.cmd == "asd_sweep":
        rows = asd_sweep()
        for r in rows:
            print(f"{r['molecule']:12s} {r['method']:15s} {r.get('weights', ''):6s} {r.get('start_A', ''):>4} "
                  f"{r.get('thr', ''):>5}  atoms R {r['atom_recall']:.2f} P {r['atom_precision']:.2f}  "
                  f"bonds R {r['bond_recall']:.2f} P {r['bond_precision']:.2f}  n {r['n_pred']}/{r['n_true']}")
    elif a.cmd == "loop":
        import asyncio
        from exp12.loop import Loop
        run = os.environ.get("EXP12_RUN", "run1")
        wall = os.environ.get("EXP12_WALL")
        L = Loop(a.name, run, wall_k=float(wall) if wall else None, linked=os.environ.get("EXP12_LINKED") == "1",
                 v3=os.environ.get("EXP12_V3") == "1", model=os.environ.get("EXP12_MODEL"),
                 cost_cap=float(os.environ.get("EXP12_CAP", "10")), early_stop=os.environ.get("EXP12_NOSTOP") != "1",
                 effort=os.environ.get("EXP12_EFFORT", "high"), noq=os.environ.get("EXP12_NOQ") == "1",
                 jumps=os.environ.get("EXP12_JUMPS") == "1",
                 jump_sim=float(os.environ.get("EXP12_JUMP_SIM", "0.6")))
        hist, stop = asyncio.run(L.run(max_gen=int(os.environ.get("EXP12_MAXGEN", "10"))))
        print("stop:", stop, "cost $", round(L.cost, 2))
        for h in hist:
            print(h)
    elif a.cmd == "loop_report":
        print(json.dumps(loop_report(a.name, os.environ.get("EXP12_RUN", "run1")), indent=1))
    elif a.cmd == "first_guess":
        names = FG_ALL if a.name in (None, "six") else [a.name]
        for n in names:
            r = first_guess_one(n)
            print(n, r["n_atoms"], "atoms", r["n_bonds"], "bonds | ASD only", r["asd_only"]["n_atoms"], r["asd_only"]["n_bonds"],
                  "| eval", r.get("eval"), "| ASD-only eval", r["asd_only"].get("eval"), flush=True)
        first_guess_figure(names)
    elif a.cmd == "asd_redraw":
        for n in (SIX if a.name == "six" else [a.name]):
            asd_redraw(n)
    elif a.cmd == "asd":
        for n in (SIX if a.name == "six" else [a.name]):
            r = asd_one(n)
            print(n, {k: r[k] for k in ("weights", "n_atoms", "n_bonds")}, r.get("vs_truth"), flush=True)
    else:
        print(json.dumps({"t0": t0, "t1": t1, "t2": t2}[a.cmd](), indent=1, default=float))


if __name__ == "__main__":
    main()
