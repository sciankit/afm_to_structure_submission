"""Experiment 09: the whole pipeline as one blind command, run from scratch on a tester's data.

Orchestration is Pydantic AI: every Claude call is a Pydantic AI agent with a typed output (afm2struct.agents),
the search loop is a pydantic-graph (afm2struct.flow), and the stage pipeline below is a pydantic-graph that
fans the six search runs out in parallel and joins them before the judge. Scoring stays deterministic code.

Plan and decisions: experiments/09_final_run_v1/plan/README.md (v3). Nothing from experiments 01 to 08 enters as
data: no earlier seeds, answers, candidates or molecule-specific prompt notes. Method settings are frozen in
experiments/09_final_run_v1/config.json with a code fingerprint (stage freeze).

Input contract: a folder of Gxsm NetCDF scans of one molecule (Δf, current, Topo; authors' crops used to find the
molecule) and an FT-ICR formula list. The output folder gets everything the pipeline makes.

Stages (each reads what the earlier ones wrote in --out):
  freeze   write config.json (method settings + code fingerprint); every other stage refuses without it
  ingest   --data DIR --out OUT     planes, held-out plane, current map, data checks, seed images
  seeds    --out OUT                two independent Claude calls (sets A, B), 3 seeds each (API)
  sigma    --out OUT                score the seeds (one re-ask if a set is mostly vetoed), σ from 6 tip variants
  search   --out OUT --set A --repeats 0,1,2 [--backend api|fake|replay]
  judge    --out OUT                Gate C (09 rules) on this molecule's runs, fresh fair scorer
  card     --out OUT                answer card: λ table, side groups without λ, feature agreement, label
  e1       --out OUT                B1 plumbing: fake backend run + replay, no spend
  p1check  --out OUT                B2: fresh against seeded-angle scores for 10 candidates
  leakage                           B4: no SMILES from 06/08 or the sealed paper file, no molecule names, in 09 prompts
  pipeline --data DIR --out OUT     the whole chain as one pydantic-graph (each stage skipped if its output exists)
  graph                             write both graphs as Mermaid diagrams to experiments/09_final_run_v1/graphs.md

Usage: OMP_NUM_THREADS=4 caffeinate -is .venv/bin/python -I scripts/solve.py search --out OUT --set A
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

from afm2struct.data import locate_crop, partner, read_scan, scans_in  # noqa: E402
from afm2struct.edits import add_group, neighbors  # noqa: E402
from afm2struct.formulas import dbe, neutral_set  # noqa: E402
from afm2struct.geom import canonical, prepare  # noqa: E402
from afm2struct.agents import MODEL, PRICE, BinaryContent, CachePoint, proposer_agent, run_agent, seed_agent  # noqa: E402
from afm2struct.flow import SEARCH, SearchDeps, run_search_graph  # noqa: E402
from afm2struct.proposer import mapped_smiles  # noqa: E402
from afm2struct.register import register, step  # noqa: E402
from afm2struct.score import Measurement, current_footprint, plane_score  # noqa: E402
from afm2struct.search import Evaluator, best_over_poses, formula, run_search  # noqa: E402
from pydantic_graph import GraphBuilder, StepContext, reduce_list_append  # noqa: E402
from afm2struct.sim import SimSettings, simulate  # noqa: E402

EXP = ROOT / "experiments/09_final_run_v1"
CONFIG = EXP / "config.json"
FINGERPRINT_FILES = ["src/afm2struct/*.py", "scripts/solve.py"]
TIP = {"klat 0.20": dict(klat=0.20), "klat 0.30": dict(klat=0.30), "charge x0.7": dict(q_scale=0.7),
       "charge x1.3": dict(q_scale=1.3), "amplitude 0.8": dict(amplitude=0.8), "amplitude 1.2": dict(amplitude=1.2)}
SETS = ("A", "B")


# ======================================================================================= config
def fingerprint() -> dict:
    files = sorted(f for pat in FINGERPRINT_FILES for f in glob.glob(str(ROOT / pat)))
    h = hashlib.sha256()
    for f in files:
        h.update(Path(f).read_bytes())
    return dict(sha256=h.hexdigest()[:16], files=[str(Path(f).relative_to(ROOT)) for f in files])


def config() -> dict:
    if not CONFIG.exists():
        raise SystemExit("config.json missing: run the freeze stage")
    c = json.load(open(CONFIG))
    now = fingerprint()["sha256"]
    if c["code_sha256"] != now:
        raise SystemExit(f"code changed since the 09 freeze ({c['code_sha256']} -> {now}); refreeze deliberately")
    return c


def stage_freeze(note: str):
    fp = fingerprint()
    c = dict(
        experiment="09", model=MODEL, effort="high", backend="api",
        # method settings carried over from 06/08 (fixed before 09, not tuned on 09 data)
        sim=dict(z_far=10.0, n_planes=36), window_min_A=32.0, sim_px_A=0.125,
        n_planes=4, budget=40, beam_k=4, per_round=6, conf_seed=7, parents=3, max_edits=60,
        iou_min=0.5, footprint_k_sigma=10.0, **{"lambda": 0.019}, lambda_source="06: fitted on simulated Benchmark 1",
        off_list_in_sigma=2.0, flat_filter=dict(c_min=14, c_max=40, n_max=2, o_max=3, dbe_per_c=0.45),
        # 09 changes
        full_rotation=True, n_refine=3, ring_sizes_in_prompt=True, size_note_for_every_molecule=True,
        n_neighbours=40, n_isomers=15, conf_seeds_sigma_eff=[1, 2, 3, 4, 5],
        resolved_rule="negative control PASS and agreement PASS and margin >= 2 sigma_eff",
        cost_cap_usd=30.0, price_per_mtok=PRICE,
        code_sha256=fp["sha256"], code_files=fp["files"], frozen_at=time.strftime("%Y-%m-%d %H:%M"), note=note)
    json.dump(c, open(CONFIG, "w"), indent=1)
    print(json.dumps({k: c[k] for k in ("code_sha256", "frozen_at", "budget", "full_rotation", "n_refine")}))


# ======================================================================================= helpers
def complexity(smiles: str) -> int:
    """Side-group heavy atoms (heavy atoms outside rings) + N and O atoms (06 definition)."""
    m = Chem.MolFromSmiles(smiles)
    return sum(1 for a in m.GetAtoms() if not a.IsInRing()) + sum(1 for a in m.GetAtoms() if a.GetSymbol() in "NO")


def ring_sizes(smiles: str) -> str:
    m = Chem.MolFromSmiles(smiles)
    return ",".join(str(len(r)) for r in sorted(m.GetRingInfo().AtomRings(), key=len)) if m else "?"


def scaffold(smi):
    return MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(smi))


def make_rank(lam: float, off: float, iou_min: float, on_list: set):
    def rank(r):
        if r.iou is not None and r.iou < iou_min:
            return None
        return r.score - lam * complexity(r.smiles) - (0.0 if formula(r.smiles) in on_list else off)
    return rank


def parse_formula(f):
    return {k: int(v or 1) for k, v in re.findall(r"([A-Z][a-z]?)(\d*)", f)}


def flat_subset(S, flt) -> list[str]:
    out = []
    for f in S:
        p = parse_formula(f)
        if flt["c_min"] <= p.get("C", 0) <= flt["c_max"] and p.get("N", 0) <= flt["n_max"] and \
                p.get("O", 0) <= flt["o_max"] and dbe(p["C"], p.get("H", 0), p.get("N", 0)) >= flt["dbe_per_c"] * p["C"]:
            out.append(f)
    return sorted(out, key=lambda f: (parse_formula(f)["C"], f))


def formulas_of(out: Path) -> set:
    info = json.load(open(out / "ingest/info.json"))
    return neutral_set(Path(info["formulas_file"]))


def total_cost() -> float:
    """All Claude calls logged anywhere under experiments/09 (seeds, rounds, all processes)."""
    t = 0.0
    for f in glob.glob(str(EXP / "**" / "claude" / "**" / "*.json"), recursive=True):
        try:
            t += json.load(open(f)).get("usage", {}).get("cost_usd") or 0.0
        except Exception:
            pass
    return t


async def claude(agent, content: list, instructions: str, log_file: Path, effort="high"):
    """One Pydantic AI agent run on the API, refused once the 09 cost cap is reached. Returns the typed output."""
    c = config()
    if total_cost() >= c["cost_cap_usd"]:
        raise SystemExit(f"COST CAP reached ({total_cost():.2f} >= {c['cost_cap_usd']})")
    out, usage, _ = await run_agent(agent, content, instructions=instructions, backend="api", effort=effort,
                                    log_file=log_file)
    print(f"{agent.name}: ${usage['cost_usd']} ({usage['model']}, {usage['seconds']} s)", flush=True)
    return out


# ======================================================================================= ingest
def _window(full: np.ndarray, centre, shape):
    """A fixed-size window centred on the crop; shifted inside the frame when the centre is near an edge
    (registration then removes the offset). None only if the frame is smaller than the window."""
    if shape[0] > full.shape[0] or shape[1] > full.shape[1]:
        return None, (0, 0)
    r0 = int(round(centre[0] - shape[0] / 2)); c0 = int(round(centre[1] - shape[1] / 2))
    r0 = min(max(r0, 0), full.shape[0] - shape[0]); c0 = min(max(c0, 0), full.shape[1] - shape[1])
    return full[r0:r0 + shape[0], c0:c0 + shape[1]], (r0, c0)


def stage_ingest(data: Path, out: Path, formulas_file: Path):
    c = config()
    d = out / "ingest"
    d.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], []
    for p in scans_in(data, "freq"):
        cp = partner(p, "crop")
        if not cp.exists():
            skipped.append(dict(scan=p.name, why="no authors' crop to locate the molecule")); continue
        full = read_scan(p)
        crop = read_scan(cp).data
        r, k = locate_crop(crop, full.data)
        exact = float(np.abs(full.data[r:r + crop.shape[0], k:k + crop.shape[1]] - crop).max())
        rows.append(dict(path=str(p), scan=full.number, bias=round(full.bias, 4), dx=full.dx, dy=full.dy,
                         crop_shape=list(crop.shape), crop_rc=[r, k], centre=[r + crop.shape[0] / 2, k + crop.shape[1] / 2],
                         crop_exact=exact))
    if not rows:
        raise SystemExit("no usable scans")
    bias = max({x["bias"] for x in rows}, key=[x["bias"] for x in rows].count)
    rows = [x for x in rows if x["bias"] == bias]
    # set height: the most common Topo value inside the crop (the frame mean is wrong, review F1)
    for x in rows:
        p = Path(x["path"])
        t = np.round(read_scan(partner(p, "topo")).data, 3)
        r, k = x["crop_rc"]; h, w = x["crop_shape"]
        tt = t[r:r + h, k:k + w]
        vals, cnt = np.unique(tt, return_counts=True)
        x["z"] = float(vals[np.argmax(cnt)]); x["z_frac"] = float(cnt.max() / tt.size)
    good = [x for x in rows if x["z_frac"] >= 0.95]
    skipped += [dict(scan=x["scan"], why=f"mixed heights in crop ({x['z_frac']:.2f} at the mode)") for x in rows if x["z_frac"] < 0.95]
    good.sort(key=lambda x: -x["z"])                                   # far first
    distinct = []                                                      # one scan per height (best single-height fraction)
    for x in good:
        if distinct and abs(distinct[-1]["z"] - x["z"]) < 0.02:
            if x["z_frac"] > distinct[-1]["z_frac"]:
                skipped.append(dict(scan=distinct[-1]["scan"], why="same height as another scan")); distinct[-1] = x
            else:
                skipped.append(dict(scan=x["scan"], why="same height as another scan"))
            continue
        distinct.append(x)
    n = c["n_planes"]
    checks = {"at_least_5_heights": len(distinct) >= n + 1}
    if not checks["at_least_5_heights"]:
        json.dump(dict(checks=checks, rows=rows, skipped=skipped), open(d / "checks.json", "w"), indent=1, default=float)
        raise SystemExit(f"only {len(distinct)} distinct heights; need {n + 1}")
    use = distinct[-(n + 1):]                                         # held-out + 4 fitted, far to close
    shape = tuple(use[-1]["crop_shape"])                              # window = the closest crop's size
    imgs, curs = [], []
    for x in use:
        full = read_scan(Path(x["path"])).data
        cur = read_scan(partner(Path(x["path"]), "current")).data
        a, rc = _window(full, x["centre"], shape)
        b, _ = _window(cur, x["centre"], shape)
        if a is None:
            raise SystemExit(f"scan {x['scan']}: window leaves the frame at {rc}")
        imgs.append(a[::-1].T); curs.append(b[::-1].T)                  # same orientation as experiments 04-08
    px = float(use[-1]["dx"])
    reg, shifts = register(imgs, 2.5 / px)
    cur = ndi.shift(curs[1], shifts[1], order=1, mode="nearest")      # current of the farthest fitted scan
    resid = [float(np.hypot(*step(a, b, 2.5 / px))) for a, b in zip(reg[1:-1], reg[2:])]
    z = [x["z"] for x in use]
    off = [v - z[-1] for v in z]
    fp = current_footprint(cur, px, c["footprint_k_sigma"])
    ys, xs = np.nonzero(fp)
    checks.update(
        single_height=all(x["z_frac"] >= 0.95 for x in use),
        height_steps_positive=all(off[j] - off[j + 1] >= 0.05 for j in range(n)),
        crops_exact=all(x["crop_exact"] < 1e-6 for x in use),
        square_pixels=all(abs(x["dx"] - x["dy"]) < 1e-6 for x in use) and len({round(x["dx"], 6) for x in use}) == 1,
        registered_residual_le_1px=max(resid) <= 1.0,
        footprint_found=bool(fp.sum() > 50),
        footprint_inside_window=bool(fp.sum() > 0 and ys.min() > 2 and xs.min() > 2 and ys.max() < fp.shape[0] - 3
                                     and xs.max() < fp.shape[1] - 3),
    )
    np.savez_compressed(d / "planes.npz", planes=np.stack(reg[1:], -1), held=reg[0], current=cur, footprint=fp)
    xy = np.argwhere(fp) * px
    xy = xy - xy.mean(0)
    ext = np.sort(np.ptp(xy @ np.linalg.eigh(np.cov(xy.T))[1], axis=0))[::-1]
    S = neutral_set(formulas_file)
    flat = flat_subset(S, c["flat_filter"])
    (d / "formulas_flat.txt").write_text("\n".join(flat) + "\n")
    H, W = reg[0].shape
    info = dict(data=str(data), formulas_file=str(formulas_file), bias_V=bias, px_A=px, window_A=[round(H * px, 1), round(W * px, 1)],
                scans=[x["scan"] for x in use[1:]], held_out_scan=use[0]["scan"], z_offsets_A=[round(v, 3) for v in off[1:]],
                held_out_offset_A=round(off[0], 3), gap=int(round((off[0] - off[1]) / 0.1)),
                registration_shifts_px=[[round(float(v), 2) for v in s] for s in shifts], residual_px=resid,
                footprint=dict(length_A=round(float(ext[0]), 1), width_A=round(float(ext[1]), 1),
                               area_A2=round(float(fp.sum() * px ** 2))),
                n_formulas=len(S), n_flat=len(flat), n_scans_found=len(rows) + len([s for s in skipped if "crop" in s["why"]]))
    json.dump(info, open(d / "info.json", "w"), indent=1)
    json.dump(dict(checks=checks, passed=all(checks.values()), used=use, skipped=skipped), open(d / "checks.json", "w"),
              indent=1, default=float)
    for tag, img in (("close", reg[-1]), ("far", reg[1])):
        im = img.T[::-1]                                              # back to scan orientation for the eye
        lo, hi = np.percentile(im, [1, 99.5])
        h, w = im.shape
        fig = plt.figure(figsize=(w / 100 * 3, h / 100 * 3), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(im, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        ax.plot([w * 0.05, w * 0.05 + 5 / px], [h * 0.94] * 2, color="white", lw=3)
        ax.axis("off")
        fig.savefig(d / f"{tag}.png")
        plt.close(fig)
    print(json.dumps(dict(info=info, checks=checks), indent=1))
    if not all(checks.values()):
        raise SystemExit("data checks failed (see ingest/checks.json)")


def load(out: Path):
    info = json.load(open(out / "ingest/info.json"))
    z = np.load(out / "ingest/planes.npz")
    meas = Measurement(z["planes"], px=info["px_A"], dz_planes=0.1, name=out.name, z_offsets=info["z_offsets_A"],
                       current=z["current"])
    held = dict(img=z["held"], offset=info["held_out_offset_A"], scan=info["held_out_scan"])
    return meas, held, info["gap"], z["footprint"], info


def settings_for(info, c) -> SimSettings:
    w = max(c["window_min_A"], 4 * np.ceil(max(info["window_A"]) / 4))
    return SimSettings(**c["sim"], window=float(w), pix=int(round(w / c["sim_px_A"])))


def evaluator(out: Path, c: dict, settings: SimSettings | None = None, conf_seed=None):
    meas, held, gap, fp, info = load(out)
    s = settings or settings_for(info, c)
    ev = Evaluator(meas, settings=s, z0_min=gap, per_seed_rotation=True, footprint=fp,
                   conf_seed=c["conf_seed"] if conf_seed is None else conf_seed,
                   full_rotation=c["full_rotation"], n_refine=c["n_refine"])
    return ev, meas, held, gap, info


# ======================================================================================= seeds
SEED_SYSTEM = """You help identify unknown flat organic molecules from constant-height CO-tip non-contact \
AFM images (frequency shift, Δf). The molecules come from the acetone extract of a carbonaceous meteorite, \
deposited on Cu(111). In these images darker means more attractive; at the closest tip height, bonds of a \
flat aromatic core appear as bright lines and rings as darker centres. Protruding or tilted groups look \
brighter and larger. Your structures are starting points for a search that edits them and scores each \
against the images by simulation, so the ring system and the overall size matter most."""

def _png(path: Path) -> BinaryContent:
    return BinaryContent(data=path.read_bytes(), media_type="image/png")


def seed_content(out: Path, extra: str = "") -> list:
    info = json.load(open(out / "ingest/info.json"))
    flat = (out / "ingest/formulas_flat.txt").read_text().split()
    f = info["footprint"]
    text = f"""Image 1: Δf at the closest tip height. Image 2: Δf {info['z_offsets_A'][0]:.2f} Å farther away. \
Both show {info['window_A'][1]} Å x {info['window_A'][0]} Å; the white scale bar is 5 Å.

Size from the tunnelling-current map of the same molecule: the region where the current differs clearly from \
the bare Cu(111) level is about {f['length_A']} Å long and {f['width_A']} Å wide along its principal axes, area \
about {f['area_A2']} Å². This outline includes the van der Waals radii of the outer atoms. Each seed must cover \
the whole outline, including every lobe in the images, not one part of it.

Neutral formulas from FT-ICR mass spectrometry of the same extract, filtered to flat-molecule candidates \
(C14-C40, high unsaturation), sorted by carbon count:
{', '.join(flat)}

Give 3 seed structures as SMILES. Make them different hypotheses (for example a different ring layout or \
size), each a neutral closed-shell flat molecule whose formula is in the list and whose size and ring layout \
fit the images. Give the formula of each in RDKit Hill notation (C, H, then N, O).{extra}"""
    return [_png(out / "ingest/close.png"), _png(out / "ingest/far.png"), text]


def check_seeds(seeds, S):
    out = []
    for s in seeds:
        s = s.model_dump() if hasattr(s, "model_dump") else dict(s)
        smi = canonical(s["smiles"])
        f = formula(smi) if smi else None
        try:
            ok3d = bool(smi) and len(prepare(smi)) > 0
        except Exception:
            ok3d = False
        out.append(dict(s, canonical=smi, rdkit_formula=f, on_list=(f in S) if f else False, embeds=ok3d))
    return out


async def stage_seeds(out: Path):
    """Two independent seed_agent runs (sets A and B); each sees only the images, the size note and the formulas."""
    config()
    S = formulas_of(out)
    for w in SETS:
        f = out / "seeds" / f"seeds_{w}.json"
        if f.exists():
            print(w, "exists"); continue
        res = await claude(seed_agent, seed_content(out), SEED_SYSTEM, out / "claude" / f"seeds_{w}.json")
        chk = check_seeds(res.seeds, S)
        f.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(set=w, notes=res.notes, seeds=chk), open(f, "w"), indent=1)
        print(w, json.dumps(chk, indent=1))


def seeds_of(out: Path, w: str) -> list[str]:
    x = json.load(open(out / "seeds" / f"seeds_{w}.json"))
    return [s["canonical"] for s in x["seeds"] if s.get("canonical") and s.get("embeds")]


# ======================================================================================= sigma
def merge_reask(out: Path, w: str, rows: dict, iou_min: float):
    """Plan A4: seeds that fail the footprint veto are replaced once. The first seeds that pass are kept; the
    vetoed ones are replaced by the re-asked seeds, in the order Claude gave them."""
    first = json.load(open(out / "seeds" / f"seeds_{w}_first.json"))
    new = json.load(open(out / "seeds" / f"seeds_{w}_new.json"))

    def ok(x):
        r = rows.get(x.get("canonical"))
        return bool(x.get("embeds") and r and (r["iou"] is None or r["iou"] >= iou_min))
    kept = [dict(x, origin="first") for x in first["seeds"] if ok(x)]
    add = [dict(x, origin="reask") for x in new["seeds"] if x.get("embeds")][:max(0, 3 - len(kept))]
    json.dump(dict(set=w, notes=first["notes"] + " | re-ask: " + new["notes"], seeds=kept + add, reask=True,
                   rule="first seeds that pass the footprint veto kept; vetoed ones replaced in re-ask order"),
              open(out / "seeds" / f"seeds_{w}.json", "w"), indent=1)
    print("seeds", w, [(x["canonical"], x["origin"]) for x in kept + add], flush=True)


async def stage_sigma(out: Path):
    """Score every seed; if 2 or more seeds of a set are vetoed, ask once more with the measured overlaps.
    Then σ = pooled SD over the 6 tip-setting variants of the two best seeds (as Gate B, E10)."""
    c = config()
    S = formulas_of(out)
    ev, meas, held, gap, info = evaluator(out, c)
    rows = {}
    for w in SETS:
        for smi in seeds_of(out, w):
            r = ev(smi, edit="seed")
            rows[smi] = dict(smiles=smi, set=w, score=r.score, iou=r.iou, angle=r.angle) if r else None
            print("seed", w, rows[smi], flush=True)
    for w in SETS:
        sw = [rows[s] for s in seeds_of(out, w) if rows.get(s)]
        bad = [x for x in sw if x["iou"] is not None and x["iou"] < c["iou_min"]]
        f = out / "seeds" / f"seeds_{w}_reask.json"
        if len(bad) >= 2 and not f.exists():
            extra = ("\n\nAn earlier set of seeds for this molecule was simulated. Their overlap with the current-map "
                     "outline (IoU, 1 = perfect, below " + str(c["iou_min"]) + " is rejected): "
                     + "; ".join(f"{x['smiles']} IoU {x['iou']:.2f}" for x in sw)
                     + ". Give 3 new seeds that fill the outline better.")
            res = await claude(seed_agent, seed_content(out, extra), SEED_SYSTEM, out / "claude" / f"seeds_{w}_reask.json")
            chk = check_seeds(res.seeds, S)
            old = json.load(open(out / "seeds" / f"seeds_{w}.json"))
            json.dump(old, open(out / "seeds" / f"seeds_{w}_first.json", "w"), indent=1)
            json.dump(dict(set=w, notes=res.notes, seeds=chk), open(out / "seeds" / f"seeds_{w}_new.json", "w"), indent=1)
            json.dump(dict(reason=f"{len(bad)} of {len(sw)} seeds vetoed"), open(f, "w"))
            for x in chk:
                smi = x["canonical"]
                if smi and x["embeds"] and smi not in rows:
                    r = ev(smi, edit="seed")
                    rows[smi] = dict(smiles=smi, set=w, score=r.score, iou=float(r.iou) if r.iou is not None else None,
                                     angle=float(r.angle)) if r else None
                    print("reask seed", w, rows[smi], flush=True)
            merge_reask(out, w, rows, c["iou_min"])
    valid = sorted((x for x in rows.values() if x and (x["iou"] is None or x["iou"] >= c["iou_min"])),
                   key=lambda x: -x["score"]) or sorted((x for x in rows.values() if x), key=lambda x: -x["score"])
    noise = {}
    for x in valid[:2]:
        tip = {}
        for nm, kw in TIP.items():
            sv = ev.s.model_copy(update=kw)
            evv = Evaluator(meas, settings=sv, z0_min=gap, full_rotation=True, n_refine=c["n_refine"])
            evv.mask = ev.mask
            sims = ((g, simulate(g, sv)) for g in prepare(x["smiles"], seed=c["conf_seed"]))
            tip[nm] = best_over_poses(sims, [evv], None, propagate=False, n_refine=c["n_refine"])[0][0].score
        noise[x["smiles"]] = tip
        print("tip", x["smiles"], {k: round(v, 4) for k, v in tip.items()}, flush=True)
    sigma = float(np.sqrt(np.mean([np.var(list(t.values()), ddof=1) for t in noise.values()])))
    res = dict(sigma=sigma, off_list_cost=c["off_list_in_sigma"] * sigma, seeds=list(rows.values()), tip=noise,
               settings=ev.s.model_dump())
    json.dump(res, open(out / "sigma.json", "w"), indent=1)
    print("σ", round(sigma, 5))


def molecule_params(out: Path, c: dict) -> dict:
    s = json.load(open(out / "sigma.json"))
    return dict(sigma=s["sigma"], off=s["off_list_cost"], lam=c["lambda"], iou_min=c["iou_min"])


# ======================================================================================= proposer
SYSTEM09 = """You help identify an unknown flat organic molecule from constant-height CO-tip \
non-contact AFM images (frequency shift at {n_planes} tip heights). The molecule comes from a \
meteorite extract; most such molecules are polycyclic aromatics with small substituents.

Each structure you propose is relaxed with a machine-learned force field, imaged with the \
probe-particle simulator, and compared with the measurement. The score is a masked normalized \
cross-correlation of high-pass filtered images after the best rotation, mirror, shift and tip \
height; 1.0 is a perfect match. The simulated tip differs from the real tip, so even the correct \
structure scores below 1. Per-plane scores run from the farthest to the closest plane. Far planes \
show the outline, size and protruding groups. Close planes resolve the bond skeleton and ring \
pattern. Score differences below about {sigma:.3f} (one noise SD) are not meaningful.

Candidates are ranked by "rank", not by the raw score:
- rank = score - {lam} x complexity - off-list cost. Complexity counts heavy atoms outside rings \
plus N and O atoms. A formula not in the list pays {off:.4f}.
- Footprint veto: a tunnelling-current map gives the molecule's outline. IoU is the overlap of a \
candidate's atoms (matched pose) with that outline. A candidate with IoU below {iou_min} is vetoed \
and cannot be the answer, whatever its score. If the best candidates are vetoed or have low IoU, \
the size or shape is probably wrong: a free SMILES may add or remove rings.
- The "rings" column lists the ring sizes of each structure as computed by RDKit. Check your \
reasoning about ring systems against it.

How to work:
- Separate three questions: the ring system (core), the substituent types, and their positions.
  Use the scores and IoU to decide which question is settled and which is open.
- Do not commit early. Unless the scores already rule them out, give at least one proposal per
  round that tests a different hypothesis from the current best.
- The formula list comes from FT-ICR mass spectrometry of the same sample (flat, plausible
  formulas shown). The molecule is probably one of these formulas, but not certainly.
- Candidates must be neutral, closed-shell, single molecules with rings of 5 to 8 atoms.
- Prefer edit IDs from the lists. Give a free SMILES only for a change the lists do not contain,
  for example two edits at once or a larger ring system. Never propose a structure already scored.
- Return exactly the number of proposals asked for. Keep each reason to one sentence."""


class Proposer09:
    """Builds the round table and asks proposer_agent (Pydantic AI) for the next proposals."""

    def __init__(self, backend, formulas, shown, log_dir, p, n_planes, cap, effort="high", parents=3, max_edits=60):
        self.backend, self.effort, self.cap = backend, effort, cap
        self.formulas = list(formulas)
        self.parents, self.max_edits = parents, max_edits
        self.log_dir = Path(log_dir) if log_dir else None
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        self.round, self.notes, self.usage = 0, "", []
        self.name = f"claude-{backend}"
        self.stopped_at_cap = False
        self.system = SYSTEM09.format(n_planes=n_planes, sigma=p["sigma"], lam=p["lam"], off=p["off"], iou_min=p["iou_min"])
        self.formula_block = "Formulas detected by mass spectrometry: " + ", ".join(shown)

    def build(self, beam, tried, n, history):
        fset = set(self.formulas)
        lines = ["Scored so far (best rank first; vetoed last). "
                 "rank | score | IoU | per-plane far->close | formula | rings | SMILES | made by"]

        def order(r):
            return (r.rank is None, -(r.rank if r.rank is not None else r.score))
        for r in sorted(history, key=order):
            f = formula(r.smiles)
            rk = "VETOED" if r.rank is None else f"{r.rank:.4f}"
            iou = "n/a" if r.iou is None else f"{r.iou:.2f}"
            lines.append(f"{rk} | {r.score:.4f} | {iou} | {' '.join(f'{x:.3f}' for x in r.per_plane)} | {f}"
                         f"{'' if f in fset else ' (not in list)'} | {ring_sizes(r.smiles)} | {r.smiles} | {r.edit or 'seed'}")
        if self.notes:
            lines += ["", "Your notes from the last round: " + self.notes]
        idmap, k = {}, 0
        for b in beam[:self.parents]:
            edits = [(d, s) for d, s in neighbors(b.smiles) if s not in tried and formula(s) in fset]
            lines += ["", f"Parent {b.smiles} (rank {'VETOED' if b.rank is None else f'{b.rank:.4f}'}, "
                          f"score {b.score:.4f}, rings {ring_sizes(b.smiles)})",
                      f"  atom-numbered: {mapped_smiles(b.smiles)}  (edit atom index = map number - 1)",
                      f"  {len(edits)} untried edits with a listed formula"
                      + (f", first {self.max_edits} shown" if len(edits) > self.max_edits else "") + ":"]
            for d, s in edits[:self.max_edits]:
                k += 1
                idmap[f"E{k}"] = (b.smiles, d, s)
                lines.append(f"  E{k}: {d} -> {s} ({formula(s)}, rings {ring_sizes(s)})")
        lines += ["", f"Give {n} proposals for the next round of simulations."]
        return "\n".join(lines), idmap

    async def apropose(self, beam, tried, n, history=(), **_):
        if self.backend == "api" and total_cost() >= self.cap:
            self.stopped_at_cap = True
            print(f"COST CAP reached ({total_cost():.2f} >= {self.cap}); stopping this run", flush=True)
            return []
        self.round += 1
        prompt, idmap = self.build(beam, tried, n, history)
        response = None
        if self.backend == "fake":                                   # the first listed edits (plumbing test)
            response = json.dumps(dict(notes="fake backend", proposals=[
                dict(edit_id=i, smiles="", reason="first listed edit") for i in list(idmap)[:n]]))
        elif self.backend == "replay":
            response = json.load(open(self.log_dir / f"round_{self.round:02d}.json"))["response"]
        out, usage, _ = await run_agent(
            proposer_agent, [self.formula_block, CachePoint(), prompt], instructions=self.system, backend=self.backend,
            effort=self.effort, response=response, log_file=self.log_dir / f"round_{self.round:02d}.json",
            extra_log=dict(round=self.round, formula_block_sha=hashlib.sha256(self.formula_block.encode()).hexdigest()[:16]))
        self.usage.append(usage)
        self.notes = out.notes
        props, seen = [], set()
        for q in out.proposals:
            if q.edit_id in idmap:
                parent, desc, smi = idmap[q.edit_id]
            elif q.smiles:
                smi, parent, desc = canonical(q.smiles), beam[0].smiles, "free SMILES"
            else:
                continue
            if smi and smi not in tried and smi not in seen:
                seen.add(smi)
                props.append((parent, f"{q.edit_id or 'free'}: {desc}", smi, q.reason))
        return props[:n]

    def propose(self, beam, tried, n, history=(), **kw):
        """Synchronous form, used only by the e1 check against the old run_search loop."""
        return asyncio.run(self.apropose(beam, tried, n, history))


# ======================================================================================= search
async def one_run(out: Path, which: str, rep: int, backend: str, run_file: Path, log_dir: Path, budget=None, ev=None):
    c = config()
    p = molecule_params(out, c)
    S = formulas_of(out)
    shown = (out / "ingest/formulas_flat.txt").read_text().split()
    sd = seeds_of(out, which)
    t0 = time.time()
    ev0, meas, held, gap, info = evaluator(out, c)
    ev = ev or ev0
    s = ev.s
    prop = Proposer09(backend, formulas=sorted(S), shown=shown, log_dir=log_dir, p=p, n_planes=len(meas.z_offsets),
                      cap=c["cost_cap_usd"], effort=c["effort"], parents=c["parents"], max_edits=c["max_edits"])
    rank = make_rank(p["lam"], p["off"], p["iou_min"], S)
    res = await run_search_graph(SearchDeps(
        ev=ev, proposer=prop, seeds=sd, budget=budget or c["budget"], beam_k=c["beam_k"], per_round=c["per_round"],
        rank=rank, log=lambda x: print(f"{out.name} {which}{rep} {x}", flush=True)))
    hist = sorted(res["history"], key=lambda h: -(h["rank"] if h["rank"] is not None else -9))
    top = []
    for h in hist[:10]:
        X, m = ev.stacks[h["smiles"]]
        hs = plane_score(held["img"], meas.px, X, s.px, m.z0_index - gap, m, ev.mask)
        top.append(dict(smiles=h["smiles"], formula=formula(h["smiles"]), on_list=formula(h["smiles"]) in S,
                        score=h["score"], rank=h["rank"], iou=h["iou"], complexity=complexity(h["smiles"]),
                        rings=ring_sizes(h["smiles"]), per_plane=h["per_plane"], held_out=round(hs, 4),
                        z0_index=m.z0_index, angle=m.angle, mirror=m.mirror))
    res.update(molecule=out.name, seed_set=which, repeat=rep, seeds=sd, top10=top, wall_s=round(time.time() - t0, 1),
               held_out_scan=held["scan"], z_offsets=meas.z_offsets, params=p, config_sha=c["code_sha256"],
               backend=backend, claude_usage=prop.usage,
               claude_cost_usd=round(sum(u.get("cost_usd") or 0 for u in prop.usage), 4),
               stopped_at_cap=prop.stopped_at_cap, command=" ".join(sys.argv))
    run_file.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(run_file, "w"), indent=1)
    print(f"DONE {out.name} {which}{rep}: top1 {top[0]['smiles']} score {top[0]['score']:.4f} rank {top[0]['rank']} "
          f"held-out {top[0]['held_out']:.3f} cost ${res['claude_cost_usd']} wall {res['wall_s']}s", flush=True)
    return res, held


async def stage_search(out: Path, which: str, repeats, backend: str):
    for rep in repeats:
        f = out / "runs" / f"{which}_{rep}.json"
        if f.exists():
            continue
        await one_run(out, which, rep, backend, f, out / "claude" / f"{which}_{rep}")


def runs(out: Path) -> list[dict]:
    return [json.load(open(f)) for f in sorted((out / "runs").glob("*.json"))]


# ======================================================================================= B1, B2
def memo_evaluator(out: Path, c: dict, src: Evaluator) -> Evaluator:
    """For the e1 loop checks only: a new structure counts as one evaluation, but its score is taken from `src`
    (same scorer, same settings) instead of being simulated again. Structures `src` never saw are simulated."""
    e, *_ = evaluator(out, c)

    class Memo(type(e)):
        def __call__(self, smiles, **kw):
            smi = canonical(smiles) if smiles else None
            if smi and smi not in self.cache and smi in src.cache:
                self.n_eval += 1
                self.cache[smi] = src.cache[smi]
                if smi in src.stacks:
                    self.stacks[smi] = src.stacks[smi]
                return src.cache[smi]
            if smi and smi in src.failed:
                self.failed.add(smi)
                return None
            return super().__call__(smiles, **kw)
    e.__class__ = Memo
    return e


async def stage_e1(out: Path):
    d = out / "e1"
    checks = {}
    c = config()
    ev_fake, *_ = evaluator(out, c)
    fake, held = await one_run(out, "A", 0, "fake", d / "fake_run.json", d / "fake_logs", ev=ev_fake)
    logs = sorted((d / "fake_logs").glob("round_*.json"))
    prompts = ["\n".join(json.load(open(f))["prompt"]) for f in logs]
    rows = [ln for ln in prompts[-1].splitlines() if " | " in ln and not ln.startswith("Scored")]
    checks["completes_budget"] = fake["n_eval"] == config()["budget"]
    checks["eight_columns_with_rings"] = all(len(ln.split(" | ")) == 8 for ln in rows)
    checks["per_plane_count"] = {len(ln.split(" | ")[3].split()) for ln in rows} == {len(fake["z_offsets"])}
    checks["held_out_scan_absent"] = all(str(held["scan"]) not in p for p in prompts)
    rk = [ln.split(" | ")[0] for ln in rows]
    nums = [float(x) for x in rk if x != "VETOED"]
    checks["sorted_by_rank_vetoed_last"] = nums == sorted(nums, reverse=True) and ("VETOED" not in rk or rk.index("VETOED") == len(nums))
    checks["no_molecule_name_in_prompt"] = all(not re.search(r"\bM\d+b?\b", p) for p in prompts)
    rep, _ = await one_run(out, "A", 0, "replay", d / "replay_run.json", d / "fake_logs", ev=memo_evaluator(out, c, ev_fake))
    hist = lambda r: [(h["smiles"], round(h["score"], 5), h["rank"]) for h in r["history"]]   # noqa: E731
    checks["replay_reproduces_history"] = hist(fake) == hist(rep)
    checks["agents_logged_by_pydantic_ai"] = all(json.load(open(f)).get("agent") == "proposer_agent" for f in logs)
    # the pydantic-graph search loop must equal the old run_search loop for the same proposals
    p = molecule_params(out, c)
    _, meas, *_ = evaluator(out, c)
    ev = memo_evaluator(out, c, ev_fake)
    prop = Proposer09("replay", formulas=sorted(formulas_of(out)), shown=[], log_dir=d / "fake_logs", p=p,
                      n_planes=len(meas.z_offsets), cap=c["cost_cap_usd"])
    old = await asyncio.to_thread(run_search, meas, seeds_of(out, "A"), prop, budget=c["budget"], beam_k=c["beam_k"],
                                  per_round=c["per_round"], evaluator=ev, log=lambda x: None,
                                  rank=make_rank(p["lam"], p["off"], p["iou_min"], formulas_of(out)))
    checks["graph_equals_old_loop"] = hist(old) == hist(fake)
    res = dict(checks=checks, passed=all(checks.values()), n_rounds=len(logs), wall_s=fake["wall_s"],
               note="replay and old-loop checks reuse the fake run's scores (memo_evaluator); they test the loop, not the scorer")
    json.dump(res, open(d / "e1.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


def stage_p1check(out: Path):
    """B2: with the fair scorer, a candidate scored fresh equals the same candidate scored after a parent with a
    different angle (path independence), within 0.003."""
    c = config()
    cands = [x["smiles"] for x in json.load(open(out / "sigma.json"))["seeds"] if x][:4]
    nb = []
    for s in cands[:2]:
        nb += [t for _, t in neighbors(s, kinds=("replace", "add"))][:3]
    cands = (cands + nb)[:10]
    rows = []
    for smi in cands:
        e1, *_ = evaluator(out, c)
        a = e1(smi)
        e2, *_ = evaluator(out, c)
        e2.cache["C"] = type(a)("C", 0.0, [], (a.angle + 97.0) % 360, not a.mirror, 1)   # a misleading parent angle
        b = e2(smi, parent="C")
        rows.append(dict(smiles=smi, fresh=a.score, after_parent=b.score, diff=round(abs(a.score - b.score), 5),
                         seconds=a.seconds))
        print(rows[-1], flush=True)
    res = dict(rows=rows, max_diff=max(r["diff"] for r in rows), passed=max(r["diff"] for r in rows) <= 0.003,
               mean_seconds=float(np.mean([r["seconds"] for r in rows])))
    json.dump(res, open(out / "p1check.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}))


# ======================================================================================= judge (Gate C, 09)
def decoys():
    out = []
    for ln in (ROOT / "evals/decoys.smi").read_text().splitlines():
        if ln.strip() and not ln.startswith("#"):
            smi, name = ln.split(None, 1)
            out.append((smi, name))
    return out


def stage_judge(out: Path):
    c = config()
    p = molecule_params(out, c)
    S = formulas_of(out)
    rank = make_rank(p["lam"], p["off"], p["iou_min"], S)
    R = runs(out)
    t0 = time.time()
    ev, meas, held, gap, info = evaluator(out, c)

    def ho(smi):
        X, m = ev.stacks[smi]
        return plane_score(held["img"], meas.px, X, ev.s.px, m.z0_index - gap, m, ev.mask)

    def sc(smi, edit="control"):
        r = ev(smi, edit=edit)
        if r is None:
            return None
        v = rank(r)
        smi = r.smiles                                       # canonical; the evaluator keys its cache by it
        return dict(smiles=smi, score=r.score, rank=None if v is None else round(v, 5), iou=r.iou,
                    held_out=round(ho(smi), 4), complexity=complexity(smi), formula=formula(smi), rings=ring_sizes(smi))

    per_run = []
    pose_err = []
    for r in R:
        ranked = [x for x in r["top10"] if x["rank"] is not None]
        if not ranked:
            per_run.append(dict(set=r["seed_set"], repeat=r["repeat"], top1=None, rank=None, runner_up=None, scaffold=None))
            continue
        per_run.append(dict(set=r["seed_set"], repeat=r["repeat"], top1=ranked[0]["smiles"], rank=ranked[0]["rank"],
                            runner_up=ranked[1]["rank"] if len(ranked) > 1 else None, scaffold=scaffold(ranked[0]["smiles"]),
                            top3=[x["smiles"] for x in ranked[:3]]))
    ans = max((x for x in per_run if x["rank"] is not None), key=lambda x: x["rank"])
    answer = ans["top1"]
    print("answer", answer, flush=True)
    res = dict(molecule=out.name, answer=answer, per_run=per_run, sigma=p["sigma"], params=p)
    res["answer_row"] = sc(answer)
    # pose error: fresh rescore against the search score for each run's top1
    for x in per_run:
        if x["top1"]:
            srch = next(h["score"] for r in R for h in r["history"] if h["smiles"] == x["top1"])
            pose_err.append(abs(sc(x["top1"])["score"] - srch))
    res["decoys"] = [x | dict(name=n) for s, n in decoys() if (x := sc(s))]
    rng = np.random.default_rng(0)
    nb = list(neighbors(answer, kinds=("replace", "add", "remove", "move")))
    pick = [nb[i] for i in sorted(rng.choice(len(nb), size=min(c["n_neighbours"], len(nb)), replace=False))]
    res["n_neighbours_total"] = len(nb)
    res["neighbours"] = [x | dict(edit=d) for d, s in pick if (x := sc(s, d))]
    iso = [(d, s) for d, s in neighbors(answer, kinds=("switch", "move")) if formula(s) == formula(answer) and s != answer]
    pick = [iso[i] for i in sorted(rng.choice(len(iso), size=min(c["n_isomers"], len(iso)), replace=False))] if iso else []
    res["isomers"] = [x | dict(edit=d) for d, s in pick if (x := sc(s, d))]
    res["seeds"] = [x | dict(set=w) for w in SETS for s in seeds_of(out, w) if (x := sc(s))]
    # σ_eff: tip-setting σ, conformer spread of the answer, and the remaining pose error
    conf = []
    for k in c["conf_seeds_sigma_eff"]:
        e, *_ = evaluator(out, c, conf_seed=k)
        e.mask = ev.mask
        r = e(answer)
        if r:
            conf.append(r.score)
    sd_conf = float(np.std(conf, ddof=1)) if len(conf) > 1 else 0.0
    sd_pose = float(np.sqrt(np.mean(np.square(pose_err)))) if pose_err else 0.0
    res["sigma_parts"] = dict(tip=p["sigma"], conformer=sd_conf, pose=sd_pose, conf_scores=conf, pose_errors=pose_err)
    res["sigma_eff"] = float(np.sqrt(p["sigma"] ** 2 + sd_conf ** 2 + sd_pose ** 2))
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(out / "judge.json", "w"), indent=1, default=float)
    judge_report(out)


def judge_report(out: Path):
    c = config()
    x = json.load(open(out / "judge.json"))
    sig, se = x["sigma"], x["sigma_eff"]
    a = x["answer_row"]
    table, lines = [], []

    def add(check, st, value, rule, detail=""):
        table.append(f"| {check} | {st} | {value} | {rule} |")
        if detail:
            lines.append(f"- **{check}**: {detail}")
    dec = [r for r in x["decoys"] if r["rank"] is not None]
    dr = np.array([r["rank"] for r in dec])
    z = (a["rank"] - dr.mean()) / dr.std(ddof=1) if len(dr) >= 3 else float("nan")
    raw = np.array([r["score"] for r in x["decoys"]])
    z_raw = (a["score"] - raw.mean()) / raw.std(ddof=1)
    above_d = [r["name"] for r in dec if r["rank"] >= a["rank"]]
    above_n = [r["edit"] for r in x["neighbours"] if r["rank"] is not None and r["rank"] >= a["rank"]]
    above_i = [r["edit"] for r in x["isomers"] if r["rank"] is not None and r["rank"] >= a["rank"]]
    neg = not above_d and not above_n and (z >= 3 or (np.isnan(z) and z_raw >= 3))
    add("negative control", "PASS" if neg else "FAIL",
        f"z {z:.1f} (raw z {z_raw:.1f}); decoys vetoed {len(x['decoys']) - len(dec)}/{len(x['decoys'])}, above {len(above_d)}; "
        f"neighbours above {len(above_n)}/{len(x['neighbours'])}", "above all; z ≥ 3",
        f"decoys above {above_d or 'none'}; neighbours above {above_n or 'none'}")
    add("isomers", "PASS" if not above_i else "FAIL", f"above {len(above_i)}/{len(x['isomers'])}",
        "answer above every same-formula isomer", f"isomers above: {above_i or 'none'}")
    ru = max([r["rank"] for r in x["neighbours"] + x["isomers"] if r["rank"] is not None and r["smiles"] != x["answer"]] +
             [r["runner_up"] for r in x["per_run"] if r["runner_up"] is not None and r["top1"] == x["answer"]] +
             [r["rank"] for r in x["per_run"] if r["top1"] not in (x["answer"], None)] + [-9])
    margin = a["rank"] - ru
    add("margin", "PASS" if margin >= 2 * se else "UNRESOLVED", f"{margin / sig:.1f}σ, {margin / se:.1f}σ_eff",
        "≥ 2σ_eff, else unresolved", f"answer {a['rank']:.4f}, runner-up {ru:.4f}, σ {sig:.4f}, σ_eff {se:.4f} "
        f"(tip {x['sigma_parts']['tip']:.4f}, conformer {x['sigma_parts']['conformer']:.4f}, pose {x['sigma_parts']['pose']:.4f})")
    agree = {}
    for w in SETS:
        scs = [r["scaffold"] for r in x["per_run"] if r["set"] == w]
        valid = [s for s in scs if s is not None]
        top = max(set(valid), key=valid.count) if valid else None
        agree[w] = (top, valid.count(top) if valid else 0, len(scs))
    ok = all(v[1] >= 2 for v in agree.values()) and len({v[0] for v in agree.values()}) == 1
    add("agreement", "PASS" if ok else "FAIL", ", ".join(f"set {w} {v[1]}/{v[2]}" for w, v in agree.items())
        + ("; same core" if len({v[0] for v in agree.values()}) == 1 else "; different cores"),
        "≥ 2/3 in both sets, same core", "; ".join(f"set {w}: {v[0]}" for w, v in agree.items()))
    bs = max((s for s in x["seeds"] if s["rank"] is not None), key=lambda s: s["rank"], default=None)
    hold = bs is not None and a["held_out"] >= bs["held_out"]
    add("held-out plane", "PASS" if hold else "FAIL",
        f"answer {a['held_out']:.4f}, best seed {bs['held_out'] if bs else 'n/a'}", "answer ≥ best seed")
    resolved = neg and ok and margin >= 2 * se
    txt = [f"# Gate C (09 rules), {out.name}", "", f"Answer: `{x['answer']}` ({a['formula']}, rings {a['rings']}), "
           f"raw score {a['score']:.4f}, rank {a['rank']:.4f}, IoU {a['iou']}, held-out {a['held_out']:.4f}.", "",
           f"**Label: {'RESOLVED' if resolved else 'UNRESOLVED'}** (rule: {c['resolved_rule']})", "",
           "| Check | Status | Value | Rule |", "|---|---|---|---|"] + table + ["", "## Details", ""] + lines
    (out / "judge.md").write_text("\n".join(txt) + "\n")
    x["label"] = "resolved" if resolved else "unresolved"
    json.dump(x, open(out / "judge.json", "w"), indent=1, default=float)
    print("\n".join(txt))


# ======================================================================================= answer card
def stage_card(out: Path):
    c = config()
    p = molecule_params(out, c)
    S = formulas_of(out)
    x = json.load(open(out / "judge.json"))
    R = runs(out)
    sig, se = x["sigma"], x["sigma_eff"]
    # every scored candidate over all runs (fair scorer: one score per structure)
    pool = {}
    for r in R:
        for h in r["history"]:
            pool[h["smiles"]] = h
    lam_rows = []
    for lam in (0.0, sig, c["lambda"], 2 * sig, 3 * sig):
        for off_on in (True, False):
            rk = make_rank(lam, p["off"] if off_on else 0.0, p["iou_min"], S)
            best = max(((rk(_H(h)), s) for s, h in pool.items() if rk(_H(h)) is not None), default=(None, None))
            lam_rows.append(dict(lam=round(lam, 4), off_list_cost=off_on, top=best[1], rank=best[0]))
    # side groups without λ: CH3 and OH at every aromatic CH of the answer's bare core
    ev, meas, held, gap, info = evaluator(out, c)
    core = scaffold(x["answer"])
    base = ev(core)
    side = []
    m = Chem.MolFromSmiles(core)
    sites = [a.GetIdx() for a in m.GetAtoms() if a.GetIsAromatic() and a.GetSymbol() == "C" and a.GetTotalNumHs() == 1]
    for i in sites:
        for g in ("C", "O"):
            s = add_group(core, i, g)
            r = ev(s) if s else None
            if r:
                side.append(dict(site=i, group="CH3" if g == "C" else "OH", smiles=r.smiles, score=r.score, iou=r.iou,
                                 gain_sigma_eff=round((r.score - base.score) / se, 2)))
                print("side", side[-1], flush=True)
    # feature agreement across runs (top-3 of each run)
    feats = {}
    for pr in x["per_run"]:
        for s in pr.get("top3") or []:
            feats.setdefault(scaffold(s), set()).add((pr["set"], pr["repeat"]))
    n_runs = len(x["per_run"])
    agree = sorted(((k, len(v)) for k, v in feats.items()), key=lambda t: -t[1])[:6]
    card = dict(answer=x["answer"], label=x["label"], lam_table=lam_rows, core=core, core_score=base.score if base else None,
                side_groups=side, core_agreement=[dict(core=k, runs=n, of=n_runs) for k, n in agree])
    json.dump(card, open(out / "card.json", "w"), indent=1, default=float)
    a = x["answer_row"]
    L = [f"# Answer card, {out.name}", "",
         f"**Answer:** `{x['answer']}` ({a['formula']}, rings {a['rings']}). **Label: {x['label'].upper()}.**", "",
         f"Raw score {a['score']:.4f}; rank {a['rank']:.4f}; footprint IoU {a['iou']}; held-out plane {a['held_out']:.4f}. "
         f"Noise σ {sig:.4f} (tip settings), σ_eff {se:.4f}.", "", "Gate C: see `judge.md`.", "",
         "## Does the answer depend on λ?", "", "| λ | off-list cost | top candidate | rank |", "|---|---|---|---|"]
    L += [f"| {r['lam']} | {'yes' if r['off_list_cost'] else 'no'} | `{r['top']}` | {r['rank']:.4f} |" for r in lam_rows if r["top"]]
    L += ["", f"## Side groups tested without λ (bare core `{core}`, raw score {base.score if base else float('nan'):.4f})", "",
          "| site | group | raw gain (σ_eff) | IoU |", "|---|---|---|---|"]
    L += [f"| {s['site']} | {s['group']} | {s['gain_sigma_eff']:+.1f} | {s['iou']} |" for s in sorted(side, key=lambda s: -s["gain_sigma_eff"])]
    L += ["", "## How often each core appears in the top 3 of a run", "", "| core | runs |", "|---|---|"]
    L += [f"| `{k}` | {n}/{n_runs} |" for k, n in agree]
    L += ["", "Confidence is relative, not calibrated: no molecule in the data has a confirmed structure."]
    (out / "card.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


class _H:
    """A history row seen as a Scored-like object for make_rank."""
    def __init__(self, h):
        self.smiles, self.score, self.iou = h["smiles"], h["score"], h["iou"]


# ======================================================================================= B4 leakage
def stage_leakage():
    """B4 (v2, user decision 17 Dec about 04:25). SMILES this run produced itself (its own seed_agent responses) may appear in later prompts. FAIL if an earlier SMILES (experiments 04-08 or the sealed paper
    file) or a molecule name appears in any instruction or seed prompt, or if a seed is not in its logged
    seed_agent response. A seed equal to an earlier structure is reported as a rediscovery, not a failure.
    The v1 rule (any seed equal to an earlier structure fails) is kept on file as leakage_strict_v1.json."""
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    old = set()
    for f in glob.glob(str(ROOT / "experiments/0[4-8]*/**/*.json"), recursive=True):
        try:
            t = open(f).read()
        except Exception:
            continue
        for m in re.finditer(r'"(?:smiles|top1|canonical|answer)":\s*"([^"]+)"', t):
            s = canonical(m.group(1)) if Chem.MolFromSmiles(m.group(1)) else None
            if s:
                old.add(s)
    sealed = EXP / "sealed/paper_structures.json"
    if sealed.exists():
        for s in json.load(open(sealed)).get("smiles", []):
            if canonical(s):
                old.add(canonical(s))
    token = re.compile(r"[A-Za-z0-9@+\-\[\]\(\)=#/\\%.]{6,}")

    def own(mol_dir: Path) -> set:
        """SMILES this run produced itself: every structure in its own logged seed_agent responses."""
        got = set()
        for log in mol_dir.glob("claude/seeds_*.json"):
            for x in json.loads(json.load(open(log))["response"]).get("seeds", []):
                if canonical(x["smiles"]):
                    got.add(canonical(x["smiles"]))
        return got

    def old_in(text, allowed=frozenset()):
        hits = []
        for t in set(token.findall(text)):
            if any(ch in t for ch in "()=[]") or t.lower() != t.upper():
                m = Chem.MolFromSmiles(t) if any(c in t for c in "cCnNoO") else None
                if m is not None and Chem.MolToSmiles(m) in old and Chem.MolToSmiles(m) not in allowed:
                    hits.append(t)
        return hits

    hits, notes, files = [], [], 0
    for f in sorted(glob.glob(str(EXP / "molecules/**/claude/**/*.json"), recursive=True)):
        files += 1
        x = json.load(open(f))
        instr = x.get("system", "") or ""
        prompts = x.get("prompt", []) or []
        is_seed = "/claude/seeds_" in f
        allowed = own(Path(f).parents[1]) if Path(f).parent.name == "claude" else own(Path(f).parents[2])
        texts = [instr] + (prompts if is_seed else [])      # round tables hold this run's own candidates
        for t in texts:
            if re.search(r"\bM\d+b?\b", t):
                hits.append(dict(file=f, kind="molecule name in a prompt"))
            for s in old_in(t, allowed):
                hits.append(dict(file=f, kind="earlier SMILES in a prompt", smiles=s))
    for f in sorted(glob.glob(str(EXP / "molecules/*/seeds/seeds_[AB]_first.json"))):
        for s in json.load(open(f))["seeds"]:
            if s.get("canonical") in old:
                notes.append(dict(file=f, kind="rediscovery (first-round seed, later replaced)", smiles=s["canonical"]))
    for f in sorted(glob.glob(str(EXP / "molecules/*/seeds/seeds_[AB].json"))):
        files += 1
        x = json.load(open(f))
        mol_dir = Path(f).parents[1]
        w = x["set"]
        logged = set()
        for log in (mol_dir / "claude" / f"seeds_{w}.json", mol_dir / "claude" / f"seeds_{w}_reask.json"):
            if log.exists():
                resp = json.loads(json.load(open(log))["response"])
                logged |= {canonical(s["smiles"]) for s in resp.get("seeds", []) if canonical(s["smiles"])}
        for s in x["seeds"]:
            c = s.get("canonical")
            if c and c not in logged:
                hits.append(dict(file=f, kind="seed not in its logged seed_agent response", smiles=c))
            if c in old:
                notes.append(dict(file=f, kind="rediscovery: seed equals an earlier structure", smiles=c))
    res = dict(rule="v2 split check", n_old_structures=len(old), files_checked=files, hits=hits,
               rediscoveries=notes, passed=not hits)
    json.dump(res, open(EXP / "leakage.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("hits", "rediscoveries")}), hits[:5], notes)


# ======================================================================================= pipeline graph
@dataclass
class PipeDeps:
    out: Path
    data: Path | None
    formulas: Path
    sets: list
    repeats: list
    backend: str
    parallel: asyncio.Semaphore


def pipeline_graph():
    """ingest -> seeds -> sigma -> map over (set, repeat) -> search_run (parallel processes) -> join -> judge -> card"""
    g = GraphBuilder(name="pipeline", deps_type=PipeDeps, output_type=dict)

    @g.step
    async def ingest(ctx: StepContext[None, PipeDeps, None]) -> None:
        d = ctx.deps
        if not (d.out / "ingest/info.json").exists():
            if d.data is None:
                raise SystemExit("--data is needed for the ingest stage")
            stage_ingest(d.data, d.out, d.formulas)

    @g.step
    async def seeds(ctx: StepContext[None, PipeDeps, None]) -> None:
        await stage_seeds(ctx.deps.out)

    @g.step
    async def sigma(ctx: StepContext[None, PipeDeps, None]) -> list[tuple[str, int]]:
        d = ctx.deps
        if not (d.out / "sigma.json").exists():
            await stage_sigma(d.out)
        return [(w, r) for w in d.sets for r in d.repeats]

    @g.step
    async def search_run(ctx: StepContext[None, PipeDeps, tuple[str, int]]) -> dict:
        """One search run in its own process (the simulator is CPU and GPU bound); at most `parallel` at a time."""
        d = ctx.deps
        w, r = ctx.inputs
        f = d.out / "runs" / f"{w}_{r}.json"
        if not f.exists():
            async with d.parallel:
                (d.out / "logs").mkdir(parents=True, exist_ok=True)
                with open(d.out / "logs" / f"search_{w}_{r}.log", "w") as log:
                    proc = await asyncio.create_subprocess_exec(
                        sys.executable, "-I", str(Path(__file__).resolve()), "search", "--out", str(d.out), "--set", w,
                        "--repeats", str(r), "--backend", d.backend, stdout=log, stderr=subprocess.STDOUT,
                        env=dict(os.environ, OMP_NUM_THREADS="4"))
                    rc = await proc.wait()
            if rc != 0 or not f.exists():
                raise RuntimeError(f"search run {w}{r} failed (exit {rc}); see logs/search_{w}_{r}.log")
        x = json.load(open(f))
        return dict(set=w, repeat=r, top1=x["top10"][0]["smiles"], cost=x["claude_cost_usd"])

    collect = g.join(reduce_list_append, initial_factory=list[dict])

    @g.step
    async def judge(ctx: StepContext[None, PipeDeps, list[dict]]) -> list[dict]:
        if not (ctx.deps.out / "judge.json").exists():
            stage_judge(ctx.deps.out)
        return sorted(ctx.inputs, key=lambda x: (x["set"], x["repeat"]))     # keyed, not arrival order

    @g.step
    async def card(ctx: StepContext[None, PipeDeps, list[dict]]) -> dict:
        if not (ctx.deps.out / "card.json").exists():
            stage_card(ctx.deps.out)
        j = json.load(open(ctx.deps.out / "judge.json"))
        return dict(molecule=ctx.deps.out.name, answer=j["answer"], label=j.get("label"), runs=ctx.inputs)

    g.add(g.edge_from(g.start_node).to(ingest), g.edge_from(ingest).to(seeds), g.edge_from(seeds).to(sigma),
          g.edge_from(sigma).map().to(search_run), g.edge_from(search_run).to(collect), g.edge_from(collect).to(judge),
          g.edge_from(judge).to(card), g.edge_from(card).to(g.end_node))
    return g.build()


async def stage_pipeline(a, out: Path):
    c = config()
    deps = PipeDeps(out=out, data=Path(a.data) if a.data else None, formulas=Path(a.formulas), sets=a.set.split(","),
                    repeats=[int(r) for r in a.repeats.split(",")], backend=a.backend or c["backend"],
                    parallel=asyncio.Semaphore(a.parallel))
    res = await pipeline_graph().run(deps=deps)
    print(json.dumps(res, indent=1))


def stage_graph():
    txt = ["# Experiment 09 orchestration (pydantic-graph)", "",
           "Rendered by `scripts/solve.py graph` from the graph definitions themselves.", "",
           "## Pipeline (scripts/solve.py)", "", "```mermaid", pipeline_graph().render(), "```", "",
           "## Search loop (src/afm2struct/flow.py)", "", "```mermaid", SEARCH.render(), "```", ""]
    (EXP / "graphs.md").write_text("\n".join(txt))
    print("\n".join(txt))


# ======================================================================================= main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["freeze", "ingest", "seeds", "sigma", "search", "judge", "card", "e1", "p1check",
                                      "leakage", "report", "pipeline", "graph"])
    ap.add_argument("--data")
    ap.add_argument("--formulas", default=str(ROOT / "eval_dataset/raw/zenodo_18891055/Formulas-CnHnNnOn-DBE-Acetone.txt"))
    ap.add_argument("--out")
    ap.add_argument("--set", default="A,B")
    ap.add_argument("--repeats", default="0,1,2")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    out = Path(a.out) if a.out else None
    if a.stage == "freeze":
        stage_freeze(a.note)
    elif a.stage == "ingest":
        config(); stage_ingest(Path(a.data), out, Path(a.formulas))
    elif a.stage == "seeds":
        asyncio.run(stage_seeds(out))
    elif a.stage == "sigma":
        asyncio.run(stage_sigma(out))
    elif a.stage == "search":
        c = config()
        for w in a.set.split(","):
            asyncio.run(stage_search(out, w, [int(r) for r in a.repeats.split(",")], a.backend or c["backend"]))
    elif a.stage == "judge":
        stage_judge(out)
    elif a.stage == "report":
        judge_report(out)
    elif a.stage == "card":
        stage_card(out)
    elif a.stage == "e1":
        asyncio.run(stage_e1(out))
    elif a.stage == "p1check":
        stage_p1check(out)
    elif a.stage == "leakage":
        stage_leakage()
    elif a.stage == "pipeline":
        asyncio.run(stage_pipeline(a, out))
    elif a.stage == "graph":
        stage_graph()
