"""Experiment 12 agent loop (plan 2.4), lean version for the M1 test run (user, 17 Dec about 16:00:
"for M1, run my agentic loop / just to test how well it perform / DOn't leake data from reference").

  design agent (generation 0)  -> 5 phenotypes
  repeat, at most 10 generations:
      forward pass (code, 09 evaluator)  -> V0 score (ranking, D2 provisional) and V4
      comparison agent (one call per new phenotype): region mismatches from images + ridge table
      review agent (one call per generation): next 5 = elite (code keeps it) + 2 edits + 1 crossover + 1 mutation
  stop: 10 generations, best V0 not up by SIGMA_STOP over 3 generations, or the cost cap.

Leakage: the loop never opens a path with 'paper_sealed' or 'paper_gt' (open_safe raises), its images are drawn here
from the ingest planes, the ridge map and the first guess only, and every prompt text is scanned for those
words before it is sent. Deviations from plan 2.4 for this test: the review agent writes the children's SMILES
itself (no separate forward design agent with tools); a code mutation (09 neighbour generator) fills up if fewer
than 4 valid new children come back; crossover is done by the agent in SMILES, not by the geometric cut.
"""
from __future__ import annotations

import asyncio
import io
import json
import random
import time
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from pydantic_ai import Agent, BinaryContent, NativeOutput

from afm2struct.agents import run_agent
from afm2struct.score import highpass

from . import EXP, compare as cmp, fuse, guard
from .forward import Forward, ring_sizes

COST_CAP = 10.0                 # USD for one run (user asked for a test run, 17 Dec about 16:00)
MAX_GEN = 10
SIGMA_STOP = 0.01               # stop if best V0 rose less than this over 3 generations (09 σ is about 0.005 to 0.02)
IOU_MIN = 0.5                   # 09 config iou_min: a candidate below this footprint overlap cannot be the best
FORBIDDEN = ("paper_sealed", "paper_gt", "paper", "Frye", "Fig. 10")


def rank_key(r: dict) -> float:
    return r["V0"] if (r.get("iou") or 0) >= IOU_MIN else r["V0"] - 1.0


def open_safe(path):
    p = guard(path)
    if any(f in str(p) for f in ("paper_sealed", "paper_gt")):
        raise PermissionError(f"{p}: reference data is closed to the loop")
    return p


def check_prompt(texts: list[str], extra: tuple = ()):
    for t in texts:
        for f in FORBIDDEN + tuple(extra):
            if f in t:
                raise RuntimeError(f"prompt contains '{f}'")


# known-molecule runs (user, 17 Dec about 18:35: "run this methodology with Opus 5.5 xtrahigh / On all the known
# molecules"; formula hint "Elements only, no size"): decision D4 without the size range. The truth is read here
# only to list its elements; its SMILES, formula and name are forbidden in the fixed prompt texts.
KNOWN_NAMES = {"TOAT": ("TOAT", "triangulene"), "TOAT-Cl-2Br": ("TOAT", "triangulene"),
               "H2Pc": ("H2Pc", "phthalocyanine"), "PTCDA": ("PTCDA", "perylene")}


def known_truth(name: str) -> dict | None:
    f = EXP / "input" / "known" / name / "info.json"
    if not f.exists():
        return None
    import re
    from rdkit import Chem
    gt = json.load(open(guard(f)))["ground_truth"]
    els = sorted(set(re.findall(r"[A-Z][a-z]?", gt["formula"])), key=lambda e: (e != "C", e != "H", e))
    smi = Chem.MolToSmiles(Chem.MolFromSmiles(gt["smiles"]))
    return dict(elements=els, smiles=smi, formula=gt["formula"],
                forbidden=(smi, gt["smiles"], gt["formula"]) + KNOWN_NAMES.get(name, (name,)))


# ------------------------------------------------------------------ agent outputs
class Seed(BaseModel):
    smiles: str
    formula: str = Field(description="RDKit Hill formula, e.g. C24H14O")
    ridge_features: str = Field(description="Which ridges and lobes of the images this structure follows.")


class Seeds(BaseModel):
    notes: str = Field(description="What the images show: size, rings, layout, protrusions. 2-5 sentences.")
    seeds: list[Seed]


class Mismatch(BaseModel):
    region: str = Field(description="Grid cell such as A1 or B3.")
    kind: Literal["ring shape", "missing ring", "extra ring", "side group", "heteroatom", "size", "position", "other"]
    evidence: str
    change: str = Field(description="Concrete change to the candidate that would fix it.")
    confidence: float = Field(ge=0, le=1)


class Comparison(BaseModel):
    summary: str = Field(description="One or two sentences on how well the candidate fits.")
    mismatches: list[Mismatch]


class Child(BaseModel):
    operator: Literal["edit", "crossover", "mutation", "jump", "grow"]
    parents: list[str] = Field(description="Candidate IDs, e.g. ['g1c3'] or two IDs for a crossover.")
    smiles: str
    reason: str


class Plan(BaseModel):
    notes: str = Field(description="Current hypotheses and what the scores rule out, 2-4 sentences.")
    children: list[Child]


# run 3 (user, 17 Dec about 17:00: "ridge mapping to fused should be taken care"): how to read fused against linked
# rings. An automatic ring-centre classifier was tried first and failed on the known molecules (it called fused
# rings in TOAT-Cl-2Br and H2Pc single-bond links), so only this guidance is given.
V3_READING = """

Reading rings in these images: two fused rings share one bond, so their loops touch along a common edge and their \
centres are about 2.4-2.9 Å apart. Two rings joined by a single bond have separate loops connected by one short \
ridge (about 1.5 Å) and centres about 4.3 Å apart. A CH2 link puts a tetrahedral carbon between the rings: a \
kink with a short bright spot. Rings that are joined but not fused often sit slightly higher or twisted, so at the \
closest heights they look brighter and less sharp than the fused part. The bond-ridge map averages over heights, so \
a connecting single bond and a shared edge can both look like one continuous ridge; check the gap between the \
loops before deciding they are fused."""

design_agent = Agent(name="design_agent", output_type=NativeOutput(Seeds), retries=1)
compare_agent = Agent(name="compare_agent", output_type=NativeOutput(Comparison), retries=1)
review_agent = Agent(name="review_agent", output_type=NativeOutput(Plan), retries=1)

SYSTEM = """You help identify an unknown flat organic molecule from constant-height CO-tip non-contact AFM \
images (frequency shift, Δf) and tunnelling-current maps. The molecule comes from the acetone extract of a \
carbonaceous meteorite, deposited on Cu(111). In Δf images at the closest tip height, bonds of a flat aromatic core \
appear as bright lines and ring centres darker; protruding or tilted groups look brighter and larger. The \
bond-ridge map is a Hessian ridge filter of the Δf images averaged over heights: bright lines follow bonds. \
Every candidate is simulated (ppafm, CO tip) and scored against the images by masked high-pass correlation, \
best over rotation, mirror, shift and height."""


def _png(fig, dpi=110) -> BinaryContent:
    import matplotlib.pyplot as plt
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return BinaryContent(data=b.getvalue(), media_type="image/png")


class Loop:
    def __init__(self, name: str, run: str, backend: str = "api", fake: dict | None = None,
                 wall_k: float | None = None, linked: bool = False, v3: bool = False,
                 model: str | None = None, cost_cap: float = COST_CAP, early_stop: bool = True,
                 effort: str = "high", noq: bool = False, jumps: bool = False, jump_sim: float = 0.6):
        self.name, self.backend, self.fake = name, backend, fake or {}
        self.cost_cap, self.early_stop, self.effort = cost_cap, early_stop, effort
        self.known = known_truth(name)            # None for a meteorite molecule
        import afm2struct.agents as _ag
        if model and model != _ag.MODEL:
            # run 4 (user, 17 Dec about 17:08: "start run4 with fable ... cap of $25"): the model is switched in
            # this process only; the 09 agents file is not changed. Fable 5.2 price: $8 / $40 per MTok.
            _ag.MODEL = model
            if model.startswith("claude-fable"):
                _ag.PRICE.update(input=8.0, output=40.0, cache_read=0.20, cache_write=10.0)
        self.model = _ag.MODEL
        self.wall_k, self.linked, self.v3 = wall_k, linked, v3
        self.dir = EXP / "runs" / name / run
        self.dir.mkdir(parents=True, exist_ok=True)
        self.noq = noq
        # jumps (user, 17 Dec about 20:45, M4: "how can we have more drastic changes", chose "Bigger jumps"): each
        # generation is elite + 1 edit + 1 crossover + 2 jumps, a jump being a new, larger ring skeleton; code
        # rejects a jump with Morgan Tanimoto > 0.6 to any earlier candidate before it is simulated.
        self.jumps = jumps
        # middle ground (user, 17 Dec about 20:55: "is there a middle ground in jump", chose "1 jump + 1 grow"): with
        # jumps on, a generation is elite + 1 edit + 1 crossover + 1 grow + 1 jump; a child rejected by the checks
        # below gets one retry from the review agent with the reason, before the code fill-up.
        # jump_sim (user, 17 Dec about 21:50): 0.7 for M3, whose C52-C58 candidates share large pyrene and
        # perylene arms, so every M3 jump came back at 0.66 to 0.75 against the default 0.6.
        self.sim_limit = {"jump": jump_sim, "grow": 0.75}
        self.sim_rejects: list[dict] = []
        self._last_review: str | None = None
        self.F = Forward(name, wall_k, df_outline=v3, noq=noq)
        m = self.F.meas
        self.px, self.planes, self.offs = m.px, m.planes, self.F.offs
        pf = self.px / fuse.UP
        self.mask_fine = fuse.mask_of(fuse.up(self.planes[:, :, -1]), pf)
        proc = EXP / "processing" / name
        self.ridge = np.load(open_safe(proc / "ridge_map.npy"))
        self.fg = json.load(open(open_safe(proc / "first_guess.json")))
        info = json.load(open(open_safe(proc / "ingest/info.json")))
        self.info = info
        import solve
        S = solve.neutral_set(open_safe(info["formulas_file"])) if hasattr(solve, "neutral_set") else None
        if S is None:
            from afm2struct.search import neutral_set
            S = neutral_set(open_safe(info["formulas_file"]))
        self.on_list = S if self.known is None else set()
        flt = dict(solve.config()["flat_filter"])
        if v3:                                  # run 3: no 40-carbon cap (list goes to C70), unsaturation floor 0.40
            flt.update(c_max=200, dbe_per_c=0.40)
        self.flt = flt
        self.flat = solve.flat_subset(S, flt) if self.known is None else []
        self.cost = 0.0
        self.n_pop = 5
        self.pop: dict[str, dict] = {}            # id -> record
        self.log = []

    # ------------------------------------------------------------------ images
    def img_measured(self) -> BinaryContent:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = self.planes.shape[2]
        fig, ax = plt.subplots(1, n, figsize=(2.6 * n, 3.0))
        for j in range(n):
            h = highpass(self.planes[:, :, j], 2.5 / self.px); v = np.percentile(np.abs(h), 99.5)
            ax[j].imshow(h, cmap="gray", vmin=-v, vmax=v); ax[j].set_title(f"+{self.offs[j]:.2f} Å", fontsize=8)
            ax[j].set_xticks([]); ax[j].set_yticks([])
        H, W = self.planes.shape[:2]
        ax[-1].plot([W * 0.05, W * 0.05 + 5 / self.px], [H * 0.94] * 2, color="white", lw=2)
        return _png(fig)

    def img_ridge(self) -> BinaryContent:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import PowerNorm
        S = np.load(open_safe(EXP / "processing" / self.name / "stack.npz"))
        Hm, Wm = S["df"].shape[:2]
        Hz, Wz = self.ridge.shape
        fig, ax = plt.subplots(1, 2, figsize=(7, 3.6))
        for k in range(2):
            ax[k].imshow(self.ridge, cmap="magma", norm=PowerNorm(0.7, vmin=0, vmax=1))
            ax[k].set_xticks([]); ax[k].set_yticks([])
        P = np.array(self.fg["atoms_px"]).reshape(-1, 2) * [(Hz - 1) / (Hm - 1), (Wz - 1) / (Wm - 1)]
        for i, j in self.fg["bonds"]:
            ax[1].plot(P[[i, j], 1], P[[i, j], 0], color="#35c4e8", lw=1)
        if len(P):
            ax[1].plot(P[:, 1], P[:, 0], "o", ms=2.5, color="#35c4e8")
        ax[0].set_title("bond-ridge map", fontsize=8)
        ax[1].set_title("automatic atom picks (sparse, unreliable)", fontsize=8)
        return _png(fig)

    # ------------------------------------------------------------------ agents
    async def call(self, agent, content, log_name, extra=None, fixed=False):
        texts = [c for c in content if isinstance(c, str)]
        check_prompt(texts + [self.system()])
        if self.known:      # the system text and the seed prompt hold no candidate SMILES, so the truth must not be there
            check_prompt([self.system()] + (texts if fixed else []), self.known["forbidden"])
        if self.cost >= self.cost_cap:
            raise RuntimeError("cost cap reached")
        resp = None
        if self.backend == "fake":
            resp = self.fake[agent.name](texts)
        out, usage, _ = await run_agent(agent, content, instructions=self.system(), backend=self.backend, response=resp,
                                        effort=self.effort, log_file=self.dir / "claude" / f"{log_name}.json", extra_log=extra)
        self.cost += usage["cost_usd"]
        return out

    def filter_text(self) -> str:
        f = self.flt
        top = f"-C{f['c_max']}" if f["c_max"] < 200 else " and up"
        return f"C{f['c_min']}{top}, at most {f['n_max']} N and {f['o_max']} O, double-bond equivalents at least {f['dbe_per_c']} x C"

    def system(self) -> str:
        base = SYSTEM
        if self.known:
            base = base.replace("The molecule comes from the acetone extract of a carbonaceous meteorite, deposited on "
                                "Cu(111).", "The molecule is deposited on a metal surface.")
        if not self.v3:
            return base
        return base.replace("an unknown flat organic molecule", "an unknown, mostly flat organic molecule") + V3_READING

    def linked_text(self) -> str:
        # run 2 (user, 17 Dec about 16:50): generic chemistry only, no structure-specific hint
        return ("" if not self.linked else
                "\n\nThe molecule need not be one fused ring block: it may also be built from aromatic units joined by "
                "single bonds or by CH2 links, with small side groups. Such molecules lie nearly flat on the copper "
                "surface, and the simulation flattens them the same way. Consider these as well as fused ring systems.")

    def size_text(self) -> str:
        if self.v3:
            f = self.F.outline
            return (f"The molecule's outline in the closest Δf image is about {f['length_A']} Å x {f['width_A']} Å "
                    f"(area about {f['area_A2']} Å², including van der Waals radii). Cover all of it.")
        f = self.info["footprint"]
        return (f"The tunnelling-current outline of the molecule is about {f['length_A']} Å x {f['width_A']} Å "
                f"(area about {f['area_A2']} Å², including van der Waals radii).")

    def formula_text(self) -> str:
        if self.known:
            return (f"The molecule contains only these elements: {', '.join(self.known['elements'])}. "
                    "No formula is given.")
        return (f"Neutral formulas from FT-ICR mass spectrometry of the same extract, filtered to flat-molecule "
                f"candidates ({self.filter_text()}), sorted by carbon count:\n{', '.join(self.flat)}")

    async def seeds(self) -> list[dict]:
        each = "each using only these elements" if self.known else "each formula in the list"
        text = f"""Image 1: Δf at four tip heights (offsets from the closest), high-pass filtered; scale bar 5 Å. \
Image 2: the bond-ridge map of the same molecule (same orientation), alone and with automatic atom picks. \
{self.size_text()}

{self.formula_text()}

Give 5 different starting structures (phenotypes) as SMILES: neutral, closed-shell, flat, {each}, \
each covering the whole outline. Make them real alternatives (ring layout, size, side groups). For each, \
say which ridges and lobes it follows.{self.linked_text()}"""
        out = await self.call(design_agent, [self.img_measured(), self.img_ridge(), text], "g0_design", fixed=True)
        return [dict(smiles=s.smiles, operator="seed", parents=[], reason=s.ridge_features) for s in out.seeds]

    async def compare_one(self, cid: str) -> dict:
        r = self.pop[cid]
        d = self.F.load(r["smiles"])
        c = cmp.compare(self.planes, d["sim"], self.px, self.mask_fine)
        c["diff"] = cmp.diff_closest(self.planes[:, :, -1], d["sim"][:, :, -1], self.px, c["box"])
        im1 = BinaryContent(data=cmp.planes_png(self.planes, d["sim"], self.px, self.offs, c["box"]), media_type="image/png")
        im2 = BinaryContent(data=cmp.ridges_png(c, self.planes[:, :, -1], d["atoms_px"], d["Z"], self.px), media_type="image/png")
        text = f"""Candidate {cid}: {r['smiles']} ({r['formula']}, rings {r['rings']}). \
Score (higher is better) {r['V0']:.4f}; footprint overlap {r['iou']:.2f}.
Image 1: measured (top) and this candidate simulated (bottom) at the scored heights, at its best pose; \
the 3 x 3 grid (columns A-C left to right, rows 1-3 top to bottom) marks regions.
Image 2: left, ridges of the measured (orange) and simulated (cyan) images; middle, candidate atoms on the \
closest measured image; right, measured minus simulated at the closest height (red: measured brighter).
Ridge table per region (missing_A: measured ridge length with no simulated ridge nearby; extra_A: the reverse):
{json.dumps(c['regions'])}
Totals: {json.dumps(c['summary'])}

List the mismatches between the candidate and the measurement, most important first (at most 6). Be concrete: \
for example a straight row of rings where the image shows a zigzag, a ring that is missing, a side group in the \
wrong place."""
        out = await self.call(compare_agent, [im1, im2, text], f"{cid}_compare", extra=dict(candidate=cid))
        r["comparison"] = out.model_dump()
        r["ridge_summary"] = c["summary"]
        return r

    async def review(self, gen: int) -> list[dict]:
        ranked = sorted(self.pop.values(), key=lambda r: -rank_key(r))
        onl = (lambda r: "") if self.known else (lambda r: ("yes" if r["on_list"] else "no") + "\t")
        table = "\n".join(f"{r['id']}\t{r['V0']:.4f}\t{r['iou']:.2f}\t{onl(r)}"
                          f"{r['formula']}\t{r['rings']}\t{r['smiles']}" for r in ranked)
        cur = [r for r in ranked if r["gen"] == gen and "comparison" in r]
        mm = "\n\n".join(f"{r['id']} ({r['V0']:.4f}): {r['comparison']['summary']}\n" +
                         "\n".join(f"  - {m['region']} {m['kind']} (conf {m['confidence']:.1f}): {m['evidence']} -> {m['change']}"
                                   for m in r["comparison"]["mismatches"]) for r in cur)
        best = ranked[0]
        cols = "" if self.known else "formula on list, "
        if self.known:
            ftxt, pref = self.formula_text(), "using only these elements"
        else:
            ftxt, pref = f"Formula list ({self.filter_text()}): {', '.join(self.flat)}", "preferably with its formula in the list"
        text = f"""Generation {gen} is scored. Every candidate so far (ID, score, footprint overlap, {cols}\
formula, ring sizes, SMILES), best first:
{table}

Mismatch reports for generation {gen}:
{mm}

{self.size_text()}
{ftxt}

A candidate whose footprint overlap is below 0.5 cannot become the best (it does not cover the molecule). \
The best so far, {best['id']}, is kept as the elite. Plan the other 4 children of generation {gen + 1}: \
{self.operator_text(best)} Each child must be a new, valid, neutral, flat SMILES, \
{pref}. Do not repeat any SMILES above.{self.linked_text()}"""
        self._last_review = text
        out = await self.call(review_agent, [text], f"g{gen}_review")
        self.log.append(dict(gen=gen, review_notes=out.notes))
        return [c.model_dump() for c in out.children]

    async def retry(self, gen: int, rejects: list[dict]) -> list[dict]:
        lines = "\n".join(f"- {r['operator']} {r['smiles']}: {r['rejected']}" for r in rejects)
        text = (f"{self._last_review}\n\nCode rejected these children before simulation:\n{lines}\n\nWrite one "
                "replacement for each, with the same operator, that meets the rule it broke. Return only the "
                "replacements.")
        out = await self.call(review_agent, [text], f"g{gen}_retry")
        self.log.append(dict(gen=gen, retry_notes=out.notes, n_rejected=len(rejects)))
        return [c.model_dump() for c in out.children][:len(rejects)]

    async def breed(self, kids: list[dict], g_next: int) -> list[str]:
        """Evaluate the review's children; with jumps on, retry rejected jumps or grows once; then the code fill-up."""
        self.sim_rejects = []
        new = self.evaluate(kids[:self.n_pop - 1], g_next)
        if self.jumps and self.sim_rejects and self._last_review and self.cost < self.cost_cap:
            again = await self.retry(g_next - 1, self.sim_rejects)
            new += self.evaluate(again[:self.n_pop - 1 - len(new)], g_next)
        if len(new) < self.n_pop - 1:
            new += self.fill_mutations(self.n_pop - 1 - len(new), g_next, len(new))
        return new

    def operator_text(self, best: dict) -> str:
        if not self.jumps:
            return ("2 targeted edits that fix the strongest mismatches (operator 'edit', one parent), 1 crossover that "
                    "joins the better parts of two candidates (operator 'crossover', two parents), 1 mutation that tries "
                    "something the population has not covered yet (operator 'mutation').")
        nr = len(best["rings"])
        return ("1 targeted edit that fixes the strongest mismatch (operator 'edit', one parent), 1 crossover that joins "
                "the better parts of two candidates (operator 'crossover', two parents), 1 grow (operator 'grow', "
                f"parents ['{best['id']}']) that keeps the core of {best['id']} and adds one or two rings, fused or "
                "linked, where the mismatch reports show missing contrast, and 1 jump (operator 'jump', parents "
                f"['{best['id']}']). A jump is a new ring skeleton, not an edit of any candidate above, with at least "
                f"{nr + 2} rings ({best['id']} has {nr}), laid out to cover the whole outline; make it bold. Code rejects "
                f"a jump with Morgan similarity above {self.sim_limit['jump']} and a grow above {self.sim_limit['grow']} to any candidate above, and a grow that "
                "adds no ring.")

    def check_child(self, ch: dict, smi: str) -> str | None:
        """Reason to reject a jump or grow before simulation, or None."""
        op = ch.get("operator")
        if not self.jumps or op not in self.sim_limit:
            return None
        sim = self.too_similar(smi, self.sim_limit[op])
        if sim is not None:
            return f"{op} too similar (Tanimoto {sim:.2f} > {self.sim_limit[op]})"
        if op == "grow":
            from rdkit import Chem
            par = self.pop.get((ch.get("parents") or [""])[0]) or max(self.pop.values(), key=rank_key)
            mols = [Chem.MolFromSmiles(x) for x in (smi, par["smiles"])]
            if any(m is None for m in mols):
                return None
            nc, npar = (m.GetRingInfo().NumRings() for m in mols)
            if nc <= npar:
                return f"grow adds no ring ({nc} rings, parent {par['id']} has {npar})"
        return None

    def too_similar(self, smi: str, thr: float = 0.6) -> float | None:
        """Highest Morgan Tanimoto of smi to any earlier candidate, if above thr (jumps only). Threshold 0.6, not the
        0.8 first proposed: on the M4 population one added OH gives 0.69 and the earlier edits 0.39 to 0.83, so 0.8
        would have stopped one child in 16."""
        from rdkit import Chem, DataStructs
        from rdkit.Chem import rdFingerprintGenerator
        g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        fp = g.GetFingerprint(mol)
        sims = [DataStructs.TanimotoSimilarity(fp, g.GetFingerprint(Chem.MolFromSmiles(r["smiles"])))
                for r in self.pop.values()]
        m = max(sims, default=0.0)
        return m if m > thr else None

    # ------------------------------------------------------------------ forward pass
    def evaluate(self, kids: list[dict], gen: int) -> list[str]:
        from solve import canonical
        from afm2struct.search import formula
        new, seen = [], {r["smiles"] for r in self.pop.values()}
        for k, ch in enumerate(kids):
            smi = canonical(ch["smiles"])
            if smi is None or smi in seen:
                ch["rejected"] = "invalid" if smi is None else "duplicate"
                self.log.append(dict(gen=gen, rejected=ch))
                continue
            if (why := self.check_child(ch, smi)) is not None:
                ch["rejected"] = why
                self.log.append(dict(gen=gen, rejected=ch))
                self.sim_rejects.append(dict(ch, smiles=smi))
                print(f"  rejected {why}: {smi}", flush=True)
                continue
            t = time.time()
            rec = self.F(smi)
            if rec is None:
                ch["rejected"] = "no 3D structure or score"
                continue
            cid = f"g{gen}c{sum(1 for r in self.pop.values() if r['gen'] == gen) + 1}"   # unique within the generation
            self.pop[cid] = dict(id=cid, gen=gen, smiles=rec["smiles"], formula=rec["formula"], rings=rec["rings"],
                                 on_list=rec["formula"] in self.on_list, V0=rec["V0"]["score"], V4=rec["V4"]["score"],
                                 held_out=rec["V0"]["held_out"], iou=rec["iou"], operator=ch["operator"],
                                 parents=ch["parents"], reason=ch["reason"], seconds=round(time.time() - t, 1))
            seen.add(rec["smiles"]); new.append(cid)
            print(f"  {cid} V0 {rec['V0']['score']:.4f} V4 {rec['V4']['score']:.4f} {rec['formula']} {rec['smiles']}", flush=True)
        return new

    def fill_mutations(self, need: int, gen: int, start: int) -> list[str]:
        from afm2struct.edits import neighbors
        from rdkit import Chem
        best = max(self.pop.values(), key=rank_key)
        seen = {r["smiles"] for r in self.pop.values()}
        # no O-O or N-O bond (user, 17 Dec about 21:50, after the fill-up gave a hydroperoxide g10c4 on M4)
        bad = [Chem.MolFromSmarts(x) for x in ("[#8]~[#8]", "[#7]~[#8]")]
        ok = lambda s: (m := Chem.MolFromSmiles(s)) is not None and not any(m.HasSubstructMatch(b) for b in bad)
        nb = [s for _, s in neighbors(best["smiles"]) if s not in seen and ok(s)]
        random.Random(gen).shuffle(nb)
        kids = [dict(smiles=s, operator="mutation", parents=[best["id"]], reason="code fill: 09 neighbour") for s in nb[:need * 2]]
        out = []
        for ch in kids:
            if len(out) >= need:
                break
            out += self.evaluate([ch], gen)
        return out

    def rescore(self, old_dir: str, g_last: int) -> list[dict]:
        """Evaluator switch on resume (charges off, user 17 Dec about 20:06): score every candidate again with the
        current forward pass so old and new generations are ranked on one scale. The old scores are kept with the
        suffix _<old forward dir>; the best history is rebuilt from the new scores."""
        print(f"evaluator switch: {old_dir} -> {self.F.dir.name}, rescoring {len(self.pop)} candidates", flush=True)
        for cid, r in sorted(self.pop.items(), key=lambda kv: (kv[1]["gen"], kv[0])):
            t = time.time()
            rec = self.F(r["smiles"])
            if rec is None:
                raise RuntimeError(f"rescore failed for {cid} {r['smiles']}")
            r["scores_" + old_dir] = {k: r.get(k) for k in ("V0", "V4", "held_out", "iou")}
            r.update(V0=rec["V0"]["score"], V4=rec["V4"]["score"], held_out=rec["V0"]["held_out"], iou=rec["iou"])
            print(f"  {cid} V0 {r['scores_' + old_dir]['V0']:.4f} -> {r['V0']:.4f} ({time.time() - t:.0f} s)", flush=True)
        self.log.append(dict(gen=g_last, evaluator_switch=dict(old=old_dir, new=self.F.dir.name,
                                                               at=time.strftime("%Y-%m-%d %H:%M"))))
        hist = []
        for g in range(g_last + 1):
            best = max((r for r in self.pop.values() if r["gen"] <= g), key=rank_key)
            hist.append(dict(gen=g, id=best["id"], V0=best["V0"], smiles=best["smiles"], rescored=True))
        self.save(dict(best_history=hist))
        return hist

    def save(self, extra=None):
        json.dump(dict(molecule=self.name, cost_usd=round(self.cost, 4), population=self.pop, log=self.log,
                       model=self.model, cost_cap=self.cost_cap, early_stop=self.early_stop,
                       wall_k=self.wall_k, linked=self.linked, v3=self.v3, formula_filter=self.flt,
                       effort=self.effort, known=bool(self.known),
                       elements=self.known["elements"] if self.known else None,
                       outline=self.F.outline, forward_dir=self.F.dir.name, noq=self.noq, jumps=self.jumps, **(extra or {})),
                  open(self.dir / "run.json", "w"), indent=1, default=str)

    async def run(self, max_gen: int = MAX_GEN):
        t0 = time.time()
        best_hist, stop, g_start = [], "max generations", 0
        f = self.dir / "run.json"
        if f.exists():                                      # resume (17 Dec 16:25, after the ID bug in fill_mutations)
            R = json.load(open(f))
            self.pop, self.log, self.cost = R["population"], R["log"], R["cost_usd"]
            best_hist = R.get("best_history", [])
            g_last = max(r["gen"] for r in self.pop.values())
            if R.get("forward_dir", self.F.dir.name) != self.F.dir.name:
                best_hist = self.rescore(R["forward_dir"], g_last)
            rev = self.dir / "claude" / f"g{g_last}_review.json"
            if rev.exists() and not any(r["gen"] == g_last + 1 for r in self.pop.values()):
                L = json.load(open(rev))
                self.cost += L["usage"]["cost_usd"]
                kids = [c for c in json.loads(L["response"])["children"]]
                self.log.append(dict(gen=g_last, review_notes=json.loads(L["response"])["notes"], resumed=True))
                print(f"resume: generation {g_last + 1} from the saved review", flush=True)
                new = self.evaluate(kids[:self.n_pop - 1], g_last + 1)
                if len(new) < self.n_pop - 1:
                    new += self.fill_mutations(self.n_pop - 1 - len(new), g_last + 1, len(new))
                g_start = g_last + 1
            elif not rev.exists() and not any(r["gen"] == g_last + 1 for r in self.pop.values()):
                # known runs (user, 17 Dec about 18:50: "start the API calls ... complete evaluation of gen0"): generation
                # 0 runs first with max_gen 1 and stops before the review; the continuation starts with that review.
                print(f"resume: review of generation {g_last}", flush=True)
                kids = await self.review(g_last)
                new = await self.breed(kids, g_last + 1)
                g_start = g_last + 1
            else:
                raise RuntimeError("nothing to resume")
        else:
            print("generation 0: design agent", flush=True)
            kids = await self.seeds()
            new = self.evaluate(kids, 0)
            if 0 < len(new) < self.n_pop:
                new += self.fill_mutations(self.n_pop - len(new), 0, len(new))
        for gen in range(g_start, max_gen):
            await asyncio.gather(*(self.compare_one(c) for c in new))
            best = max(self.pop.values(), key=rank_key)
            best_hist.append(dict(gen=gen, id=best["id"], V0=best["V0"], smiles=best["smiles"]))
            self.save(dict(best_history=best_hist, minutes=round((time.time() - t0) / 60, 1)))
            print(f"gen {gen}: best {best['id']} V0 {best['V0']:.4f} cost ${self.cost:.2f}", flush=True)
            if self.early_stop and gen >= 3 and best["V0"] - best_hist[-4]["V0"] < SIGMA_STOP:
                stop = "no gain over 3 generations"; break
            if gen == max_gen - 1:
                break
            if self.cost >= self.cost_cap:
                stop = "cost cap"; break
            kids = await self.review(gen)
            new = await self.breed(kids, gen + 1)
        self.save(dict(best_history=best_hist, stop=stop, minutes=round((time.time() - t0) / 60, 1)))
        return best_hist, stop
