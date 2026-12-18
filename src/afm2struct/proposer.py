"""Claude proposer: one structured-output call per search round.

Claude sees the formula list, every scored candidate (with per-plane scores), atom-numbered
SMILES of the beam, an enumerated list of single edits with IDs, and its own notes from the
previous round. It returns proposals (edit IDs or free SMILES) with a reason for each.

Backends
  api     Anthropic SDK (ANTHROPIC_API_KEY or `ant auth login`)
  cli     the `claude -p` command line, which runs on a Claude subscription
  fake    offline stand-in that takes the first listed edits (tests the plumbing)
  replay  re-reads saved responses from log_dir (reproduces a past run without calls)
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from pydantic import BaseModel
from rdkit import Chem

from afm2struct.edits import neighbors
from afm2struct.geom import canonical
from afm2struct.search import formula

MODEL = "claude-opus-5-5"

SYSTEM = """You help identify an unknown flat organic molecule from constant-height CO-tip \
non-contact AFM images (frequency shift at 4 tip heights). The molecule comes from a \
meteorite extract; most such molecules are polycyclic aromatics with small substituents.

Each structure you propose is relaxed with a machine-learned force field, imaged with the \
probe-particle simulator, and compared with the measurement. The score is a masked normalized \
cross-correlation of high-pass filtered images after the best rotation, mirror, shift and tip \
height; 1.0 is a perfect match. The simulated tip differs from the real tip, so even the correct \
structure scores below 1. Per-plane scores run from the farthest to the closest plane. Far planes \
show the outline, size and protruding groups. Close planes resolve the bond skeleton and ring \
pattern. Differences in the third decimal can be noise.

How to work:
- Separate three questions: the ring system (core), the substituent types, and their positions.
  Use the scores to decide which question is settled and which is open.
- Do not commit early. Unless the scores already rule them out, give at least one proposal per
  round that tests a different hypothesis from the current best.
- The formula list comes from FT-ICR mass spectrometry of the same sample. The molecule is
  probably one of these formulas, but not certainly.
- Candidates must be neutral, closed-shell, single molecules with rings of 5 to 8 atoms.
- Prefer edit IDs from the lists. Give a free SMILES only for a change the lists do not contain,
  for example two edits at once. Never propose a structure that is already scored.
- Return exactly the number of proposals asked for. Keep each reason to one sentence."""

SCHEMA = {
    "type": "object",
    "properties": {
        "notes": {"type": "string",
                  "description": "Current hypotheses and what the scores rule out, 2-4 sentences."},
        "proposals": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "edit_id": {"type": "string", "description": "An ID such as E12, or empty."},
                "smiles": {"type": "string", "description": "Free SMILES if edit_id is empty, else empty."},
                "reason": {"type": "string"},
            },
            "required": ["edit_id", "smiles", "reason"],
            "additionalProperties": False}},
    },
    "required": ["notes", "proposals"],
    "additionalProperties": False,
}


class Proposal(BaseModel):
    edit_id: str = ""
    smiles: str = ""
    reason: str = ""


class RoundOut(BaseModel):
    notes: str = ""
    proposals: list[Proposal] = []


def mapped_smiles(smiles: str) -> str:
    """SMILES with atom map numbers = atom index + 1, in the atom order edits refer to."""
    m = Chem.MolFromSmiles(smiles)
    for a in m.GetAtoms():
        a.SetAtomMapNum(a.GetIdx() + 1)
    return Chem.MolToSmiles(m, canonical=False)


def find_cli() -> str | None:
    p = os.environ.get("CLAUDE_CLI") or shutil.which("claude")
    if p:
        return p
    hits = sorted(glob.glob(os.path.expanduser(
        "~/.vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude")))
    return hits[-1] if hits else None


class ClaudeProposer:
    name = "claude"

    def __init__(self, backend="api", formulas=None, log_dir=None, model=MODEL, effort="high",
                 parents=3, max_edits=60):
        self.backend, self.model, self.effort = backend, model, effort
        self.formulas = list(formulas or [])
        self.parents, self.max_edits = parents, max_edits
        self.log_dir = Path(log_dir) if log_dir else None
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        self.round = 0
        self.notes = ""
        self.usage = []
        self.name = f"claude-{backend}"

    # ---------- prompt ----------
    def build(self, beam, tried, n, history):
        fset = set(self.formulas)
        lines = []
        if self.formulas:
            lines += ["Formulas detected by mass spectrometry: " + ", ".join(self.formulas), ""]
        lines += ["Scored so far (best first). score | per-plane far->close | formula | SMILES | made by"]
        for r in sorted(history, key=lambda r: -r.score):
            f = formula(r.smiles)
            lines.append(f"{r.score:.4f} | {' '.join(f'{x:.3f}' for x in r.per_plane)} | {f}"
                         f"{'' if not fset or f in fset else ' (not in list)'} | {r.smiles} | {r.edit or 'seed'}")
        if self.notes:
            lines += ["", "Your notes from the last round: " + self.notes]
        idmap, k = {}, 0
        for b in beam[:self.parents]:
            edits = [(d, s) for d, s in neighbors(b.smiles) if s not in tried]
            if fset:
                edits = [(d, s) for d, s in edits if formula(s) in fset]
            lines += ["", f"Parent {b.smiles} (score {b.score:.4f})",
                      f"  atom-numbered: {mapped_smiles(b.smiles)}  (edit atom index = map number - 1)",
                      f"  {len(edits)} untried edits" + (" with a listed formula" if fset else "")
                      + (f", first {self.max_edits} shown" if len(edits) > self.max_edits else "") + ":"]
            for d, s in edits[:self.max_edits]:
                k += 1
                idmap[f"E{k}"] = (b.smiles, d, s)
                lines.append(f"  E{k}: {d} -> {s} ({formula(s)})")
        lines += ["", f"Give {n} proposals for the next round of simulations."]
        return "\n".join(lines), idmap

    # ---------- backends ----------
    def _api(self, prompt):
        import anthropic
        client = anthropic.Anthropic()
        with client.beta.messages.stream(
            model=self.model, max_tokens=32000, system=SYSTEM,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": SCHEMA}},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            msg = stream.get_final_message()
        if msg.stop_reason == "refusal":
            raise RuntimeError(f"refused: {msg.stop_details}")
        if msg.stop_reason == "max_tokens":
            raise RuntimeError("hit max_tokens")
        text = next(b.text for b in msg.content if b.type == "text")
        u = msg.usage
        return text, dict(model=msg.model, input=u.input_tokens, output=u.output_tokens)

    def _cli(self, prompt):
        cli = find_cli()
        if not cli:
            raise RuntimeError("claude CLI not found; set CLAUDE_CLI")
        cmd = [cli, "-p", "--output-format", "json", "--json-schema", json.dumps(SCHEMA),
               "--system-prompt", SYSTEM, "--tools", "", "--model", "opus", "--effort", self.effort,
               "--no-session-persistence", "--strict-mcp-config"]
        cwd = self.log_dir or Path.cwd()
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=900, cwd=cwd)
        if p.returncode != 0:
            raise RuntimeError(f"claude CLI failed: {p.stderr[-500:]}")
        d = json.loads(p.stdout)
        out = d.get("structured_output")
        text = json.dumps(out) if out is not None else d.get("result", "")
        return text, dict(model="cli:opus", cost_usd=d.get("total_cost_usd"), turns=d.get("num_turns"))

    def _fake(self, idmap, n):
        ids = list(idmap)[:n]
        return json.dumps(dict(notes="fake backend", proposals=[
            dict(edit_id=i, smiles="", reason="first listed edit") for i in ids])), {}

    def _replay(self):
        d = json.load(open(self.log_dir / f"round_{self.round:02d}.json"))
        return d["response"], d.get("usage", {})

    # ---------- main ----------
    def propose(self, beam, tried, n, history=(), **_):
        self.round += 1
        prompt, idmap = self.build(beam, tried, n, history)
        t = time.time()
        if self.backend == "api":
            text, usage = self._api(prompt)
        elif self.backend == "cli":
            text, usage = self._cli(prompt)
        elif self.backend == "fake":
            text, usage = self._fake(idmap, n)
        elif self.backend == "replay":
            text, usage = self._replay()
        else:
            raise ValueError(self.backend)
        usage["seconds"] = round(time.time() - t, 1)
        self.usage.append(usage)
        out = RoundOut.model_validate_json(text)
        self.notes = out.notes
        if self.log_dir and self.backend != "replay":
            json.dump(dict(round=self.round, prompt=prompt, response=text, usage=usage),
                      open(self.log_dir / f"round_{self.round:02d}.json", "w"), indent=1)
        props, seen = [], set()
        for p in out.proposals:
            if p.edit_id in idmap:
                parent, desc, smi = idmap[p.edit_id]
            elif p.smiles:
                smi, parent, desc = canonical(p.smiles), beam[0].smiles, "free SMILES"
            else:
                continue
            if smi and smi not in tried and smi not in seen:
                seen.add(smi)
                props.append((parent, f"{p.edit_id or 'free'}: {desc}", smi, p.reason))
        return props[:n]
