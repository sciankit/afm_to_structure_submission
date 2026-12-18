"""Claude agents for experiment 09, built with Pydantic AI.

Two agents, each with a typed output that the Claude API enforces as a JSON schema (NativeOutput):
  seed_agent      Δf images + size note + formula list -> SeedSet (3 starting structures)
  proposer_agent  table of scored candidates + edit lists -> RoundOut (proposals for one search round)

The search loop and the pipeline that call them are pydantic-graph graphs (afm2struct.flow, scripts/solve.py).
Scoring, the beam, the budget and the veto stay deterministic code; Claude only proposes.

Backends
  api     AnthropicModel (claude-opus-5-5): adaptive thinking, explicit effort, server-side refusal fallback
  fake    FunctionModel that returns a given JSON text (offline plumbing test, no spend)
  replay  FunctionModel that returns a saved response (reproduces a past run without calls)
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")          # no daily outbound version check

from pydantic import BaseModel, Field  # noqa: E402
from pydantic_ai import Agent, BinaryContent, CachePoint, ModelResponse, NativeOutput, TextPart  # noqa: E402,F401
from pydantic_ai.exceptions import (ModelConnectionError, ModelRateLimitError, ModelRequestTimeout,  # noqa: E402
                                    ModelServerError, ModelUnavailableError)
from pydantic_ai.models.function import AgentInfo, FunctionModel  # noqa: E402

MODEL = "claude-opus-5-5"
PRICE = dict(input=4.0, output=20.0, cache_read=0.20, cache_write=5.0)   # USD per MTok, Opus 5.5
# transient API failures (connection, timeout, overload, rate limit, 5xx): retried with these waits, in seconds
TRANSIENT = (ModelConnectionError, ModelRequestTimeout, ModelUnavailableError, ModelRateLimitError, ModelServerError)
RETRY_WAITS = (10, 30, 60, 120, 240)


class Seed(BaseModel):
    smiles: str
    formula: str
    reason: str


class SeedSet(BaseModel):
    notes: str = Field(description="What the images show: size, ring count and layout, protrusions. 2-5 sentences.")
    seeds: list[Seed]


class Proposal(BaseModel):
    edit_id: str = Field(description="An ID such as E12, or empty.")
    smiles: str = Field(description="Free SMILES if edit_id is empty, else empty.")
    reason: str


class RoundOut(BaseModel):
    notes: str = Field(description="Current hypotheses and what the scores rule out, 2-4 sentences.")
    proposals: list[Proposal]


# instructions are given per run: the seed prompt is fixed, the proposer prompt carries the molecule's σ and λ
seed_agent = Agent(name="seed_agent", output_type=NativeOutput(SeedSet), retries=1)
proposer_agent = Agent(name="proposer_agent", output_type=NativeOutput(RoundOut), retries=1)


def api_model():
    from pydantic_ai.models.anthropic import AnthropicModel
    return AnthropicModel(MODEL)


def api_settings(effort: str = "high"):
    from pydantic_ai.models.anthropic import AnthropicModelSettings
    return AnthropicModelSettings(
        max_tokens=32000, anthropic_effort=effort, anthropic_thinking={"type": "adaptive"},
        anthropic_betas=["server-side-fallback-2026-07-01"], extra_body={"fallbacks": "default"})


def canned(text: str) -> FunctionModel:
    def f(messages, info: AgentInfo):
        return ModelResponse(parts=[TextPart(text)])
    return FunctionModel(f, model_name="canned")


def cost_usd(u) -> float:
    """Pydantic AI's input_tokens include cache reads and writes; price each part at its own rate."""
    plain = u.input_tokens - u.cache_read_tokens - u.cache_write_tokens
    return (plain * PRICE["input"] + u.output_tokens * PRICE["output"] + u.cache_read_tokens * PRICE["cache_read"]
            + u.cache_write_tokens * PRICE["cache_write"]) / 1e6


async def run_agent(agent: Agent, content: list, *, instructions: str, backend: str, effort: str = "high",
                    response: str | None = None, log_file: Path | None = None, extra_log: dict | None = None):
    """One agent run. Returns (typed output, usage dict, response JSON text). Logs prompt, response and usage."""
    if backend == "api":
        model, settings = api_model(), api_settings(effort)
    elif backend in ("fake", "replay"):
        if response is None:
            raise ValueError(f"{backend} backend needs a response text")
        model, settings = canned(response), None
    else:
        raise ValueError(backend)
    t = time.time()
    retries = []
    for attempt in range(len(RETRY_WAITS) + 1):
        try:
            r = await agent.run(content, model=model, instructions=instructions, model_settings=settings)
            break
        except TRANSIENT as e:
            if attempt == len(RETRY_WAITS):
                raise
            retries.append(f"{type(e).__name__}: {e}"[:200])
            print(f"{agent.name}: transient error, retry {attempt + 1} in {RETRY_WAITS[attempt]} s ({retries[-1]})",
                  flush=True)
            await asyncio.sleep(RETRY_WAITS[attempt])
    u, resp = r.usage, r.response
    usage = dict(model=resp.model_name, input=u.input_tokens, output=u.output_tokens, cache_read=u.cache_read_tokens,
                 cache_write=u.cache_write_tokens, requests=u.requests,
                 cost_usd=round(cost_usd(u), 5) if backend == "api" else 0.0,
                 seconds=round(time.time() - t, 1), finish_reason=resp.finish_reason,
                 provider_details=resp.provider_details, raw=dict(u.details or {}), retries=retries)
    text = r.output.model_dump_json()
    if log_file is not None and backend != "replay":
        log_file.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(agent=agent.name, **(extra_log or {}), system=instructions,
                       prompt=[c for c in content if isinstance(c, str)],
                       n_images=sum(isinstance(c, BinaryContent) for c in content), response=text, usage=usage),
                  open(log_file, "w"), indent=1, default=str)
    return r.output, usage, text
