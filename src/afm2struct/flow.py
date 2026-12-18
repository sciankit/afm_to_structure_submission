"""The search loop as a pydantic-graph (experiment 09).

    [start] -> ScoreSeeds -> Propose <-> Evaluate
                               |
                             Finish -> [end]

It runs the same loop as afm2struct.search.run_search, node by node: the budget, beam, rank and veto are
unchanged, and the proposer's agent call is awaited in Propose. The e1 stage checks that both give the same
history for the same proposals.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np
from pydantic_graph import BaseNode, End, GraphBuilder, GraphRunContext

from afm2struct.geom import canonical
from afm2struct.search import Evaluator, Scored


@dataclass
class SearchState:
    hist: list[Scored] = field(default_factory=list)
    n_failed: int = 0
    first_hit: int | None = None
    rnd: int = 0
    props: list[tuple] = field(default_factory=list)


@dataclass
class SearchDeps:
    ev: Evaluator
    proposer: Any                       # has async apropose(beam, tried, n, history) and .name
    seeds: list[str]
    budget: int = 40
    beam_k: int = 4
    per_round: int = 6
    rounds: int = 50
    rank: Callable | None = None
    target: str | None = None
    log: Callable = print


def _key(deps: SearchDeps, r: Scored) -> float:
    v = (deps.rank or (lambda x: x.score))(r)
    r.rank = None if v is None else round(v, 5)
    return -np.inf if v is None else v


def _add(ctx: GraphRunContext[SearchState, SearchDeps], r: Scored | None):
    st, d = ctx.state, ctx.deps
    if r is not None and r not in st.hist:
        st.hist.append(r)
        if d.target and r.smiles == canonical(d.target) and st.first_hit is None:
            st.first_hit = d.ev.n_eval
        d.log(f"  [{d.ev.n_eval:2d}] {r.score:.4f} {r.smiles}  <- {r.edit or 'seed'}")


@dataclass
class ScoreSeeds(BaseNode[SearchState, SearchDeps, dict]):
    async def run(self, ctx: GraphRunContext[SearchState, SearchDeps]) -> Propose:
        for s in ctx.deps.seeds:
            _add(ctx, ctx.deps.ev(s, edit="seed"))
        return Propose()


@dataclass
class Propose(BaseNode[SearchState, SearchDeps, dict]):
    async def run(self, ctx: GraphRunContext[SearchState, SearchDeps]) -> Evaluate | Finish:
        st, d = ctx.state, ctx.deps
        if st.rnd >= d.rounds or d.ev.n_eval >= d.budget:
            return Finish()
        st.rnd += 1
        beam = sorted((r for r in st.hist if _key(d, r) > -np.inf), key=lambda r: -_key(d, r))[:d.beam_k] or \
            sorted(st.hist, key=lambda r: -r.score)[:d.beam_k]
        st.props = await d.proposer.apropose(beam=beam, tried=set(d.ev.cache) | d.ev.failed,
                                             n=min(d.per_round, d.budget - d.ev.n_eval), history=st.hist)
        d.log(f"round {st.rnd}: {len(st.props)} proposals ({d.proposer.name})")
        return Evaluate() if st.props else Finish()


@dataclass
class Evaluate(BaseNode[SearchState, SearchDeps, dict]):
    async def run(self, ctx: GraphRunContext[SearchState, SearchDeps]) -> Propose:
        st, d = ctx.state, ctx.deps
        for parent, edit, smi, reason in st.props:
            if d.ev.n_eval >= d.budget:
                break
            r = d.ev(smi, parent=parent, edit=edit, reason=reason, rnd=st.rnd)
            if r is None:
                d.log(f"  [--] failed to embed {smi}  <- {edit}")
                st.n_failed += 1
            _add(ctx, r)
        return Propose()


@dataclass
class Finish(BaseNode[SearchState, SearchDeps, dict]):
    async def run(self, ctx: GraphRunContext[SearchState, SearchDeps]) -> End[dict]:
        st, d = ctx.state, ctx.deps
        ranked = sorted(st.hist, key=lambda r: -_key(d, r))
        ranked = [r for r in ranked if r.rank is not None] or ranked
        top1 = ranked[0].smiles if ranked else None
        target = canonical(d.target) if d.target else None
        return End(dict(proposer=d.proposer.name, n_eval=d.ev.n_eval, n_failed=st.n_failed, top1=top1, target=target,
                        solved=(top1 == target) if target else None, first_hit=st.first_hit, rounds=st.rnd,
                        history=[asdict(r) for r in st.hist]))


def search_graph():
    g = GraphBuilder(name="search", state_type=SearchState, deps_type=SearchDeps, output_type=dict)
    g.add(g.edge_from(g.start_node).to(ScoreSeeds))
    g.add_reachable(ScoreSeeds)
    return g.build()


SEARCH = search_graph()


async def run_search_graph(deps: SearchDeps) -> dict:
    return await SEARCH.run(state=SearchState(), deps=deps, inputs=ScoreSeeds())
