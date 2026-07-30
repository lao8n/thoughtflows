"""Grounders — fetch new, externally-verifiable material via a tool, scoped
by one existing structured item.

Input shape:  one existing structured item (e.g. a decision-graph Variable,
              already flagged high-leverage by a Synthesizer) as SCOPE, plus
              live tool access (WebSearch).
Output shape: one new, richer structured artifact — NOT a revision of the
              input item, and not built from the existing corpus, but from
              freshly fetched external data, with each individual fact
              tagged by its own source/verification level.

This is the only block category that uses tools at all; every other block
in this library runs with `tools=[]` (pure latent knowledge). That's the
real distinguishing property — shape alone (many-raw-in one-structured-out)
looks similar to a Synthesizer, but the RAW material here is live-fetched,
not the topic's own mined corpus, and the reliability model is different:
per-fact external verification instead of per-claim citation to another
object in the same corpus.

Should self-select whether to run at all: forcing this onto a variable with
no genuine quantifiable proxy produces numbers that only look sourced. See
groundtrend.py for the concrete instance (ported from
submission/run_gatetracker.py's method), gated on Variable.leverage=="high".
"""
from __future__ import annotations

from typing import Type, TypeVar

from pydantic import BaseModel

from ..llm import LLM

T = TypeVar("T", bound=BaseModel)


def ground_once(
    llm: LLM, *, system: str, user: str, schema: Type[T],
    max_turns: int = 20, call_timeout: int = 900, max_buffer_size: int = 32 * 1024 * 1024,
) -> tuple[T, float | None]:
    """One WebSearch-enabled call: a variable as scope + live search -> a new,
    richer, source-tagged artifact. Higher max_turns/call_timeout/buffer than
    the other blocks' defaults — a single web-search result can be large, and
    search-heavy calls take longer than pure-reasoning ones (mirrors
    submission/run_gatetracker.py's call shape)."""
    result = llm.parse(
        system=system, user=user, schema=schema, tools=["WebSearch"],
        max_turns=max_turns, call_timeout=call_timeout, max_buffer_size=max_buffer_size,
    )
    return result, llm.last_cost_usd
