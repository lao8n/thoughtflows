"""Synthesizers — many raw items of one type -> fewer structured items of a
different type.

Input shape:  many primitive items (e.g. notes + analogies + events) for ONE
              topic, formatted into a single prompt.
Output shape: a smaller, differently-shaped set of structured items (e.g.
              variables + edges + forecast signals) — new structure, not a
              revision of anything that existed before.

One-shot, not iterative — the loop-until-saturation machinery lives in
generators.py, not here. This backs decisiongraph.py's synthesize().
"""
from __future__ import annotations

from typing import Type, TypeVar

from pydantic import BaseModel

from ..llm import LLM

T = TypeVar("T", bound=BaseModel)


def synthesize_once(llm: LLM, *, system: str, user: str, schema: Type[T]) -> tuple[T, float | None]:
    """One deep-model call: raw context -> validated structured output."""
    result = llm.parse(system=system, user=user, schema=schema)
    return result, llm.last_cost_usd
