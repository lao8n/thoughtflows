"""Mappers — revise ONE existing structured item given new information.

Input shape:  one existing structured item (e.g. a Variable) + new context
              (e.g. one event) relevant to it.
Output shape: one revised item of the SAME type — same object, updated,
              not new content and not a pointer/classification.

Distinct from a Matcher (which decides WHICH item, if any, is relevant) and
from a Synthesizer (which builds structure from many raw items at once) — a
Mapper always already knows which single item it's revising. This backs
update.py's regenerate_variable().
"""
from __future__ import annotations

from typing import Type, TypeVar

from pydantic import BaseModel

from ..llm import LLM

T = TypeVar("T", bound=BaseModel)


def revise_once(llm: LLM, *, system: str, user: str, schema: Type[T]) -> tuple[T, float | None]:
    """One deep-model call: existing item + new info -> revised item."""
    result = llm.parse(system=system, user=user, schema=schema)
    return result, llm.last_cost_usd
