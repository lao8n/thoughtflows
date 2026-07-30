"""Rankers / Prioritisers — order, select, or commit across MANY existing
structured items, without minting new primitive content.

Input shape:  many existing structured items (e.g. all of one topic's
              Variables, already synthesized).
Output shape: an ordering, a top pick, or a committed narrative ACROSS them
              (e.g. "which constraint currently binds the outcome, and how
              does that migrate over time") — never a new Note/Variable/
              Event.

A Ranker should self-select whether to run: one built for gating-shaped
structure (e.g. Liebig's law of the minimum) shouldn't be forced onto a
topic whose graph is mostly non-gating relationships (correlates-heavy) —
that's a signal to skip it, not a bug to route around.

Nothing concrete lives here yet — no ranker has been built for bayesian.
This module exists to name the shape so the first one (a Liebig-style
dominance pass, ported from submission/run_dominance.py's method) has a
home when it's built — deferred until there's a second, differently-shaped
topic to test the self-selection judgment against.
"""
from __future__ import annotations

from typing import Type, TypeVar

from pydantic import BaseModel

from ..llm import LLM

T = TypeVar("T", bound=BaseModel)


def rank_once(llm: LLM, *, system: str, user: str, schema: Type[T]) -> tuple[T, float | None]:
    """One deep-model call: many structured items -> an ordering/commitment across them."""
    result = llm.parse(system=system, user=user, schema=schema)
    return result, llm.last_cost_usd
