"""Generators — iterate-to-saturation mining of NEW primitive content.

Input shape:  the current state of a growing set, as display strings, plus
              an optional "gap" to target this round.
Output shape: zero-or-more NEW items of a stable type, appended to that set.

Not a single call: iterates rounds, stopping on a dry round, a size cap, or a
saturation judge's verdict — and re-targets the next round at whatever gap
the judge names. This loop is what backs explore.py's notes / analogies /
events phases; the loop itself doesn't know or care what type of item it's
mining, or where it's stored — that's supplied via `propose` / `accept` /
`list_existing`.
"""
from __future__ import annotations

from typing import Callable, Protocol

from pydantic import BaseModel, Field

from ..llm import LLM


class Candidate(Protocol):
    is_novel: bool
    is_material: bool


class Saturation(BaseModel):
    saturated: bool = Field(description="True if further mining would mostly yield restatements / marginal sub-cases.")
    reason: str = Field(description="One line of justification.")
    major_gap: str = Field(description="If NOT saturated: the single most important under-covered area to mine next. Empty string if saturated.")


SATURATION_SYSTEM = """You judge whether a topic's idea-space is SATURATED for forecasting purposes.

Saturated means the space of *materially-distinct* considerations is covered — so further rounds would mostly produce rephrasings. Concretely, do NOT declare saturation while ANY of these holds:
- one SIDE of the central question is materially under-represented relative to the other;
- a major lens, actor, or mechanism is missing;
- a significant tail / discontinuity scenario is absent;
- the analysis has only argued the salient / consensus framing.

When not saturated, name the single biggest gap so the next round can target it.

Balance breadth against bloat: don't chase encyclopedic coverage of minor angles — but don't stop short of both-sides coverage just to be lean."""


def judge_saturation(llm_deep: LLM, topic: str, items_label: str, items: list[str]) -> Saturation:
    listing = "\n".join(f"  - {x}" for x in items)
    user = (
        f"FOCAL TOPIC: {topic}\n\n"
        f"{items_label} so far ({len(items)}):\n{listing}\n\n"
        "Is this space saturated for forecasting purposes? If not, name the single biggest gap."
    )
    return llm_deep.parse(system=SATURATION_SYSTEM, user=user, schema=Saturation)


def run_to_saturation(
    *, llm_deep: LLM, topic: str, label: str, items_label: str,
    propose: Callable[[str | None], list[Candidate]],
    accept: Callable[[Candidate, int], bool],
    list_existing: Callable[[], list[str]],
    max_rounds: int, max_items: int, min_rounds: int = 3,
    on_round_end: Callable[[], None] | None = None,
) -> None:
    """Generic saturation loop. `propose(gap)` calls the mining model and
    returns candidates for this round; `accept(candidate, round)` adds one to
    the caller's store and returns whether it was actually new (vs a
    duplicate); `list_existing()` returns the current set for display and
    for the saturation judge. `on_round_end`, if given, runs once per round
    regardless of how many were added — the hook for persistence."""
    print(label)
    gap: str | None = None
    for rnd in range(1, max_rounds + 1):
        candidates = propose(gap)
        added = 0
        for c in candidates:
            if c.is_novel and c.is_material and accept(c, rnd):
                added += 1
        if on_round_end:
            on_round_end()
        total = len(list_existing())
        print(f"  round {rnd:>2}: +{added:>2} new  (proposed {len(candidates)})  total {total:>3}")
        if total >= max_items:
            print(f"  stop — cap ({max_items})")
            return
        if added == 0:
            print("  stop — dry round")
            return
        if rnd >= min_rounds:
            sat = judge_saturation(llm_deep, topic, items_label, list_existing())
            if sat.saturated:
                print(f"  stop — saturated: {sat.reason}")
                return
            gap = sat.major_gap or None
            if gap:
                print(f"    -> next round targets gap: {gap}")
