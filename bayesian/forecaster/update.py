"""Append ONE new event to an existing run and update only what it touches.

This is the mechanism the whole pipeline exists to support: a topic's beliefs
should move as real news comes in, without re-running the full explore +
decision-graph synthesis. Two calls, both scoped:

  1. classify  — which existing variable (if any) is this event relevant to,
                  and which way does it push it?
  2. regenerate — for JUST that variable: revised current_reading, trajectory,
                  reading_rationale, disconfirming_threshold, and any forecast
                  signal probabilities that measure it.

If the event isn't relevant to any existing variable, it's still recorded
(for the corpus / audit trail) but nothing in the decision graph changes —
that itself is a meaningful, cheap signal ("we don't think this moves
anything we're tracking").
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .blocks.mappers import revise_once
from .blocks.matchers import format_pool, match_one
from .llm import LLM
from .store import format_topic


class EventClassification(BaseModel):
    relevant: bool = Field(description="True if this event is materially relevant to at least one existing variable.")
    variable_id: str = Field(description="The single most relevant Variable id, or '' if relevant is False.")
    direction: str = Field(description="Short phrase: which way this pushes that variable's reading. '' if not relevant.")
    rationale: str = Field(description="One line explaining the classification.")


CLASSIFY_SYSTEM = """You decide whether a new dated event is materially relevant to any variable in an
existing decision graph for a topic, and if so, which ONE variable it most directly bears on and which
way it pushes that variable's reading.

Be conservative: if the event is incidental, already implied by existing evidence, or doesn't actually
move any tracked variable, say relevant=False. Do not force a match."""


def classify_event(topic: str, event_headline: str, event_detail: str,
                   variables: list[dict], model: str | None = None) -> tuple[EventClassification, float | None]:
    # `variables` is the pool a matcher searches — today, one topic's own
    # variables. A cross-topic version widens this same pool to every
    # topic's variables (each dict carrying a 'topic' key); format_pool
    # already handles that case, nothing here would need to change.
    listing = format_pool(variables, fields=["state_space", "current_reading"])
    user = (
        f"TOPIC: {topic}\n\n"
        f"EXISTING VARIABLES:\n{listing}\n\n"
        f"NEW EVENT: {event_headline}\n{event_detail}\n\n"
        "Which variable (if any) is this event most relevant to, and which way does it push it?"
    )
    llm = LLM(model)
    return match_one(llm, system=CLASSIFY_SYSTEM, user=user, schema=EventClassification)


class UpdatedForecastSignal(BaseModel):
    id: str = Field(description="Existing ForecastSignal id being revised.")
    base_rate_probability: float = Field(
        description="The reference-class probability. Usually UNCHANGED from before — a single event "
                    "rarely moves the outside-view base rate itself; if it does, that's a strong claim, "
                    "justify it explicitly.")
    adjustment_rationale: str = Field(
        description="The updated case-specific adjustment, now accounting for the new event — cite its "
                    "#E id alongside whatever prior adjustment factors still apply.")
    probability: float = Field(description="0.0-1.0, rounded to 0.1 — the REVISED probability, explicable "
                                           "as base_rate_probability adjusted by adjustment_rationale.")
    theory_basis: str = Field(description="Updated rationale citing the new event id, plus prior basis if still relevant.")
    confidence: Literal["low", "medium", "high"] = Field(
        description="Re-assessed confidence given the new event — a single event can raise confidence "
                    "(corroborates existing grounding) or lower it (introduces new disagreement).")


class VariableUpdateResult(BaseModel):
    current_reading: str
    trajectory: str
    reading_rationale: str
    disconfirming_threshold: str
    updated_signals: list[UpdatedForecastSignal] = Field(
        description="Only forecast signals that measure this variable AND whose probability should actually "
                    "change given the new event. Empty list if none change — a new event does not have to "
                    "move probabilities just because it happened.")


REGEN_SYSTEM = """A new dated event has occurred that is relevant to ONE variable in an existing decision
graph. Revise ONLY that variable's current_reading, trajectory, reading_rationale, and
disconfirming_threshold in light of the new event — read it against the variable's existing grounding
(notes, analogies, prior events), not in isolation.

reading_rationale must still name which theory it favors and why, updated if the new event shifts that.
disconfirming_threshold must still be a concrete falsification criterion, not a restatement of the old one
unless it genuinely still holds.

Then look at each forecast signal that measures this variable: does the new event actually move its
probability? If not, leave it out of updated_signals — do not perturb probabilities just because an event
occurred. If yes: state whether base_rate_probability itself changes (rare — usually it doesn't, a single
event moves the case-specific adjustment, not the reference class), give the updated adjustment_rationale
citing the new event, the revised probability (explicable as the base rate adjusted), updated theory_basis,
and a re-assessed confidence."""


def regenerate_variable(
    topic: str, variable: dict, event_headline: str, event_detail: str, event_id: int,
    data: dict, related_signals: list[dict], model: str | None = None,
) -> tuple[VariableUpdateResult, float | None]:
    graph_text = format_topic(data)
    signals_text = "\n".join(
        f"- {s['id']}: {s['binary_question']} (current P={s['probability']:g}, "
        f"base_rate={s.get('base_rate_probability', 'n/a')}, confidence={s.get('confidence', 'n/a')})"
        for s in related_signals
    )
    user = (
        f"TOPIC: {topic}\n\n"
        f"VARIABLE BEING UPDATED: {variable['id']} · {variable['name']}\n"
        f"  state_space: {' | '.join(variable['state_space'])}\n"
        f"  current_reading: {variable['current_reading']}\n"
        f"  trajectory: {variable['trajectory']}\n"
        f"  reading_rationale: {variable['reading_rationale']}\n"
        f"  disconfirming_threshold: {variable['disconfirming_threshold']}\n\n"
        f"NEW EVENT (#E{event_id}): {event_headline}\n{event_detail}\n\n"
        f"FORECAST SIGNALS THAT MEASURE THIS VARIABLE:\n{signals_text or '(none)'}\n\n"
        f"FULL GROUNDING (notes / analogies / events) for context:\n{graph_text}\n\n"
        "Revise this one variable per the instructions."
    )
    llm = LLM(model)
    return revise_once(llm, system=REGEN_SYSTEM, user=user, schema=VariableUpdateResult)
