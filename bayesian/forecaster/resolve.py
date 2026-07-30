"""Resolution checking for ONE forecast signal — did `resolution_criteria`
actually happen yet, and if so, which way?

This is the other half of the calibration log (Roadmap item 1):
`history.py`'s `signal_snapshot` entries already capture what we believed
and when; this captures what ACTUALLY happened, so a Brier score is
possible. Reuses the Grounder shape (`ground_once`) — one existing
structured item (a ForecastSignal) as scope, plus live WebSearch, produces
a new artifact (a resolution verdict) that isn't a revision of the input
and isn't drawn from the topic's own mined corpus.

Deliberately conservative: if the deadline hasn't passed and no clear
public confirmation exists, `resolved=False` — a signal should stay open
rather than be forced to a premature call. `outcome` is only meaningful
when `resolved=True`.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from .blocks.grounders import ground_once
from .llm import LLM


class ResolutionVerdict(BaseModel):
    resolved: bool = Field(description="True only if resolution_criteria's deadline has passed AND there is "
                                       "a clear, checkable public answer. False if the deadline hasn't "
                                       "arrived yet, or the answer is genuinely ambiguous/unconfirmed.")
    outcome: bool = Field(description="Did the YES side of resolution_criteria happen? Ignore if resolved=False "
                                      "— still fill in your best guess, but it will not be used.")
    evidence: str = Field(description="The concrete, dated, sourced fact that resolves this — or, if "
                                      "resolved=False, what's still missing/unconfirmed.")
    as_of: str = Field(description="Date of the evidence checked, e.g. '2026-07-29'.")


SYSTEM = """You are checking whether ONE specific forecasting question has actually resolved yet — not
re-forecasting it. You have WebSearch. Use it to find the concrete, dated, real-world fact that answers
resolution_criteria, if one exists.

Be conservative: resolved=True ONLY if the deadline in resolution_criteria has passed AND you found a
clear, checkable public answer. If the deadline hasn't arrived, or the situation is genuinely ambiguous,
or you cannot confirm via search, set resolved=False — do not force a premature call. Cite the concrete
source/date in `evidence`."""


def check_resolution(topic: str, signal: dict, model: str | None = None) -> tuple[ResolutionVerdict, float | None]:
    """One WebSearch-enabled call: a ForecastSignal's own question + resolution
    criteria -> a verdict on whether (and how) it has resolved."""
    user = (
        f"TOPIC: {topic}\n\n"
        f"QUESTION ({signal['id']}): {signal['binary_question']}\n"
        f"RESOLUTION CRITERIA: {signal['resolution_criteria']}\n\n"
        "Has this resolved yet? Check via WebSearch for the concrete dated fact."
    )
    llm = LLM(model)
    return ground_once(llm, system=SYSTEM, user=user, schema=ResolutionVerdict)
