"""Baseline ablation (Roadmap item 4) — the honest answer to "why not just
ask an LLM for a number?" For each `ForecastSignal`, ask a single naive
prompt with NO pipeline context at all — no notes, no analogies, no
events, no grounding, no base-rate/adjustment discipline, just the bare
question — and log it alongside the pipeline's own logged probability for
the same signal. Once both resolve, `history.compute_baseline_brier()`
grades the naive number against the exact same outcomes
`compute_brier()` grades the pipeline against, so "the structured
pipeline's Brier score was X vs. Y for a single-prompt baseline" becomes
a real, computed claim instead of an assertion that structure helps.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from .llm import LLM

NAIVE_SYSTEM = """You are answering a single forecasting question directly, from your own general knowledge alone. Give your best probability estimate. Do not ask for more information, and do not hedge with "it depends" — commit to a number."""


class NaiveForecast(BaseModel):
    probability: float = Field(description="0.0-1.0, your best single-shot estimate.")
    rationale: str = Field(description="Brief — one or two sentences, whatever reasoning you actually used.")


def naive_forecast(binary_question: str, model: str | None = None) -> tuple[NaiveForecast, float | None]:
    """One bare call: a question, no context, no schema beyond a probability
    and a short rationale. Deliberately the cheapest, least-structured thing
    this project can do with a model, so it's a genuine lower bound to beat."""
    llm = LLM(model)
    result = llm.parse(system=NAIVE_SYSTEM, user=binary_question, schema=NaiveForecast)
    return result, llm.last_cost_usd
