"""Real-market matching — QUESTION-FIRST, not signal-first.

Originally built the other way around: generate our own ForecastSignals
independently, then search for a real market that happens to match our
wording. That's a coincidence-dependent design — our questions are usually
worded more precisely than what's actually tradeable, so most runs found
nothing, not because there was no real edge, but because nothing forced
the two questions to line up in the first place.

Redesigned: start from a REAL market's exact question, route it to the
relevant variable in our decision graph (a Matcher — same primitive as
classify_event, just an externally-fetched pool instead of another
topic's variables), then DERIVE a fresh probability for that exact
question using our existing grounding (a Synthesizer-shaped call, scoped
to one variable + one externally-given question instead of the whole
topic) — all before ever looking at the market's own price. Only after
deriving independently do we compare. This guarantees an apples-to-apples
comparison whenever a relevant variable exists, instead of hoping for
lucky wording overlap.

Three steps, deliberately kept separate:
  1. fetch_manifold_markets — PLAIN CODE, no model call. Manifold's
     /v0/search-markets is public, unauthenticated, and returns each
     market's own current `probability`. No credentials, no money at risk
     (most markets are MANA/play-money; `token` distinguishes MANA from
     CASH). Filters out resolved/past-deadline markets deterministically.
  2. route_markets_to_variables — a Matcher: for each fetched market, does
     it correspond to one of our variables? (Not one of our ForecastSignals
     — variables are the stable grounding; signals are just one particular
     wording of a question about them.)
  3. derive_signal_for_market — for each routed (market, variable) pair, a
     fresh probability for the market's EXACT wording, reasoning in the
     same base-rate -> adjustment -> confidence order as decisiongraph.py,
     grounded in the variable's own notes/analogies/events. The market's
     own probability is NEVER passed into this call — see ARCHITECTURE.md
     "Market comparison" for why that's a hard rule, not a preference.

The comparison in run_market_match.py remains read-only — no trade placed.
"""
from __future__ import annotations

import time
from typing import Literal

import requests
from pydantic import BaseModel, Field

from .blocks.mappers import revise_once
from .blocks.matchers import match_one
from .llm import LLM
from .store import format_topic

MANIFOLD_BASE = "https://api.manifold.markets"


def fetch_manifold_markets(term: str, limit: int = 20, real_money_only: bool = False) -> list[dict]:
    """Plain API call, no LLM involved. Returns LiteMarket dicts, remapped to
    a plain {id, name, ...} shape (name <- question).

    Deliberately filters out already-resolved and already-closed markets
    HERE, in code, before the Matcher ever sees them — a market whose
    deadline has passed is near-certain to resolve on that account alone,
    which reads as a huge "edge" against our still-open question but isn't
    one; this is exactly the kind of check that should be deterministic,
    not left to the model's date reasoning (which can flag the mismatch in
    its own rationale and still call the match "close" anyway)."""
    resp = requests.get(
        f"{MANIFOLD_BASE}/v0/search-markets",
        params={"term": term, "limit": limit},
        timeout=15,
    )
    resp.raise_for_status()
    markets = resp.json()
    if real_money_only:
        markets = [m for m in markets if m.get("token") == "CASH"]
    now_ms = time.time() * 1000
    markets = [
        m for m in markets
        if not m.get("isResolved")
        and (m.get("closeTime") is None or m["closeTime"] > now_ms)
    ]
    return [
        {
            "id": m["id"],
            "name": m.get("question", ""),
            "probability": m.get("probability"),
            "url": m.get("url", ""),
            "closeTime": m.get("closeTime"),
            "token": m.get("token", "MANA"),
        }
        for m in markets
    ]


class MarketRouting(BaseModel):
    market_id: str = Field(description="The real market's id.")
    relevant: bool = Field(description="True if this market's question is genuinely about something our "
                                       "decision graph tracks — the SAME underlying question, not just the "
                                       "same broad topic.")
    variable_id: str = Field(description="Which of our variables this market's question bears on. '' if not relevant.")
    rationale: str = Field(description="One line: why relevant (and to which variable), or why not.")


class MarketRoutingBatch(BaseModel):
    routings: list[MarketRouting]


ROUTE_SYSTEM = """You decide, for each REAL prediction-market question, whether it's asking about the SAME
underlying thing as one of our tracked variables — not just the same broad topic.

Be conservative. A market can be topically adjacent (same conflict, same general subject) without actually
being routable to a specific variable we track with enough precision to derive a comparable probability.
Only mark relevant=True when you could genuinely answer THIS market's exact question using THIS variable's
grounding. If several of our variables are all loosely related, pick the one most directly measured by the
market's wording, not just the most topically similar."""


def route_markets_to_variables(topic: str, markets: list[dict], variables: list[dict],
                               signals: list[dict] | None = None,
                               model: str | None = None) -> tuple[MarketRoutingBatch, float | None]:
    """A Matcher, batched: many fetched markets (items) against our variable
    pool (unchanged from classify_event's pool). Deliberately does NOT
    include each market's own `probability` in the prompt — routing should
    depend only on question content, and there's no reason for this step to
    see the price at all.

    Critically, also shows each variable's own binary_question wording (its
    ForecastSignals), not just the variable's abstract framing — a variable
    named "domestic political incentive structure" won't obviously match a
    market titled "Will Netanyahu still be PM at end of 2026?", but its
    derived signal ("will Netanyahu remain in office... by Dec 2026?") will.
    Real markets are worded like signals, not like variables."""
    markets_text = "\n".join(f"- {m['id']}: {m['name']}" for m in markets)
    signals_by_var: dict[str, list[str]] = {}
    for s in (signals or []):
        signals_by_var.setdefault(s["measures"], []).append(s["binary_question"])
    lines = []
    for v in variables:
        lines.append(f"- {v['id']} · {v['name']}")
        lines.append(f"    state_space: {' | '.join(v.get('state_space', []))}")
        lines.append(f"    current_reading: {v.get('current_reading', '')}")
        for q in signals_by_var.get(v["id"], []):
            lines.append(f"    tracked question: {q}")
    variables_text = "\n".join(lines)
    user = (
        f"TOPIC: {topic}\n\n"
        f"REAL MARKETS FOUND (Manifold):\n{markets_text}\n\n"
        f"OUR VARIABLES (with their tracked questions, where any exist):\n{variables_text}\n\n"
        "For each market, which variable (if any) does its question correspond to? A market matching one "
        "of the 'tracked question' lines is a strong signal, even if it doesn't obviously match the "
        "variable's own abstract name."
    )
    llm = LLM(model)
    return match_one(llm, system=ROUTE_SYSTEM, user=user, schema=MarketRoutingBatch)


class DerivedSignal(BaseModel):
    base_rate_probability: float = Field(
        description="The reference-class / outside-view probability for the EXTERNAL question, BEFORE any "
                    "case-specific adjustment. State this before reasoning about adjustments.")
    adjustment_rationale: str = Field(
        description="The specific case-specific factors (cite #ids/#Aids/#Eids) that move it off that base "
                    "rate, the direction of each, and roughly how much.")
    probability: float = Field(description="0.0-1.0, rounded to 0.1. Must be explicable as base_rate_probability "
                                           "adjusted by adjustment_rationale.")
    theory_basis: str = Field(description="Which theory-type note(s) this derives from. Cite #ids.")
    confidence: Literal["low", "medium", "high"] = Field(description="How much to trust this derived probability.")


DERIVE_SYSTEM = """You are deriving a probability for an EXTERNALLY-GIVEN question — the EXACT wording of a
real prediction-market question — using ONLY this topic's own grounding (notes, analogies, events, and one
relevant variable's existing reading). You have NOT been told the real market's own current probability
and must not guess at or anchor on what it might be; derive your estimate as if that market didn't exist,
purely from the grounding you're given.

Reason in this order: base_rate_probability (reference class, from the analogies/base rates already
grounding this topic) -> adjustment_rationale (case-specific factors, cited, with direction and rough
magnitude) -> probability (must be explicable as the base rate adjusted) -> confidence (low if the
grounding is thin or theories disagree, not a default 'medium')."""


def derive_signal_for_market(topic: str, market: dict, variable: dict, data: dict,
                             model: str | None = None) -> tuple[DerivedSignal, float | None]:
    """The derivation call. `data` is the full topic.json dict (notes+
    analogies+events) — same format_topic() context decisiongraph.py uses,
    so the derivation is grounded in the same corpus, just scoped to
    answering ONE externally-given question instead of inventing many."""
    graph_text = format_topic(data)
    user = (
        f"TOPIC: {topic}\n\n"
        f"EXTERNAL QUESTION (exact wording from a real market — do not guess its probability): "
        f"{market['name']}\n\n"
        f"MOST RELEVANT VARIABLE: {variable['id']} · {variable['name']}\n"
        f"  state_space: {' | '.join(variable.get('state_space', []))}\n"
        f"  current_reading: {variable.get('current_reading', '')}\n"
        f"  reading_rationale: {variable.get('reading_rationale', '')}\n"
        f"  base_rate: {variable.get('base_rate', '')}\n\n"
        f"FULL GROUNDING (notes / analogies / events):\n{graph_text}\n\n"
        "Derive a probability for the EXTERNAL QUESTION exactly as worded, per the instructions."
    )
    llm = LLM(model)
    return revise_once(llm, system=DERIVE_SYSTEM, user=user, schema=DerivedSignal)
