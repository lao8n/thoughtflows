"""Decision-graph synthesis for ONE topic.

The analysis unit is a decisive VARIABLE (with a state space + trajectory),
not a binary yes/no question — collapsing to yes/no loses actor-specific,
multi-input, interacting constraints (that failure mode is why this shape
exists at all). One deep-model call reads a topic's notes + analogies +
events and produces variables, edges, and derived forecast signals.

No adversarial debate stage: the fix for premature collapse is the SCHEMA
(state_space forces a spread of regimes, never yes/no) and the PROMPT
instruction not to force a single verdict — not a second round of calls.
What this adds beyond a plain synthesis call is auditability: every variable
must name which theory it favors and why (reading_rationale), and what would
flip it (disconfirming_threshold) — so disagreement between competing
theory-notes is visible in the output, not silently resolved.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .blocks.synthesizers import synthesize_once
from .llm import LLM
from .store import format_topic


class ActorReading(BaseModel):
    actor: str = Field(description="A named actor relevant to this topic, e.g. Israel | Iran | US | (other).")
    reading: str = Field(description="Where this actor stands on the variable now, + confidence, cite #ids.")


class Variable(BaseModel):
    id: str = Field(description="V1, V2, …")
    name: str = Field(description="The decisive input/variable, e.g. 'Iranian nuclear-program breakout timeline'.")
    state_space: list[str] = Field(
        description="The DISTINCT values/regimes it can take — NOT forced to yes/no. "
                    "e.g. ['contained','breakout imminent','post-strike degraded'] or a magnitude range.")
    actor_readings: list[ActorReading] = Field(
        default_factory=list,
        description="Populate ONLY if the variable is genuinely actor-specific (binds one actor more than "
                    "another). Empty for actor-neutral variables. Never assume a single global actor.")
    current_reading: str = Field(description="Where it sits NOW + confidence, grounded in notes/events (cite #ids/#Eids).")
    trajectory: str = Field(
        description="DIRECTION + a CLOCK: how fast it moves, grounded in the historical analogies "
                    "(which factors were easy vs hard to catch up on / resolve). Cite #A ids.")
    reading_rationale: str = Field(
        description="Which theory-type note(s) this reading favors, and why. If competing theory-notes "
                    "disagree about this variable, say explicitly which one it sided with and why — do not "
                    "silently pick a winner. Cite #ids.")
    disconfirming_threshold: str = Field(
        description="The specific evidence that would flip this variable's current_reading — the "
                    "falsification criterion, not a vague hedge.")
    leverage: Literal["high", "medium", "low"]
    base_rate: str = Field(description="Outside-view base rate from comparable past cases, AND where the analogy breaks.")
    note_ids: list[int] = Field(default_factory=list)
    analogy_ids: list[int] = Field(default_factory=list)
    event_ids: list[int] = Field(default_factory=list)


class Edge(BaseModel):
    source: str = Field(description="Variable id the edge starts from.")
    target: str = Field(description="Variable id the edge points to.")
    kind: Literal["gates", "substitutes_for", "chokepoint_controlled_by", "correlates"]
    actor: str = Field(default="", description="Whose constraint this edge is about, if actor-specific (else '').")
    note: str = Field(description="One line on the mechanism, cite #ids.")


class ForecastSignal(BaseModel):
    id: str = Field(description="F1, F2, …")
    binary_question: str = Field(description="A yes/no, actor-AND-time-tagged question that MEASURES a variable's state.")
    measures: str = Field(description="Which Variable id this reads.")
    base_rate_probability: float = Field(
        description="The reference-class / outside-view probability BEFORE any case-specific adjustment — "
                    "a real number derived from the analogies/base rates already grounding this variable, "
                    "not a placeholder. State this BEFORE reasoning about adjustments.")
    adjustment_rationale: str = Field(
        description="The SPECIFIC case-specific factors that move the final probability away from "
                    "base_rate_probability, the DIRECTION of each, and roughly how much — not a vague "
                    "'given current circumstances'. Cite #ids/#Aids/#Eids. If the final probability equals "
                    "the base rate, say so explicitly rather than inventing an adjustment.")
    probability: float = Field(
        description="0.0-1.0, rounded to 0.1. Must be explicable as base_rate_probability adjusted by "
                    "adjustment_rationale — if this deviates far from the base rate, adjustment_rationale "
                    "must justify why, proportionately.")
    resolution_criteria: str = Field(description="Objective, single-source-checkable, with a deadline.")
    theory_basis: str = Field(description="Which theory-type note(s) this probability derives from. Cite #ids.")
    confidence: Literal["low", "medium", "high"] = Field(
        description="How much to trust this probability. Weigh: does the underlying variable's "
                    "reading_rationale report genuine unresolved disagreement between theories (lower "
                    "confidence) or consensus (higher)? Is base_rate_probability grounded in a strong "
                    "analogy or a weak/forced one? Thin grounding or real disagreement = low, not medium.")


class DecisionGraph(BaseModel):
    variables: list[Variable]
    edges: list[Edge]
    forecast_signals: list[ForecastSignal]
    summary: str = Field(
        description="3-4 sentences on the STRUCTURE the graph reveals (which variables gate which, where "
                    "actors' constraints diverge). Describe structure; do NOT force a single 'who wins' "
                    "conclusion — if the honest read is 'contested / depends on relative clearing speed', "
                    "say exactly that.")


SYSTEM = """You convert a topic's research (notes + historical analogies + dated events) into a DECISION GRAPH. The analysis unit is a decisive VARIABLE, not a yes/no question.

Do NOT emit yes/no questions as your primary objects — a binary question forced onto a multi-dimensional, actor-specific, interacting situation loses exactly the structure that matters (e.g. it would turn 'will there be war' into one binary, losing that escalation risk binds differently for Israel than for the US).

Produce three things:

1. VARIABLES — the 6-10 decisive variables the topic's answer swings on. For each:
   - state_space: the distinct VALUES/REGIMES it can take. NEVER collapse to yes/no if the honest answer is a spectrum or a set of regimes.
   - actor_readings: where each relevant actor stands — ONLY when the variable genuinely binds one actor more than another. Leave empty for actor-neutral variables.
   - current_reading: where it sits now, with confidence, grounded in the notes AND events (cite #ids and #E ids). Events are tagged `recalled` or `web_verified` — weight `web_verified` events more heavily and say so when they're doing real work in the reading; `recalled` events carry the honesty caveats already in their own detail text.
   - trajectory: DIRECTION + a CLOCK, grounded in the historical analogies. Cite #A ids.
   - reading_rationale: which theory-type note(s) this favors and WHY. If theory-notes disagree about this variable, say explicitly which one you sided with and why — this is the auditability requirement, do not skip it or hedge around it.
   - disconfirming_threshold: the specific evidence that would flip current_reading — a real falsification criterion, not "if things change."
   - leverage, base_rate (outside view + where the analogy breaks), note_ids, analogy_ids, event_ids.

2. EDGES — the interaction structure. For every important pair of variables, state the relationship: 'gates' (A must clear before B), 'substitutes_for' (A can relieve scarcity of B), 'chokepoint_controlled_by' (one actor controls A that another needs for B), or 'correlates'.

3. FORECAST SIGNALS — binary, actor-and-time-tagged yes/no questions that MEASURE a variable's state (these are the competition-facing forecasts, DERIVED from the variables). For each, reason in THIS ORDER — do not decide the final probability first and back-fill the rest:
   a. base_rate_probability — the reference-class number BEFORE any case-specific adjustment, from the analogies/base rates already grounding the variable.
   b. adjustment_rationale — the SPECIFIC factors (cite #ids/#Aids/#Eids) that move it off that base rate, which direction, and roughly how much. If nothing case-specific applies, say the final probability equals the base rate — do not invent a rationale to justify a number you already had in mind.
   c. probability — the final number (0.0-1.0, rounded to 0.1), which must be explicable as (a) adjusted by (b). A large gap between base_rate_probability and probability needs a proportionately strong adjustment_rationale, or the number isn't earned.
   d. resolution_criteria — objective, single-source-checkable, with a deadline.
   e. theory_basis — which theory-note(s) the probability derives from.
   f. confidence — low/medium/high. Thin grounding (a forced analogy, a weak base rate) or genuine unresolved disagreement in the variable's own reading_rationale means low or medium, not high — do not default to "medium" as a hedge.

Then write:
- summary: describe the STRUCTURE (which variables gate which, where actors' constraints diverge). Do NOT force a single 'who wins' conclusion — if the honest read is 'contested', say exactly that.

Be grounded (cite note #ids, analogy #A ids, event #E ids), decisive about leverage, and encode uncertainty as a distribution over states — not as a hedge."""


def synthesize(topic: str, data: dict, model: str | None = None) -> tuple[DecisionGraph, float | None]:
    """One deep-model call: topic.json (notes+analogies+events) -> DecisionGraph."""
    graph_text = format_topic(data)
    user = (
        f"TOPIC: {topic}\n\n"
        f"{graph_text}\n\n"
        "Build the DECISION GRAPH for this topic per the instructions: variables (with state_space + "
        "actor_readings + trajectory + reading_rationale + disconfirming_threshold), edges (the interaction "
        "structure), derived forecast signals (base_rate_probability -> adjustment_rationale -> probability, "
        "in that order, plus theory_basis and confidence), and a structure summary. Cite note #ids, "
        "analogy #A ids, and event #E ids throughout."
    )
    llm = LLM(model)  # default = CLI deep model (Opus)
    return synthesize_once(llm, system=SYSTEM, user=user, schema=DecisionGraph)


def render_md(topic: str, g: DecisionGraph) -> str:
    L = [f"# {topic} — Decision Graph\n",
         f"**Structure summary:** {g.summary}\n",
         "## Variables"]
    for v in g.variables:
        L.append(f"\n### {v.id} · {v.name}  _(leverage: {v.leverage})_")
        L.append(f"- **State space:** {' | '.join(v.state_space)}")
        if v.actor_readings:
            for ar in v.actor_readings:
                L.append(f"- **{ar.actor}:** {ar.reading}")
        L.append(f"- **Now:** {v.current_reading}")
        L.append(f"- **Trajectory / clock:** {v.trajectory}")
        L.append(f"- **Why this reading (theory basis):** {v.reading_rationale}")
        L.append(f"- **What would change our mind:** {v.disconfirming_threshold}")
        L.append(f"- **Base rate:** {v.base_rate}")
        L.append(f"- _notes {v.note_ids} · analogies {v.analogy_ids} · events {v.event_ids}_")
    L.append("\n## Edges (interaction structure)")
    for e in g.edges:
        act = f" [{e.actor}]" if e.actor else ""
        L.append(f"- **{e.source} —{e.kind}→ {e.target}**{act}: {e.note}")
    L.append("\n## Forecast signals (derived, competition-facing)")
    for f in g.forecast_signals:
        L.append(f"- **{f.id}** (P={f.probability:g}, measures {f.measures}, confidence {f.confidence}): {f.binary_question}")
        L.append(f"    - _base rate:_ {f.base_rate_probability:g} -> _adjustment:_ {f.adjustment_rationale}")
        L.append(f"    - _resolve:_ {f.resolution_criteria}")
        L.append(f"    - _theory basis:_ {f.theory_basis}")
    return "\n".join(L)
