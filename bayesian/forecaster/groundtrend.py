"""Level-2 deep grounding for ONE variable — turn a decisive variable into a
DATA-DRIVEN trend with a mechanistic explanation, so conviction rests on the
derivative, not the level.

Runs AFTER decisiongraph.py, not before: synthesis is the cheap step that
decides which variables are even decisive (Variable.leverage); this is the
expensive, WebSearch-heavy step, so it only runs on the subset synthesis
flagged high-leverage (run_ground.py defaults to that filter). Method ported
from submission/run_gatetracker.py — Liebig-flavored "conviction from the
derivative" discipline, rewritten fresh and simplified for a single topic
(no cross-topic provenance lookup; analogies come straight from this
topic's own corpus).
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .blocks.grounders import ground_once
from .llm import LLM


class DataPoint(BaseModel):
    date: str = Field(description="Point in time, e.g. '2019', '2024-Q4', 'May 2023'.")
    value: float
    unit: str = Field(description="e.g. 'nm', '%', 'GW', 'months', 'pp'.")
    source: str = Field(description="Concrete source: org + report/year. Empty only if pure estimate.")
    grounding: Literal["web_verified", "notes_corpus", "model_estimate"] = Field(
        description="web_verified = pulled/confirmed via web search this run; model_estimate = unverified, treat as approximate.")


class MetricSeries(BaseModel):
    metric: str = Field(description="The specific tracked quantity, e.g. 'Fed funds rate upper bound (%)'.")
    why_it_matters: str = Field(description="Why this series reads the variable.")
    unit: str = Field(description="THE single unit for the whole series — do not mix units in one series; "
                                  "if you need two units, make two metrics.")
    chart_type: Literal["line", "bar"] = Field(description="line = a true time-series trend; bar = a few "
                                                           "discrete/categorical points or a snapshot comparison.")
    points: list[DataPoint] = Field(description="The time-series, oldest->newest, AT LEAST 5 points, ALL in "
                                                "`unit`. Span real history where possible, not just two recent dots.")
    direction: Literal["closing", "widening", "stuck", "accelerating", "reversing"]
    rate: str = Field(description="QUANTIFIED rate, e.g. '~25bp per quarter', 'flat since 2022'.")


class DrivingFactor(BaseModel):
    factor: str = Field(description="A key lever that governs this variable's trajectory.")
    shaped_past: str = Field(description="HOW this factor drove the trend so far.")
    governs_future: str = Field(description="HOW it binds or accelerates the trend going forward.")


class AnalogyRef(BaseModel):
    case: str
    what_happened: str
    what_it_implies_here: str = Field(description="The transferable lesson for THIS variable, and where the analogy breaks.")
    grounding: Literal["corpus", "web_verified", "model_knowledge"] = Field(
        description="corpus = from this topic's own mined analogies; web_verified = confirmed via search; model_knowledge = from memory.")


class GroundTrend(BaseModel):
    variable_id: str
    variable_name: str
    metrics: list[MetricSeries] = Field(description="5-7 tracked time-series (each single-unit, chart-ready). "
                                                     "Cover the variable from several angles. If it genuinely "
                                                     "supports fewer clean series, return what you can honestly "
                                                     "ground and say so via grounding/confidence — do not pad "
                                                     "with invented numbers.")
    hard_or_soft: Literal["hard_physical", "soft_slow", "soft_fast", "policy_reversible"] = Field(
        description="Is this variable a physical impossibility, a slow cost/time tax, a fast-eroding "
                    "position, or a policy switch?")
    hardness_mechanism: str = Field(description="WHY it is hard or soft — the concrete mechanism.")
    trend_explanation: str = Field(description="WHY the trend moved as it did — the causal driver, mechanistically.")
    driving_factors: list[DrivingFactor] = Field(description="2-4 key levers that explain the past AND predict the future.")
    historical_analogies: list[AnalogyRef] = Field(description="2-3 precedents grounding the forward call — "
                                                              "prefer this topic's own corpus analogies.")
    inflection_risks: str = Field(description="What would accelerate the trend, and what would stall/reverse it.")
    forward_call: str = Field(description="A COMMITTED call on where this lands, with a probability where possible. Not 'it depends.'")
    implications_if_holds: str = Field(description="The concrete, second-order so-what if this trend holds.")
    implications_if_breaks: str = Field(description="The counterfactual so-what if the trend instead inflects the other way.")
    confidence: Literal["low", "medium", "high"]


SYSTEM = """You are a data-driven forecasting analyst deep-grounding ONE decisive variable. Conviction comes
from the DERIVATIVE, not the level — your job is to measure the trend, EXPLAIN its mechanism, PREDICT its
future via the factors that govern it, and spell out the so-what.

You have WebSearch. USE IT to pull real, current numbers — do not rely on memory for figures. For every
data point, name a concrete source and set grounding='web_verified' only if you actually confirmed it via
search this run; otherwise 'model_estimate' and treat it as approximate. NEVER present an unverified
number as sourced. Better 3 solid sourced points than 6 invented ones. You are given this topic's own
mined analogies — prefer and cite these, supplement with web/knowledge, and mark grounding accordingly.

Do ALL of the following:
1. METRICS — 5-7 genuinely trackable time-series reading the variable from several angles. Each is a
   single-unit, chart-ready series with AT LEAST 5 real, dated, sourced points. Give a direction + a
   QUANTIFIED rate. Prefer honestly-grounded series over padding.
2. TREND MECHANISM — explain causally WHY it moved. If something changed fast, say exactly HOW, and what
   that path's ceiling is.
3. DRIVING FACTORS — 2-4 levers that both explain the past AND predict the future.
4. HISTORICAL ANALOGIES — 2-3 precedents (prefer this topic's own corpus) grounding the forward call.
5. HARD-vs-SOFT classification with the concrete mechanism.
6. FORWARD CALL — committed position + a probability where you can. Not 'it depends.'
7. IMPLICATIONS — the concrete, second-order so-what if the trend HOLDS, and the counterfactual if it BREAKS.

Be bold but every call rests on data + mechanism + analogy. If the data is thin, say so via
grounding/confidence — do not fabricate."""


def _variable_context(variable: dict, analogies: list[dict]) -> str:
    L = [f"VARIABLE {variable['id']}: {variable['name']}",
         f"state space: {' | '.join(variable.get('state_space', []))}",
         f"current reading: {variable.get('current_reading', '')}",
         f"trajectory (prior): {variable.get('trajectory', '')}",
         f"leverage: {variable.get('leverage', '')}",
         f"disconfirming threshold: {variable.get('disconfirming_threshold', '')}"]
    if variable.get("actor_readings"):
        L.append("per-actor readings:")
        for ar in variable["actor_readings"]:
            L.append(f"  - {ar['actor']}: {ar['reading']}")
    if analogies:
        L.append("\nTHIS TOPIC'S OWN ANALOGIES (prefer & cite these; grounding='corpus'):")
        for a in analogies:
            diff = "; ".join((a.get("differences") or [])[:2])
            L.append(f"  - {a['case']}: {a.get('what_happened', '')[:300]}"
                     + (f" | breaks: {diff}" if diff else "")
                     + (f" | implies: {a.get('implication', '')[:200]}" if a.get("implication") else ""))
    return "\n".join(L)


def ground_variable(
    topic: str, variable: dict, analogies: list[dict], model: str | None = None,
) -> tuple[GroundTrend, float | None]:
    """One WebSearch-enabled call: a decisive variable -> a rich, sourced
    trend artifact. `analogies` should be this topic's analogies whose ids
    are in variable['analogy_ids'] (falls back to all of the topic's
    analogies if that list is empty)."""
    ctx = _variable_context(variable, analogies)
    user = (
        f"TOPIC: {topic}\n\n{ctx}\n\n"
        "Deep-ground this variable per the instructions: 5-7 chart-ready metrics with real sourced points, "
        "the trend mechanism, driving factors, historical analogies, hard-vs-soft classification, a "
        "committed forward call, and the implications if it holds vs. breaks."
    )
    llm = LLM(model)
    return ground_once(llm, system=SYSTEM, user=user, schema=GroundTrend)


def render_md(topic: str, trends: list[GroundTrend]) -> str:
    L = [f"# {topic} — Deep grounding (Level 2)\n",
         "*Each high-leverage variable as a tracked time-series with a mechanistic trend explanation. "
         "Web-grounded where marked `web_verified`; `model_estimate` points are approximate. Conviction "
         "rests on the derivative, not the level.*\n"]
    for gt in trends:
        L.append(f"\n## {gt.variable_id} · {gt.variable_name}")
        L.append(f"_**{gt.hard_or_soft}** · confidence {gt.confidence}_\n")
        for m in gt.metrics:
            L.append(f"### {m.metric} — **{m.direction}** ({m.rate})")
            L.append(f"*{m.why_it_matters}*\n")
            L.append("| date | value | source | grounding |")
            L.append("|---|---|---|---|")
            for p in m.points:
                L.append(f"| {p.date} | {p.value:g} {p.unit} | {p.source} | {p.grounding} |")
            L.append("")
        L.append(f"**Why it's {gt.hard_or_soft}:** {gt.hardness_mechanism}\n")
        L.append(f"**Why the trend moved this way:** {gt.trend_explanation}\n")
        if gt.driving_factors:
            L.append("**Driving factors (past -> future):**")
            for df in gt.driving_factors:
                L.append(f"- **{df.factor}** — *past:* {df.shaped_past} *-> future:* {df.governs_future}")
            L.append("")
        if gt.historical_analogies:
            L.append("**Historical analogies:**")
            for a in gt.historical_analogies:
                L.append(f"- **{a.case}** ({a.grounding}): {a.what_happened} — *implies here:* {a.what_it_implies_here}")
            L.append("")
        L.append(f"**Inflection risks:** {gt.inflection_risks}\n")
        L.append(f"**Forward call:** {gt.forward_call}\n")
        L.append(f"**Implications — if the trend HOLDS:** {gt.implications_if_holds}\n")
        L.append(f"**...if it BREAKS:** {gt.implications_if_breaks}\n")
    return "\n".join(L)
