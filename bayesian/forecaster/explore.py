"""The iterating exploration loop — three mining phases, one topic.

Keep surfacing new, material items on a topic until the model stops finding
any — the grounded termination rule. Convergence is defined by *items that
stop moving* (a dry round) or a saturation judge's verdict, NOT by the model
declaring itself done.

Three phases, in order, all into the same TopicStore:
  1. notes      — theories/hypotheses/evidence/questions (general mechanisms)
  2. analogies  — historical archetypes (Dalio's method)
  3. events     — dated, situational facts specific to THIS topic right now

Notes and analogies are topic-general; events are what makes the first run
concrete ("why do we lean this way today") and give update.py a schema to
append real-world news into later, one at a time.

The round/dry-stop/saturation-judge control flow itself is generic — see
blocks/generators.py. This module supplies the domain-specific prompts and
schemas for each of the three phases and wires them into that loop.
"""
from __future__ import annotations

import json
import os
from typing import Literal

from pydantic import BaseModel, Field

from .blocks.generators import run_to_saturation
from .llm import DEEP_MODEL, FAST_MODEL, LLM
from .store import NOTE_TYPES, TopicStore, TYPE_LABEL, slugify

NoteType = Literal["theory", "hypothesis", "evidence_for", "evidence_against", "crux", "question"]


class CandidateNote(BaseModel):
    type: NoteType
    claim: str = Field(description="A terse key, <= ~15 words — the headline of the note.")
    detail: str = Field(description="One or two sentences expanding the claim.")
    is_novel: bool = Field(description="True only if NOT already covered by the existing notes shown.")
    is_material: bool = Field(description="True only if it would meaningfully move the forecast or analysis.")
    rationale: str = Field(description="One line: why novel and material (or why you included it).")


class NoteBatch(BaseModel):
    notes: list[CandidateNote]


NOTES_SYSTEM = """You are a rigorous forecasting analyst building a structured note graph for a single topic.

Method (from a council-of-lenses approach):
- Hold many competing theories/lenses in parallel — name them where they have names (e.g. offensive realism, deterrence theory, bureaucratic-politics model), unnamed basic mechanisms are fine too.
- Decompose into supporting evidence AND, with equal weight, disconfirming evidence. Actively try to refute, not just confirm.
- Surface CRUXES: the specific fact or assumption that, if known, would flip which lens governs. (A crux here is a NOTE TAG, one consideration among many — not the unit the final analysis collapses to.)
- Note key open questions / uncertainties.

Your job each round: find what is MISSING from the notes shown to you — a missing lens, an un-stated counter-argument, an unsurfaced crux, a piece of evidence on either side.

Discipline (critical):
- Only return notes that are genuinely NEW (not already covered) AND MATERIAL (would actually move the analysis). Set is_novel / is_material honestly.
- A rephrasing, a narrower SPECIAL CASE, or a sub-variant of an existing note is NOT novel — it is a duplicate. Only a materially DISTINCT idea (different mechanism, different lens, different direction of evidence) counts. When in doubt, mark is_novel false.
- Do NOT pad. If you cannot find anything genuinely new and material, return an EMPTY list. An empty list is the correct, valued answer when the topic is well-covered — never invent filler to look productive.
- Prefer disconfirming evidence and missing lenses; those are the most undervalued and the easiest to overlook."""


class CandidateAnalogy(BaseModel):
    case: str = Field(description="The historical case + era, e.g. '1973 Yom Kippur War'.")
    what_happened: str = Field(description="How that situation actually played out / the outcome.")
    similarities: list[str] = Field(description="Concrete ways it resembles the current situation.")
    differences: list[str] = Field(description="Where the analogy BREAKS — be honest, this matters most.")
    implication: str = Field(description="What it suggests for the focal question, given the (dis)analogy.")
    is_novel: bool = Field(description="True only if NOT already among the cases shown.")
    is_material: bool = Field(description="True only if the comparison genuinely informs the forecast.")


class AnalogyBatch(BaseModel):
    analogies: list[CandidateAnalogy]


ANALOGY_SYSTEM = """You are a forecasting analyst mining HISTORICAL ANALOGIES for a topic — Ray Dalio's archetype method: find past cases the current situation resembles, see how they actually played out, and reason about where the analogy holds vs breaks.

Pick genuinely comparable cases across eras and domains, not just the obvious one.

For each analogy:
- state what ACTUALLY happened (outcome, resolution, how long it took),
- list concrete similarities AND concrete differences — naming where the analogy BREAKS is the most valuable part; a forced analogy is worse than none,
- give the implication for the focal question given both.

Discipline (critical):
- Only return analogies that are genuinely NEW (not already listed) and MATERIAL. Set is_novel / is_material honestly.
- Do NOT pad. If no further genuinely useful analogy remains, return an EMPTY list."""


class CandidateEvent(BaseModel):
    date: str = Field(description="Approximate date — month/year is fine if unsure of the exact day.")
    headline: str = Field(description="A terse headline, <= ~15 words.")
    detail: str = Field(description="One or two sentences: what happened, and why it's relevant to how the "
                                    "topic should currently be assessed. If you're not fully confident this "
                                    "happened as described, or it may be stale, say so here.")
    is_novel: bool = Field(description="True only if NOT already among the events shown.")
    is_material: bool = Field(description="True only if it actually informs the current assessment "
                                          "(not incidental color).")


class EventBatch(BaseModel):
    events: list[CandidateEvent]


EVENTS_SYSTEM = """You are grounding a topic in concrete, dated, SITUATIONAL FACTS — the specific things that
have actually happened that explain why an informed observer would lean one way or another right now.

Unlike notes (general theories/mechanisms) and analogies (historical archetypes from OTHER situations),
events are discrete, real-world occurrences specific to THIS topic. Draw on your own knowledge of what
has actually happened.

For each event: an approximate date, a terse headline, and one or two sentences on what happened and why
it's relevant. Be honest about your knowledge cutoff — if you are not confident an event happened as
described, or it may be stale by the time this runs, say so in the detail rather than presenting it as
certain.

Discipline (critical):
- Only return events that are genuinely NEW (not already listed) and MATERIAL — something that actually
  informs the current assessment, not incidental color.
- Do NOT pad. If nothing further useful remains, return an EMPTY list."""


GROUNDED_EVENTS_SYSTEM = """You are LIGHTLY GROUNDING a topic's events against live web search — this is a
light pass, not an exhaustive one: find a small number of the most current, highest-value dated facts and
VERIFY them via search before returning them, so downstream analysis has some search-checked material to
read instead of relying purely on recalled knowledge.

Use WebSearch. For each event you return, you must have actually checked it this run — if search doesn't
confirm a fact or you can't find current information, do not include it rather than falling back to
recalling it from memory (that's what the unGrounded events phase is for). Prioritise the most recent,
highest-relevance developments — this pass is about currency and verification, not exhaustive coverage.

Discipline (critical):
- Only return events that are genuinely NEW (not already listed), MATERIAL, and ACTUALLY VERIFIED via
  search this run.
- Do NOT pad. A handful of solid, checked events beats many unverified ones. Empty list is fine."""


def _gap_line(gap: str | None) -> str:
    return (f"\nPRIORITISE this under-covered area this round (target the gap, don't repeat what's covered): {gap}\n"
            if gap else "")


def _build_notes_user(topic: str, store: TopicStore, per_round: int, gap: str | None = None) -> str:
    lines = [f"TOPIC: {topic}", ""]
    by_type = store.claims_by_type()
    total = len(store.notes)
    if total == 0:
        lines.append("There are no notes yet. Lay down an initial spread: the main competing lenses, "
                     "the key hypotheses, the strongest evidence on each side, and the central crux.")
    else:
        lines.append(f"EXISTING NOTES ({total}) — do not repeat these; find what they are MISSING:")
        lines.append("")
        for t in NOTE_TYPES:
            claims = by_type.get(t, [])
            if not claims:
                continue
            lines.append(f"{TYPE_LABEL[t]}:")
            for c in claims:
                lines.append(f"  - {c}")
            lines.append("")
    lines.append(_gap_line(gap))
    lines.append(f"Return up to {per_round} new, novel, material notes. Empty list if nothing genuine remains.")
    return "\n".join(lines)


def _build_analogy_user(topic: str, store: TopicStore, per_round: int, gap: str | None = None) -> str:
    lines = [f"FOCAL TOPIC: {topic}", ""]
    cases = store.analogy_cases()
    if cases:
        lines.append(f"EXISTING ANALOGIES ({len(cases)}) — do not repeat; find genuinely different cases:")
        for c in cases:
            lines.append(f"  - {c}")
        lines.append("")
    else:
        lines.append("No analogies yet. Lay down the strongest, most diverse historical comparisons.")
    lines.append(_gap_line(gap))
    lines.append(f"Return up to {per_round} new, novel, material analogies. Empty list if nothing genuine remains.")
    return "\n".join(lines)


def _build_events_user(topic: str, store: TopicStore, per_round: int, gap: str | None = None) -> str:
    lines = [f"FOCAL TOPIC: {topic}", ""]
    heads = store.event_headlines()
    if heads:
        lines.append(f"EXISTING EVENTS ({len(heads)}) — do not repeat; find genuinely different, dated facts:")
        for h in heads:
            lines.append(f"  - {h}")
        lines.append("")
    else:
        lines.append("No events yet. Lay down the concrete, dated facts that most explain the current "
                     "state of this topic — the things that, if someone didn't know them, would leave "
                     "them unable to explain why an informed observer leans the way they do right now.")
    lines.append(_gap_line(gap))
    lines.append(f"Return up to {per_round} new, novel, material events. Empty list if nothing genuine remains.")
    return "\n".join(lines)


def _run_notes(llm_fast: LLM, llm_deep: LLM, topic: str, store: TopicStore,
              max_rounds: int, per_round: int, max_notes: int, min_rounds: int) -> None:
    def propose(gap: str | None) -> list[CandidateNote]:
        batch = llm_fast.parse(system=NOTES_SYSTEM, user=_build_notes_user(topic, store, per_round, gap), schema=NoteBatch)
        return batch.notes

    def accept(c: CandidateNote, rnd: int) -> bool:
        return store.add(type=c.type, claim=c.claim, detail=c.detail, round=rnd)

    run_to_saturation(
        llm_deep=llm_deep, topic=topic, label="Phase 1 — notes", items_label="Note claims",
        propose=propose, accept=accept, list_existing=lambda: [n.claim for n in store.notes],
        max_rounds=max_rounds, max_items=max_notes, min_rounds=min_rounds, on_round_end=store.save,
    )


def _run_analogies(llm_fast: LLM, llm_deep: LLM, topic: str, store: TopicStore,
                   max_rounds: int, per_round: int, max_analogies: int, min_rounds: int) -> None:
    def propose(gap: str | None) -> list[CandidateAnalogy]:
        batch = llm_fast.parse(system=ANALOGY_SYSTEM, user=_build_analogy_user(topic, store, per_round, gap), schema=AnalogyBatch)
        return batch.analogies

    def accept(c: CandidateAnalogy, rnd: int) -> bool:
        return store.add_analogy(
            case=c.case, what_happened=c.what_happened, similarities=c.similarities,
            differences=c.differences, implication=c.implication, round=rnd,
        )

    run_to_saturation(
        llm_deep=llm_deep, topic=topic, label="Phase 2 — historical analogies", items_label="Analogy cases",
        propose=propose, accept=accept, list_existing=store.analogy_cases,
        max_rounds=max_rounds, max_items=max_analogies, min_rounds=min_rounds, on_round_end=store.save,
    )


def _run_events(llm_fast: LLM, llm_deep: LLM, topic: str, store: TopicStore,
                max_rounds: int, per_round: int, max_events: int, min_rounds: int) -> None:
    def propose(gap: str | None) -> list[CandidateEvent]:
        batch = llm_fast.parse(system=EVENTS_SYSTEM, user=_build_events_user(topic, store, per_round, gap), schema=EventBatch)
        return batch.events

    def accept(c: CandidateEvent, rnd: int) -> bool:
        return store.add_event(date=c.date, headline=c.headline, detail=c.detail, round=rnd)

    run_to_saturation(
        llm_deep=llm_deep, topic=topic, label="Phase 3 — events", items_label="Event headlines",
        propose=propose, accept=accept, list_existing=store.event_headlines,
        max_rounds=max_rounds, max_items=max_events, min_rounds=min_rounds, on_round_end=store.save,
    )


def _run_grounded_events(llm_fast: LLM, llm_deep: LLM, topic: str, store: TopicStore,
                         max_rounds: int, per_round: int, max_new: int, min_rounds: int) -> None:
    """Level-1 light grounding: same Event object, WebSearch turned on. Runs
    against the same de-dup set as the un-grounded events phase (shares
    store.event_headlines()) so it can't re-propose what's already there —
    grounded or recalled. Deliberately light: small round/item caps, since
    the point is SOME sourced material for decisiongraph to read, not
    exhaustive search coverage (that's Level 2, run_ground.py, after
    synthesis)."""
    def propose(gap: str | None) -> list[CandidateEvent]:
        batch = llm_fast.parse(
            system=GROUNDED_EVENTS_SYSTEM, user=_build_events_user(topic, store, per_round, gap),
            schema=EventBatch, tools=["WebSearch"], max_turns=16, call_timeout=600,
            max_buffer_size=16 * 1024 * 1024,
        )
        return batch.events

    def accept(c: CandidateEvent, rnd: int) -> bool:
        return store.add_event(date=c.date, headline=c.headline, detail=c.detail, round=rnd, grounding="web_verified")

    def grounded_headlines() -> list[str]:
        return [e.headline for e in store.events if e.grounding == "web_verified"]

    run_to_saturation(
        llm_deep=llm_deep, topic=topic, label="Phase 4 — light grounding (web-verified events)",
        items_label="Event headlines", propose=propose, accept=accept,
        # cap/saturation-check on GROUNDED events only — dedup during proposing
        # still sees the full set via _build_events_user's store.event_headlines()
        list_existing=grounded_headlines, max_rounds=max_rounds, max_items=max_new,
        min_rounds=min_rounds, on_round_end=store.save,
    )


def _seed_from_disk(store: TopicStore, outdir: str) -> None:
    """Reload an existing run's notes/analogies/events so a later phase appends to them."""
    path = os.path.join(outdir, "topic.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no existing run to seed from at {path}")
    data = json.load(open(path, encoding="utf-8"))
    for n in data.get("notes", []):
        store.add(type=n["type"], claim=n["claim"], detail=n["detail"], round=n["round"])
    for a in data.get("analogies", []):
        store.add_analogy(
            case=a["case"], what_happened=a["what_happened"], similarities=a["similarities"],
            differences=a["differences"], implication=a["implication"], round=a["round"],
        )
    for e in data.get("events", []):
        store.add_event(
            date=e["date"], headline=e["headline"], detail=e["detail"], round=e["round"],
            grounding=e.get("grounding", "recalled"),
            linked_variable_id=e.get("linked_variable_id", ""), direction=e.get("direction", ""),
        )


def run(
    topic: str,
    *,
    max_rounds: int = 20,
    per_round: int = 12,
    model: str | None = None,
    outdir: str | None = None,
    notes_phase: bool = True,
    analogies_phase: bool = True,
    events_phase: bool = True,
    grounded_events_phase: bool = False,
    analogy_rounds: int = 12,
    event_rounds: int = 8,
    grounded_event_rounds: int = 2,
    max_notes: int = 90,
    max_analogies: int = 40,
    max_events: int = 30,
    max_grounded_events: int = 10,
) -> TopicStore:
    # Model tiering: FAST mines (high volume), DEEP judges saturation (the stop
    # decision needs good judgment). --model overrides the fast/mining model only.
    llm_fast = LLM(model or FAST_MODEL)
    llm_deep = LLM(DEEP_MODEL)
    outdir = outdir or os.path.join("runs", slugify(topic))
    store = TopicStore(topic, outdir, mirror_md=os.path.join("runs", "latest.md"))

    print(f"Topic: {topic}")
    print(f"Mining: {llm_fast.model or '(CLI default)'}  |  saturation judge: {llm_deep.model or '(CLI default)'}  |  out: {outdir}\n")

    # Auto-resume: if topic.json already exists, seed it into the store before
    # running any explore phases — so a kill mid-explore resumes rather than restarts.
    topic_path = os.path.join(outdir, "topic.json")
    if os.path.exists(topic_path):
        _seed_from_disk(store, outdir)
        if store.notes or store.analogies or store.events:
            print(f"Resuming from disk: {len(store.notes)} notes, {len(store.analogies)} analogies, "
                  f"{len(store.events)} events already saved.\n")

    if notes_phase:
        _run_notes(llm_fast, llm_deep, topic, store, max_rounds, per_round, max_notes, min_rounds=3)
    if analogies_phase:
        # Analogies are verbose (paragraph + two lists each), so request fewer
        # per call to keep each structured response from truncating.
        _run_analogies(llm_fast, llm_deep, topic, store, analogy_rounds, min(per_round, 6), max_analogies, min_rounds=3)
    if events_phase:
        _run_events(llm_fast, llm_deep, topic, store, event_rounds, min(per_round, 8), max_events, min_rounds=2)
    if grounded_events_phase:
        # Level-1 light grounding — WebSearch-verified events, run before decisiongraph
        # synthesis so it has some sourced material to read (see ARCHITECTURE.md).
        _run_grounded_events(llm_fast, llm_deep, topic, store, grounded_event_rounds,
                             min(per_round, 6), max_grounded_events, min_rounds=1)

    print(f"\nDone. {len(store.notes)} notes, {len(store.analogies)} analogies, {len(store.events)} events "
          f"({sum(1 for e in store.events if e.grounding == 'web_verified')} web-verified).")
    print("  " + "  ".join(f"{TYPE_LABEL[t]}={c}" for t, c in store.counts().items()))
    print(f"\nWritten: {os.path.join(outdir, 'topic.md')}")
    return store
