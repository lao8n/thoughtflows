"""The topic store: notes, historical analogies, and dated events for one topic.

Notes are deliberately terse — a claim + one or two sentences, not a transcript.
The model already holds the supporting knowledge; the note is a trigger, not the
corpus. Analogies are Dalio's archetype method: a past case, how it actually
played out, and where the comparison holds vs breaks. Events are the third,
distinct object: a dated, situational fact — captured as a structured record
instead of buried inside a note's prose, so later real-world updates (see
update.py) can append to the same shape as the ones mined here.

All three persist together in one topic.json / topic.md so a run is inspectable
and resumable, and so decision-graph synthesis reads one artifact.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field

NOTE_TYPES = ["theory", "hypothesis", "evidence_for", "evidence_against", "crux", "question"]
TYPE_LABEL = {
    "theory": "Theories / lenses",
    "hypothesis": "Hypotheses",
    "evidence_for": "Supporting evidence",
    "evidence_against": "Disconfirming evidence",
    "crux": "Cruxes",
    "question": "Open questions",
}


@dataclass
class Note:
    id: int
    type: str
    claim: str
    detail: str
    round: int


@dataclass
class Analogy:
    """A historical archetype to compare the current situation against
    (Dalio's method: reason about the deviations)."""
    id: int
    case: str
    what_happened: str
    similarities: list[str]
    differences: list[str]
    implication: str
    round: int


@dataclass
class Event:
    """A dated, situational fact. Two ways an event lands in the store:
    `recalled` — mined from the model's own latent knowledge, same source as
    notes/analogies, honesty-caveated in the prompt; `web_verified` — checked
    against live search this run (Level-1 light grounding, before decision-
    graph synthesis, so synthesis has some sourced material to read).
    Later, update.py appends real-world events one at a time via a
    different mechanism (classification against existing decision-graph
    variables), tagging `linked_variable_id` / `direction` — empty here at
    mining time."""
    id: int
    date: str
    headline: str
    detail: str
    round: int
    grounding: str = "recalled"  # "recalled" | "web_verified"
    linked_variable_id: str = ""
    direction: str = ""


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")[:60]


class TopicStore:
    def __init__(self, topic: str, outdir: str, mirror_md: str | None = None) -> None:
        self.topic = topic
        self.outdir = outdir
        self.mirror_md = mirror_md
        self.notes: list[Note] = []
        self.analogies: list[Analogy] = []
        self.events: list[Event] = []
        self._seen: set[str] = set()
        self._seen_analogy: set[str] = set()
        self._seen_event: set[str] = set()
        self._next_id = 1
        self._next_analogy_id = 1
        self._next_event_id = 1
        os.makedirs(outdir, exist_ok=True)

    @staticmethod
    def _norm(text: str) -> str:
        return re.sub(r"\s+", " ", text.strip().lower())

    def add(self, *, type: str, claim: str, detail: str, round: int) -> bool:
        """Add a note. Returns False if it duplicates an existing claim."""
        key = self._norm(claim)
        if key in self._seen:
            return False
        self._seen.add(key)
        self.notes.append(Note(self._next_id, type, claim, detail, round))
        self._next_id += 1
        return True

    def add_analogy(
        self, *, case: str, what_happened: str, similarities: list[str],
        differences: list[str], implication: str, round: int,
    ) -> bool:
        key = self._norm(case)
        if key in self._seen_analogy:
            return False
        self._seen_analogy.add(key)
        self.analogies.append(Analogy(
            self._next_analogy_id, case, what_happened, similarities, differences, implication, round,
        ))
        self._next_analogy_id += 1
        return True

    def add_event(
        self, *, date: str, headline: str, detail: str, round: int,
        grounding: str = "recalled", linked_variable_id: str = "", direction: str = "",
    ) -> bool:
        key = self._norm(headline)
        if key in self._seen_event:
            return False
        self._seen_event.add(key)
        self.events.append(Event(
            self._next_event_id, date, headline, detail, round, grounding, linked_variable_id, direction,
        ))
        self._next_event_id += 1
        return True

    def analogy_cases(self) -> list[str]:
        return [a.case for a in self.analogies]

    def event_headlines(self) -> list[str]:
        return [e.headline for e in self.events]

    def claims_by_type(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {t: [] for t in NOTE_TYPES}
        for n in self.notes:
            out.setdefault(n.type, []).append(n.claim)
        return out

    def counts(self) -> dict[str, int]:
        c: dict[str, int] = {t: 0 for t in NOTE_TYPES}
        for n in self.notes:
            c[n.type] = c.get(n.type, 0) + 1
        return c

    def _markdown(self) -> str:
        lines = [f"# {self.topic}\n"]
        grouped: dict[str, list[Note]] = {t: [] for t in NOTE_TYPES}
        for n in self.notes:
            grouped.setdefault(n.type, []).append(n)
        for t in NOTE_TYPES:
            items = grouped.get(t, [])
            if not items:
                continue
            lines.append(f"## {TYPE_LABEL.get(t, t)} ({len(items)})\n")
            for n in items:
                lines.append(f"- **{n.claim}** — {n.detail}  _(#{n.id}, r{n.round})_")
            lines.append("")
        if self.analogies:
            lines.append(f"## Historical analogies ({len(self.analogies)})\n")
            for a in self.analogies:
                lines.append(f"- **{a.case}** — {a.what_happened}")
                if a.similarities:
                    lines.append(f"  - _Similar:_ {'; '.join(a.similarities)}")
                if a.differences:
                    lines.append(f"  - _Different:_ {'; '.join(a.differences)}")
                lines.append(f"  - _Implies:_ {a.implication}  _(#A{a.id}, r{a.round})_")
            lines.append("")
        if self.events:
            lines.append(f"## Events ({len(self.events)})\n")
            for e in self.events:
                tag = f"  _(linked: {e.linked_variable_id}, {e.direction})_" if e.linked_variable_id else ""
                lines.append(f"- **[{e.date}] {e.headline}** — {e.detail}  "
                             f"_(#E{e.id}, r{e.round}, {e.grounding})_{tag}")
            lines.append("")
        return "\n".join(lines) + "\n"

    def load(self) -> dict:
        """Reload this store's topic.json as a plain dict for prompt formatting."""
        path = os.path.join(self.outdir, "topic.json")
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def save(self) -> None:
        with open(os.path.join(self.outdir, "topic.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "topic": self.topic,
                    "notes": [asdict(n) for n in self.notes],
                    "analogies": [asdict(a) for a in self.analogies],
                    "events": [asdict(e) for e in self.events],
                },
                f,
                indent=2,
            )
        md = self._markdown()
        with open(os.path.join(self.outdir, "topic.md"), "w", encoding="utf-8") as f:
            f.write(md)
        if self.mirror_md:
            os.makedirs(os.path.dirname(self.mirror_md) or ".", exist_ok=True)
            with open(self.mirror_md, "w", encoding="utf-8") as f:
                f.write(md)


def format_topic(data: dict) -> str:
    """Format a topic.json dict (notes + analogies + events) into a prompt string.
    Shared by decisiongraph.py (initial synthesis) and update.py (single-variable
    regeneration) so both read the same three sources the same way."""
    lines = ["NOTES:"]
    for n in data.get("notes", []):
        lines.append(f"[#{n['id']} {n['type']}] {n['claim']} — {n['detail']}")
    lines.append("\nHISTORICAL ANALOGIES:")
    for a in data.get("analogies", []):
        lines.append(f"[#A{a['id']}] {a['case']} — {a['what_happened']}")
        if a.get("similarities"):
            lines.append(f"    similar: {'; '.join(a['similarities'])}")
        if a.get("differences"):
            lines.append(f"    different: {'; '.join(a['differences'])}")
        lines.append(f"    implies: {a.get('implication', '')}")
    lines.append("\nEVENTS:")
    for e in data.get("events", []):
        grounding = e.get("grounding", "recalled")
        lines.append(f"[#E{e['id']} {e['date']} · {grounding}] {e['headline']} — {e['detail']}")
    return "\n".join(lines)
