#!/usr/bin/env python3
"""CLI: mine notes, historical analogies, and events for one topic.

    python run_explore.py "Iran-Israel war" [--max-rounds N] [--out DIR]

Writes runs/<topic-slug>/topic.json and topic.md. Resumable — killing and
re-running seeds from disk instead of restarting.
"""
from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

load_dotenv()  # before any forecaster import, so OPENROUTER_API_KEY etc. are set when llm.py's module-level constants are read

from forecaster.explore import run
from forecaster.git_storage import push_or_warn, sync


def main() -> int:
    sync()
    ap = argparse.ArgumentParser(description="Mine notes, analogies, and events for one topic.")
    ap.add_argument("topic", help="The topic to explore, e.g. 'Iran-Israel war'")
    ap.add_argument("--max-rounds", type=int, default=20, help="max rounds for the notes phase")
    ap.add_argument("--per-round", type=int, default=12)
    ap.add_argument("--analogy-rounds", type=int, default=12)
    ap.add_argument("--event-rounds", type=int, default=8)
    ap.add_argument("--max-notes", type=int, default=90)
    ap.add_argument("--max-analogies", type=int, default=40)
    ap.add_argument("--max-events", type=int, default=30)
    ap.add_argument("--no-notes", action="store_true", help="skip the notes phase (must already exist on disk)")
    ap.add_argument("--no-analogies", action="store_true", help="skip the analogies phase")
    ap.add_argument("--no-events", action="store_true", help="skip the events phase")
    ap.add_argument("--grounded-events", action="store_true",
                    help="Level-1 light grounding: also run a small WebSearch-verified events pass "
                         "(before decisiongraph synthesis, so it has some sourced material to read)")
    ap.add_argument("--grounded-event-rounds", type=int, default=2)
    ap.add_argument("--max-grounded-events", type=int, default=10)
    ap.add_argument("--model", default=None, help="override the mining (fast) model")
    ap.add_argument("--out", default=None, help="output dir (default: runs/<slugified-topic>)")
    args = ap.parse_args()

    run(
        args.topic,
        max_rounds=args.max_rounds,
        per_round=args.per_round,
        analogy_rounds=args.analogy_rounds,
        event_rounds=args.event_rounds,
        grounded_event_rounds=args.grounded_event_rounds,
        max_notes=args.max_notes,
        max_analogies=args.max_analogies,
        max_events=args.max_events,
        max_grounded_events=args.max_grounded_events,
        notes_phase=not args.no_notes,
        analogies_phase=not args.no_analogies,
        events_phase=not args.no_events,
        grounded_events_phase=args.grounded_events,
        model=args.model,
        outdir=args.out,
    )
    push_or_warn(f"explore: {args.topic}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
