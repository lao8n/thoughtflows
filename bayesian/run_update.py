#!/usr/bin/env python3
"""CLI: append ONE new event to an existing run.

    python run_update.py runs/iran_israel_war \\
        --headline "Israel and Iran agree to extend the ceasefire" \\
        --detail "Both sides confirmed the truce holds past the initial deadline." \\
        --date "2026-03"

Classifies the event against existing decision-graph variables. If relevant,
regenerates ONLY that variable (current_reading, trajectory, reading_rationale,
disconfirming_threshold) and any forecast signal that measures it — everything
else in the decision graph is untouched. If not relevant, the event is still
recorded (audit trail) but nothing else changes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from dotenv import load_dotenv

load_dotenv()  # before any forecaster import, so OPENROUTER_API_KEY etc. are set when llm.py's module-level constants are read

from forecaster.decisiongraph import DecisionGraph, render_md
from forecaster.git_storage import push_or_warn, sync
from forecaster.history import log_signal_snapshots
from forecaster.store import TopicStore
from forecaster.update import classify_event, regenerate_variable


def main() -> int:
    sync()
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="e.g. runs/iran_israel_war")
    ap.add_argument("--headline", required=True)
    ap.add_argument("--detail", default="")
    ap.add_argument("--date", default="")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    topic_path = os.path.join(args.run_dir, "topic.json")
    graph_path = os.path.join(args.run_dir, "decisiongraph.json")
    if not os.path.exists(topic_path) or not os.path.exists(graph_path):
        print(f"need both topic.json and decisiongraph.json in {args.run_dir} — "
              f"run run_explore.py then run_decisiongraph.py first")
        return 1

    data = json.load(open(topic_path, encoding="utf-8"))
    graph = json.load(open(graph_path, encoding="utf-8"))
    topic = data["topic"]

    print(f"=== {topic} — update ===")
    print(f"new event: {args.headline}\n")

    cls, cost1 = classify_event(topic, args.headline, args.detail, graph["variables"], model=args.model)
    print(f"classification: relevant={cls.relevant}  variable={cls.variable_id or '(none)'}  — {cls.rationale}")

    # Seed a store from disk so the dedup set / id counters are correct before appending.
    store = TopicStore(topic, args.run_dir)
    for n in data.get("notes", []):
        store.add(type=n["type"], claim=n["claim"], detail=n["detail"], round=n["round"])
    for a in data.get("analogies", []):
        store.add_analogy(case=a["case"], what_happened=a["what_happened"], similarities=a["similarities"],
                          differences=a["differences"], implication=a["implication"], round=a["round"])
    for e in data.get("events", []):
        store.add_event(date=e["date"], headline=e["headline"], detail=e["detail"], round=e["round"],
                        linked_variable_id=e.get("linked_variable_id", ""), direction=e.get("direction", ""))

    next_round = max((e["round"] for e in data.get("events", [])), default=0) + 1
    added = store.add_event(
        date=args.date, headline=args.headline, detail=args.detail, round=next_round,
        linked_variable_id=cls.variable_id if cls.relevant else "",
        direction=cls.direction if cls.relevant else "",
    )
    if not added:
        print("event already recorded (duplicate headline) — nothing to do")
        return 0
    event_id = store.events[-1].id
    store.save()
    print(f"  appended as #E{event_id}")

    total_cost = cost1 or 0.0

    if cls.relevant and cls.variable_id:
        variable = next((v for v in graph["variables"] if v["id"] == cls.variable_id), None)
        if variable is None:
            print(f"  warning: classifier named variable {cls.variable_id} which doesn't exist — skipping regeneration")
        else:
            related_signals = [s for s in graph["forecast_signals"] if s["measures"] == cls.variable_id]
            result, cost2 = regenerate_variable(
                topic, variable, args.headline, args.detail, event_id,
                store.load(), related_signals, model=args.model,
            )
            total_cost += cost2 or 0.0

            variable["current_reading"] = result.current_reading
            variable["trajectory"] = result.trajectory
            variable["reading_rationale"] = result.reading_rationale
            variable["disconfirming_threshold"] = result.disconfirming_threshold
            if event_id not in variable.get("event_ids", []):
                variable.setdefault("event_ids", []).append(event_id)

            changed_signals = []
            for upd in result.updated_signals:
                for s in graph["forecast_signals"]:
                    if s["id"] == upd.id:
                        s["base_rate_probability"] = upd.base_rate_probability
                        s["adjustment_rationale"] = upd.adjustment_rationale
                        s["probability"] = upd.probability
                        s["theory_basis"] = upd.theory_basis
                        s["confidence"] = upd.confidence
                        changed_signals.append(s)

            with open(graph_path, "w", encoding="utf-8") as f:
                json.dump(graph, f, indent=2)
            # Re-rendering the .md validates the WHOLE graph against the current
            # schema — if this topic predates a schema change (e.g. rigor fields
            # added after this graph was synthesized), untouched signals may lack
            # new required fields even though the JSON write above succeeded fine.
            # Don't crash on that: warn and skip the render, keep the JSON update.
            try:
                with open(os.path.join(args.run_dir, "decisiongraph.md"), "w", encoding="utf-8") as f:
                    f.write(render_md(topic, DecisionGraph.model_validate(graph)))
            except Exception as e:
                print(f"  warning: decisiongraph.json updated, but .md re-render skipped — "
                      f"this topic's graph predates the current schema ({e.__class__.__name__}). "
                      f"Re-run run_decisiongraph.py fresh to get a fully consistent graph.")
            if changed_signals:
                log_signal_snapshots(args.run_dir, changed_signals, trigger=f"event:#E{event_id} {args.headline}")

            print(f"  regenerated {cls.variable_id}: {result.current_reading}")
            if result.updated_signals:
                for upd in result.updated_signals:
                    print(f"    {upd.id}: P -> {upd.probability:g}")
            else:
                print("    no forecast signal probabilities changed")
    else:
        print("  not relevant to any tracked variable — recorded only, decision graph unchanged")

    if total_cost:
        print(f"\ncost: ${total_cost:.2f}")
    push_or_warn(f"update: #E{event_id} {args.headline}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
