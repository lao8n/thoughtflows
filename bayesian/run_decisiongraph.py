#!/usr/bin/env python3
"""CLI: decision-graph synthesis for one topic's run dir.

    python run_decisiongraph.py runs/iran_israel_war [--model MODEL]

Reads <run-dir>/topic.json, calls the deep model once, writes:
    <run-dir>/decisiongraph.json
    <run-dir>/decisiongraph.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from dotenv import load_dotenv

load_dotenv()  # before any forecaster import, so OPENROUTER_API_KEY etc. are set when llm.py's module-level constants are read

from forecaster.decisiongraph import render_md, synthesize
from forecaster.git_storage import push_or_warn, sync
from forecaster.history import log_signal_snapshots


def main() -> int:
    sync()
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="e.g. runs/iran_israel_war")
    ap.add_argument("--model", default=None, help="override the deep (synthesis) model")
    args = ap.parse_args()

    topic_path = os.path.join(args.run_dir, "topic.json")
    if not os.path.exists(topic_path):
        print(f"no topic.json in {args.run_dir} — run run_explore.py first")
        return 1

    data = json.load(open(topic_path, encoding="utf-8"))
    topic = data["topic"]
    n_notes = len(data.get("notes", []))
    n_analog = len(data.get("analogies", []))
    n_events = len(data.get("events", []))
    print(f"=== {topic} — decision graph ===")
    print(f"source: {topic_path}  ({n_notes} notes, {n_analog} analogies, {n_events} events)\n")
    print("calling deep model (this can take a few minutes)…\n")

    g, cost = synthesize(topic, data, model=args.model)

    out_json = os.path.join(args.run_dir, "decisiongraph.json")
    out_md = os.path.join(args.run_dir, "decisiongraph.md")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(g.model_dump(), f, indent=2)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(render_md(topic, g))
    log_signal_snapshots(args.run_dir, [s.model_dump() for s in g.forecast_signals], trigger="initial_synthesis")

    print(f"✓ {len(g.variables)} variables, {len(g.edges)} edges, {len(g.forecast_signals)} forecast signals")
    if cost:
        print(f"  cost: ${cost:.2f}")
    print(f"  wrote {out_json}")
    print(f"  wrote {out_md}")
    push_or_warn(f"decisiongraph: initial synthesis for {topic}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
