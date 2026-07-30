#!/usr/bin/env python3
"""CLI: check whether forecast signals have actually resolved yet, and
compute a Brier score over what has.

    python run_resolve.py runs/iran_israel_war              # check all unresolved signals
    python run_resolve.py runs/iran_israel_war F3 F7         # check only these
    python run_resolve.py --brier                            # Brier score across every runs/* topic
    python run_resolve.py --brier runs/iran_israel_war        # Brier score for just this topic

For each signal, checks (via WebSearch) whether its resolution_criteria has
come true, and if so, logs a "resolution" entry to history.jsonl graded
against the LAST probability we logged for that signal (not a fresh
re-forecast — resolving something doesn't change what we believed the
moment before it happened). Already-resolved signals are skipped on
subsequent runs.

READ-ONLY except for the history.jsonl append — no decisiongraph.json
changes, no trades.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

from dotenv import load_dotenv

load_dotenv()  # before any forecaster import, so OPENROUTER_API_KEY etc. are set when llm.py's module-level constants are read

from forecaster.git_storage import push_or_warn, sync
from forecaster.history import compute_brier, latest_probability, log_resolution, resolved_signal_ids
from forecaster.resolve import check_resolution


def main() -> int:
    sync()
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", default=None, help="e.g. runs/iran_israel_war")
    ap.add_argument("signal_ids", nargs="*", help="explicit signal ids (e.g. F3 F7); default: all not yet resolved")
    ap.add_argument("--brier", action="store_true",
                    help="print the Brier score over already-resolved signals and exit — "
                         "scans every runs/* topic if run_dir is omitted")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    if args.brier:
        dirs = [args.run_dir] if args.run_dir else sorted(
            d for d in glob.glob(os.path.join("runs", "*")) if os.path.isdir(d)
        )
        result = compute_brier(dirs)
        if result["n"] == 0:
            print("no resolved signals with a gradeable probability yet")
            return 0
        print(f"Brier score: {result['brier_score']:.3f}  (n={result['n']}, lower is better, 0=perfect)")
        for r in sorted(result["rows"], key=lambda r: -r["brier"]):
            print(f"  {r['topic_dir']}/{r['signal_id']}: p={r['probability']:g} outcome={int(r['outcome'])} "
                  f"brier={r['brier']:.3f}  — {r['binary_question'][:70]}")
        return 0

    if not args.run_dir:
        print("run_dir is required unless --brier is given")
        return 1

    topic_path = os.path.join(args.run_dir, "topic.json")
    graph_path = os.path.join(args.run_dir, "decisiongraph.json")
    if not os.path.exists(graph_path):
        print(f"no decisiongraph.json in {args.run_dir} — run run_decisiongraph.py first")
        return 1

    graph = json.load(open(graph_path, encoding="utf-8"))
    topic_data = json.load(open(topic_path, encoding="utf-8")) if os.path.exists(topic_path) else {}
    topic = topic_data.get("topic", args.run_dir)
    signals = graph["forecast_signals"]

    already = resolved_signal_ids(args.run_dir)
    if args.signal_ids:
        todo = [s for s in signals if s["id"] in args.signal_ids]
        unknown = set(args.signal_ids) - {s["id"] for s in signals}
        if unknown:
            print(f"unknown signal id(s): {', '.join(unknown)}")
            return 1
    else:
        todo = [s for s in signals if s["id"] not in already]

    print(f"=== {topic} — resolution check ===")
    print(f"checking {len(todo)}/{len(signals)} signal(s) ({len(already)} already resolved, skipped)\n")

    total_cost = 0.0
    newly_resolved = 0
    for i, s in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {s['id']}: {s['binary_question']}")
        verdict, cost = check_resolution(topic, s, model=args.model)
        total_cost += cost or 0.0
        prob = latest_probability(args.run_dir, s["id"])
        log_resolution(
            args.run_dir, s["id"], s["binary_question"], prob,
            resolved=verdict.resolved, outcome=verdict.outcome, evidence=verdict.evidence, as_of=verdict.as_of,
        )
        if verdict.resolved:
            newly_resolved += 1
            brier = (prob - (1.0 if verdict.outcome else 0.0)) ** 2 if prob is not None else None
            brier_str = f"{brier:.3f}" if brier is not None else "n/a (no logged probability to grade)"
            print(f"    RESOLVED {verdict.outcome} as of {verdict.as_of} — our last p={prob} — brier={brier_str}")
            print(f"    evidence: {verdict.evidence}")
        else:
            print(f"    not yet resolved — {verdict.evidence}")

    print(f"\n+ {newly_resolved}/{len(todo)} newly resolved this run")
    if total_cost:
        print(f"  cost: ${total_cost:.2f}")
    print("\nrun `python run_resolve.py --brier` for the running Brier score across everything resolved so far.")
    push_or_warn(f"resolve: {topic} ({newly_resolved} newly resolved, {len(todo)} checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
