#!/usr/bin/env python3
"""CLI: naive single-prompt baseline for one topic's forecast signals —
Roadmap item 4, "why not just ask an LLM for a number?"

    python run_baseline.py runs/iran_israel_war          # baseline every un-baselined signal
    python run_baseline.py runs/iran_israel_war F3 F7     # just these
    python run_baseline.py --brier                        # compare pipeline vs. baseline Brier, across every runs/* topic
    python run_baseline.py --brier runs/iran_israel_war    # just this topic

Each signal gets ONE bare call — the question, nothing else, no notes, no
analogies, no grounding, no base-rate/adjustment discipline — logged to
history.jsonl alongside (never instead of) the pipeline's own logged
probability. Once a signal resolves, `--brier` grades both against the
same outcome, so the comparison is apples to apples.

READ-ONLY except for the history.jsonl append — no decisiongraph.json
changes.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

from dotenv import load_dotenv

load_dotenv()  # before any forecaster import, so OPENROUTER_API_KEY etc. are set when llm.py's module-level constants are read

from forecaster.baseline import naive_forecast
from forecaster.git_storage import push_or_warn, sync
from forecaster.history import baselined_signal_ids, compute_baseline_brier, compute_brier, log_baseline


def main() -> int:
    sync()
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", default=None, help="e.g. runs/iran_israel_war")
    ap.add_argument("signal_ids", nargs="*", help="explicit signal ids (e.g. F3 F7); default: all not yet baselined")
    ap.add_argument("--brier", action="store_true",
                    help="print pipeline vs. baseline Brier score and exit — "
                         "scans every runs/* topic if run_dir is omitted")
    ap.add_argument("--force", action="store_true", help="re-baseline signals that already have one")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    if args.brier:
        dirs = [args.run_dir] if args.run_dir else sorted(
            d for d in glob.glob(os.path.join("runs", "*")) if os.path.isdir(d)
        )
        pipeline = compute_brier(dirs)
        baseline = compute_baseline_brier(dirs)
        if pipeline["n"]:
            print(f"pipeline Brier: {pipeline['brier_score']:.3f}  (n={pipeline['n']})")
        else:
            print("pipeline: no resolved signals yet")
        if baseline["n"]:
            print(f"baseline Brier: {baseline['brier_score']:.3f}  (n={baseline['n']})")
        else:
            print("baseline: no resolved+baselined signals yet — run this without --brier first")
        if pipeline["n"] and baseline["n"]:
            verdict = "beats" if pipeline["brier_score"] < baseline["brier_score"] else "does not beat"
            print(f"\nthe structured pipeline {verdict} the naive single-prompt baseline "
                  f"(lower Brier is better; n may differ between the two if some resolved "
                  f"signals were never baselined)")
        return 0

    if not args.run_dir:
        print("run_dir is required unless --brier is given")
        return 1

    graph_path = os.path.join(args.run_dir, "decisiongraph.json")
    if not os.path.exists(graph_path):
        print(f"no decisiongraph.json in {args.run_dir} — run run_decisiongraph.py first")
        return 1
    graph = json.load(open(graph_path, encoding="utf-8"))
    signals = graph["forecast_signals"]

    already = set() if args.force else baselined_signal_ids(args.run_dir)
    if args.signal_ids:
        todo = [s for s in signals if s["id"] in args.signal_ids and s["id"] not in already]
        unknown = set(args.signal_ids) - {s["id"] for s in signals}
        if unknown:
            print(f"unknown signal id(s): {', '.join(unknown)}")
            return 1
    else:
        todo = [s for s in signals if s["id"] not in already]

    print(f"=== baseline ablation — {len(todo)}/{len(signals)} signal(s) "
          f"({len(already)} already baselined, skipped) ===\n")

    total_cost = 0.0
    for i, s in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {s['id']}: {s['binary_question']}")
        result, cost = naive_forecast(s["binary_question"], model=args.model)
        total_cost += cost or 0.0
        log_baseline(args.run_dir, s["id"], s["binary_question"], result.probability, result.rationale)
        print(f"    naive p={result.probability:g}  (pipeline p={s['probability']:g})  — {result.rationale}")

    if total_cost:
        print(f"\ncost: ${total_cost:.2f}")
    if todo:
        push_or_warn(f"baseline: {len(todo)} signal(s) in {args.run_dir}")
    print("\nrun `python run_baseline.py --brier` once signals resolve, for the head-to-head Brier comparison.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
