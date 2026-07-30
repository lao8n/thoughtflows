#!/usr/bin/env python3
"""CLI: render the dashboard for one topic.

    python run_dashboard.py runs/iran_israel_war

Probability-over-time chart is scoped to this one topic. The edge-vs-
conviction scatter scans every run under runs/*/ by default (pass
--this-topic-only to scope it too) — conviction/edge is meant to be
compared across everything you're tracking, not siloed per topic.

READ-ONLY. Renders history.jsonl (written by run_decisiongraph.py,
run_update.py, run_market_match.py) into charts + a dashboard.md. No
execution logic of any kind.

Writes:
    <run-dir>/dashboard.md
    <run-dir>/prob_over_time.png
    <run-dir>/edge_conviction.png
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

from dotenv import load_dotenv

load_dotenv()  # before any forecaster import, so OPENROUTER_API_KEY etc. are set when llm.py's module-level constants are read

from forecaster.dashboard import render_dashboard_md, render_edge_confidence_scatter, render_probability_chart
from forecaster.git_storage import push_or_warn, sync


def main() -> int:
    sync()
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="e.g. runs/iran_israel_war")
    ap.add_argument("--this-topic-only", action="store_true",
                    help="scope the edge/conviction scatter to this topic only, not every run under runs/")
    args = ap.parse_args()

    topic_path = os.path.join(args.run_dir, "topic.json")
    if not os.path.exists(topic_path):
        print(f"no topic.json in {args.run_dir}")
        return 1
    topic = json.load(open(topic_path, encoding="utf-8")).get("topic", args.run_dir)

    print(f"=== {topic} — dashboard ===")

    prob_png = os.path.join(args.run_dir, "prob_over_time.png")
    prob_chart, prob_rows = render_probability_chart(args.run_dir, topic, prob_png)
    if prob_chart:
        print(f"  probability chart: {len(prob_rows)} logged snapshot(s) -> {prob_chart}")
    else:
        print("  no probability history yet")

    runs_root = os.path.dirname(os.path.normpath(args.run_dir)) or "runs"
    scan_dirs = [args.run_dir] if args.this_topic_only else sorted(
        d for d in glob.glob(os.path.join(runs_root, "*")) if os.path.isdir(d)
    )
    scatter_png = os.path.join(args.run_dir, "edge_conviction.png")
    scatter_chart, scatter_rows = render_edge_confidence_scatter(scan_dirs, scatter_png)
    if scatter_chart:
        print(f"  edge/conviction scatter: {len(scatter_rows)} logged comparison(s) across "
              f"{len(scan_dirs)} topic(s) -> {scatter_chart}")
    else:
        print("  no market comparisons logged yet")

    out_md = os.path.join(args.run_dir, "dashboard.md")
    open(out_md, "w", encoding="utf-8").write(
        render_dashboard_md(topic, prob_chart, prob_rows, scatter_chart, scatter_rows)
    )
    print(f"\n  wrote {out_md}")
    print("\n(read-only — no trade placed, no automatic execution.)")
    push_or_warn(f"dashboard: {topic}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
