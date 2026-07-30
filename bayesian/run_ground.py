#!/usr/bin/env python3
"""CLI: Level-2 deep grounding for one topic's decisive variables.

    python run_ground.py runs/iran_israel_war              # all leverage=="high" variables
    python run_ground.py runs/iran_israel_war V1 V3         # only these variables
    python run_ground.py runs/iran_israel_war --fresh        # ignore cache, redo all

Runs AFTER run_decisiongraph.py — reads decisiongraph.json to decide WHICH
variables are worth the expensive WebSearch-heavy treatment (defaults to
Variable.leverage=="high", same discipline as submission's spine-gating),
then writes:
    <run-dir>/groundtrend.json
    <run-dir>/groundtrend.md

Timeout-safe: writes groundtrend.json after each variable and auto-resumes
(skips variables already done) unless --fresh is passed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from dotenv import load_dotenv

load_dotenv()  # before any forecaster import, so OPENROUTER_API_KEY etc. are set when llm.py's module-level constants are read

from forecaster.git_storage import push_or_warn, sync
from forecaster.groundtrend import GroundTrend, ground_variable, render_md


def main() -> int:
    sync()
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="e.g. runs/iran_israel_war")
    ap.add_argument("variable_ids", nargs="*", help="explicit variable ids (e.g. V1 V3); default: all leverage=='high'")
    ap.add_argument("--fresh", action="store_true", help="ignore cached groundtrend.json, redo all")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    topic_path = os.path.join(args.run_dir, "topic.json")
    graph_path = os.path.join(args.run_dir, "decisiongraph.json")
    if not os.path.exists(graph_path):
        print(f"no decisiongraph.json in {args.run_dir} — run run_decisiongraph.py first")
        return 1

    graph = json.load(open(graph_path, encoding="utf-8"))
    topic_data = json.load(open(topic_path, encoding="utf-8")) if os.path.exists(topic_path) else {}
    topic = topic_data.get("topic", args.run_dir)
    all_analogies = {a["id"]: a for a in topic_data.get("analogies", [])}

    variables_by_id = {v["id"]: v for v in graph["variables"]}
    if args.variable_ids:
        target_ids = args.variable_ids
    else:
        target_ids = [v["id"] for v in graph["variables"] if v.get("leverage") == "high"]
    unknown = [vid for vid in target_ids if vid not in variables_by_id]
    if unknown:
        print(f"unknown variable id(s): {', '.join(unknown)} — available: {', '.join(variables_by_id)}")
        return 1

    out_json = os.path.join(args.run_dir, "groundtrend.json")
    out_md = os.path.join(args.run_dir, "groundtrend.md")

    done: dict[str, dict] = {}
    if not args.fresh and os.path.exists(out_json):
        prev = json.load(open(out_json, encoding="utf-8"))
        done = {x["variable_id"]: x for x in prev.get("trends", [])}

    todo = [vid for vid in target_ids if vid not in done]
    print(f"variable set ({len(target_ids)}): {', '.join(target_ids) or '(none — no leverage==high variables found)'}")
    print(f"to ground ({len(todo)}): {', '.join(todo) or '(none — all cached)'}\n")

    result: dict[str, dict] = dict(done)
    total_cost = 0.0

    def _dump() -> None:
        ordered = [result[vid] for vid in target_ids if vid in result]
        json.dump({"trends": ordered}, open(out_json, "w", encoding="utf-8"), indent=2)

    for i, vid in enumerate(todo, 1):
        variable = variables_by_id[vid]
        analogy_ids = variable.get("analogy_ids") or []
        analogies = [all_analogies[a] for a in analogy_ids if a in all_analogies] or list(all_analogies.values())
        print(f"[{i}/{len(todo)}] {vid} · {variable['name']} — web-grounded trend analysis "
              f"({len(analogies)} analogies, a few min)...")
        gt, cost = ground_variable(topic, variable, analogies)
        result[vid] = gt.model_dump()
        if cost:
            total_cost += cost
        _dump()
        wv = sum(1 for m in gt.metrics for p in m.points if p.grounding == "web_verified")
        print(f"      + {len(gt.metrics)} metrics, {wv} web-verified points, {gt.hard_or_soft}, conf {gt.confidence}")

    ordered_trends = [GroundTrend.model_validate(result[vid]) for vid in target_ids if vid in result]
    open(out_md, "w", encoding="utf-8").write(render_md(topic, ordered_trends))

    print(f"\n+ {len(ordered_trends)} variable(s) grounded; wrote {out_json} and {out_md}")
    if total_cost:
        print(f"  cost this run: ${total_cost:.2f}")
    push_or_warn(f"ground: {topic} ({len(ordered_trends)} variables)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
