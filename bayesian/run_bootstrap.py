#!/usr/bin/env python3
"""CLI: bootstrap a brand-new topic end to end in one call.

    python run_bootstrap.py "Iran-Israel war"
    python run_bootstrap.py "Iran-Israel war" --skip-ground --skip-market-match

Chains the stages you'd otherwise run by hand, in the only order that's
logically valid (you can't ground a variable before synthesis has decided
it's decisive; you can't route markets before variables exist):

    run_explore.py -> run_decisiongraph.py -> run_ground.py -> run_market_match.py

Each stage still writes its own files exactly as its standalone CLI does
(topic.json/.md, decisiongraph.json/.md, groundtrend.json/.md,
market_comparison.json/.md) and pushes to the git-backed `runs/` repo
after EACH stage, not just once at the end — a multi-stage run is the
slowest, most timeout-prone thing this pipeline does, so a failure partway
through (e.g. run_ground.py's few-minutes-per-variable calls) still leaves
everything up to that point committed and pushed, not lost.

Resumable in the same sense as the underlying scripts: if `run_dir`
already has a `decisiongraph.json`, decision-graph synthesis is skipped
and this proceeds straight to grounding/market-matching — re-running
`run_bootstrap.py` on a topic that's partway done just fills in what's
missing, it doesn't redo completed stages.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from dotenv import load_dotenv

load_dotenv()  # before any forecaster import, so OPENROUTER_API_KEY etc. are set when llm.py's module-level constants are read

from forecaster.decisiongraph import render_md as render_decisiongraph_md
from forecaster.decisiongraph import synthesize
from forecaster.explore import run as run_explore
from forecaster.git_storage import push_or_warn, sync
from forecaster.groundtrend import GroundTrend, ground_variable
from forecaster.groundtrend import render_md as render_groundtrend_md
from forecaster.history import log_market_comparisons, log_signal_snapshots
from forecaster.market import derive_signal_for_market, fetch_manifold_markets, route_markets_to_variables
from forecaster.store import slugify
from run_market_match import render_md as render_market_md


def main() -> int:
    sync()
    ap = argparse.ArgumentParser(description="Bootstrap a new topic: explore -> decisiongraph -> ground -> market-match.")
    ap.add_argument("topic", help="The topic to explore, e.g. 'Iran-Israel war'")
    ap.add_argument("--out", default=None, help="output dir (default: runs/<slugified-topic>)")
    ap.add_argument("--max-rounds", type=int, default=20)
    ap.add_argument("--analogy-rounds", type=int, default=12)
    ap.add_argument("--event-rounds", type=int, default=8)
    ap.add_argument("--grounded-events", action="store_true", help="Level-1 light grounding during explore")
    ap.add_argument("--market-term", default=None, help="search term for market-matching (default: the topic string)")
    ap.add_argument("--skip-ground", action="store_true")
    ap.add_argument("--skip-market-match", action="store_true")
    ap.add_argument("--model", default=None, help="override both fast and deep models for every stage")
    args = ap.parse_args()

    run_dir = args.out or os.path.join("runs", slugify(args.topic))
    topic_path = os.path.join(run_dir, "topic.json")
    graph_path = os.path.join(run_dir, "decisiongraph.json")

    print(f"=== bootstrap: {args.topic} ===\nrun_dir: {run_dir}\n")

    # --- Stage 1: explore ---------------------------------------------
    if os.path.exists(topic_path):
        print("[1/4] explore — topic.json already exists, skipping (delete it to force a redo)")
    else:
        print("[1/4] explore — mining notes, analogies, events...")
        run_explore(
            args.topic, max_rounds=args.max_rounds, analogy_rounds=args.analogy_rounds,
            event_rounds=args.event_rounds, grounded_events_phase=args.grounded_events,
            model=args.model, outdir=run_dir,
        )
        push_or_warn(f"bootstrap[explore]: {args.topic}")
    print()

    # --- Stage 2: decision graph ----------------------------------------
    if os.path.exists(graph_path):
        print("[2/4] decisiongraph — already exists, skipping (delete it to force a redo)")
        graph = json.load(open(graph_path, encoding="utf-8"))
    else:
        print("[2/4] decisiongraph — synthesizing (deep model call, a few minutes)...")
        data = json.load(open(topic_path, encoding="utf-8"))
        g, cost = synthesize(args.topic, data, model=args.model)
        graph = g.model_dump()
        json.dump(graph, open(graph_path, "w", encoding="utf-8"), indent=2)
        open(os.path.join(run_dir, "decisiongraph.md"), "w", encoding="utf-8").write(
            render_decisiongraph_md(args.topic, g)
        )
        log_signal_snapshots(run_dir, [s.model_dump() for s in g.forecast_signals], trigger="bootstrap:initial_synthesis")
        print(f"      + {len(g.variables)} variables, {len(g.edges)} edges, {len(g.forecast_signals)} forecast signals"
              + (f" (${cost:.2f})" if cost else ""))
        push_or_warn(f"bootstrap[decisiongraph]: {args.topic}")
    print()

    # --- Stage 3: deep grounding (leverage=='high' variables only) -----
    if args.skip_ground:
        print("[3/4] ground — skipped (--skip-ground)")
    else:
        variables_by_id = {v["id"]: v for v in graph["variables"]}
        target_ids = [v["id"] for v in graph["variables"] if v.get("leverage") == "high"]
        ground_json = os.path.join(run_dir, "groundtrend.json")
        done_ids: set[str] = set()
        if os.path.exists(ground_json):
            done_ids = {t["variable_id"] for t in json.load(open(ground_json, encoding="utf-8")).get("trends", [])}
        todo_ids = [vid for vid in target_ids if vid not in done_ids]
        if not target_ids:
            print("[3/4] ground — no leverage=='high' variables, nothing to ground")
        elif not todo_ids:
            print(f"[3/4] ground — all {len(target_ids)} high-leverage variable(s) already grounded, skipping")
        else:
            print(f"[3/4] ground — {len(todo_ids)}/{len(target_ids)} high-leverage variable(s) to ground...")
            topic_data = json.load(open(topic_path, encoding="utf-8"))
            all_analogies = {a["id"]: a for a in topic_data.get("analogies", [])}
            existing = json.load(open(ground_json, encoding="utf-8")).get("trends", []) if os.path.exists(ground_json) else []
            result_by_id = {t["variable_id"]: t for t in existing}
            ground_cost = 0.0
            for i, vid in enumerate(todo_ids, 1):
                variable = variables_by_id[vid]
                analogy_ids = variable.get("analogy_ids") or []
                analogies = [all_analogies[a] for a in analogy_ids if a in all_analogies] or list(all_analogies.values())
                print(f"      [{i}/{len(todo_ids)}] {vid} · {variable['name']}...")
                gt, cost = ground_variable(args.topic, variable, analogies, model=args.model)
                ground_cost += cost or 0.0
                result_by_id[vid] = gt.model_dump()
                json.dump({"trends": [result_by_id[v] for v in target_ids if v in result_by_id]},
                          open(ground_json, "w", encoding="utf-8"), indent=2)
                push_or_warn(f"bootstrap[ground]: {args.topic} {vid}")
            ordered = [GroundTrend.model_validate(result_by_id[v]) for v in target_ids if v in result_by_id]
            open(os.path.join(run_dir, "groundtrend.md"), "w", encoding="utf-8").write(
                render_groundtrend_md(args.topic, ordered)
            )
            print(f"      ground stage cost: ${ground_cost:.2f}")
            push_or_warn(f"bootstrap[ground]: {args.topic} (final render)")
    print()

    # --- Stage 4: market matching ---------------------------------------
    if args.skip_market_match:
        print("[4/4] market-match — skipped (--skip-market-match)")
    else:
        term = args.market_term or args.topic
        print(f"[4/4] market-match — fetching Manifold markets for \"{term}\"...")
        markets = fetch_manifold_markets(term)
        if not markets:
            print("      no markets found — nothing to compare")
        else:
            variables = graph["variables"]
            signals = graph["forecast_signals"]
            routing, cost1 = route_markets_to_variables(args.topic, markets, variables, signals=signals, model=args.model)
            markets_by_id = {m["id"]: m for m in markets}
            variables_by_id = {v["id"]: v for v in variables}
            topic_data = json.load(open(topic_path, encoding="utf-8"))
            rows, unrouted = [], []
            for r in routing.routings:
                market = markets_by_id.get(r.market_id)
                if market is None:
                    continue
                if not r.relevant or r.variable_id not in variables_by_id:
                    unrouted.append({"market_id": r.market_id, "rationale": r.rationale})
                    continue
                variable = variables_by_id[r.variable_id]
                derived, cost2 = derive_signal_for_market(args.topic, market, variable, topic_data, model=args.model)
                market_p = market.get("probability")
                edge = (derived.probability - market_p) if market_p is not None else None
                rows.append({
                    "market_id": r.market_id, "market_question": market["name"], "market_url": market.get("url", ""),
                    "market_probability": market_p, "variable_id": r.variable_id, "routing_rationale": r.rationale,
                    "base_rate_probability": derived.base_rate_probability, "adjustment_rationale": derived.adjustment_rationale,
                    "our_probability": derived.probability, "confidence": derived.confidence,
                    "theory_basis": derived.theory_basis, "edge": edge,
                })
            out_json = os.path.join(run_dir, "market_comparison.json")
            out_md = os.path.join(run_dir, "market_comparison.md")
            json.dump({"term": term, "rows": rows, "unrouted": unrouted}, open(out_json, "w", encoding="utf-8"), indent=2)
            open(out_md, "w", encoding="utf-8").write(render_market_md(args.topic, term, rows, unrouted))
            if rows:
                log_market_comparisons(run_dir, rows)
            print(f"      + {len(rows)}/{len(markets)} market(s) routed and independently derived")
            push_or_warn(f"bootstrap[market_match]: {args.topic} \"{term}\"")

    print(f"\n=== bootstrap complete: {run_dir} ===")
    print("(read-only where it matters — no trade placed, no automatic execution.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
