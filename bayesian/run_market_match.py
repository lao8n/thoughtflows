#!/usr/bin/env python3
"""CLI: question-first market comparison.

    python run_market_match.py runs/iran_israel_war
    python run_market_match.py runs/iran_israel_war --term "Iran nuclear"
    python run_market_match.py runs/iran_israel_war --real-money-only

For each REAL Manifold market found, routes it to the most relevant variable
in our decision graph, then derives an INDEPENDENT probability for that
market's exact question — grounded in our own notes/analogies/events, never
looking at the market's own price while deriving. Only after deriving do we
compare. See ARCHITECTURE.md -> "Market comparison" for why the market's
price must never leak into the derivation step.

READ-ONLY. No trade placed, no account or API key needed (Manifold's
search is public).

Writes:
    <run-dir>/market_comparison.json
    <run-dir>/market_comparison.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from dotenv import load_dotenv

load_dotenv()  # before any forecaster import, so OPENROUTER_API_KEY etc. are set when llm.py's module-level constants are read

from forecaster.git_storage import push_or_warn, sync
from forecaster.history import log_market_comparisons
from forecaster.market import derive_signal_for_market, fetch_manifold_markets, route_markets_to_variables


def render_md(topic: str, term: str, rows: list[dict], unrouted: list[dict]) -> str:
    L = [f"# {topic} — Market comparison (read-only, question-first)\n",
         f"*Searched Manifold for \"{term}\". For each relevant market, we derived our OWN probability "
         "independently, without seeing the market's price, then compared. No trades placed.*\n"]
    if not rows:
        L.append("No fetched market routed to any variable we track closely enough to derive a comparable probability.")
    else:
        L.append("| Market | Variable | Our P (conf) | Market P | Edge | Link |")
        L.append("|---|---|---|---|---|---|")
        for r in rows:
            edge_str = f"{r['edge']:+.2f}" if r["edge"] is not None else "n/a"
            L.append(f"| {r['market_id']} | {r['variable_id']} | {r['our_probability']:g} "
                     f"({r['confidence']}) | {r['market_probability']} | {edge_str} | "
                     f"[link]({r['market_url']}) |")
        L.append("\n## Detail\n")
        for r in rows:
            edge_str = f"{r['edge']:+.2f}" if r["edge"] is not None else "n/a"
            L.append(f"### {r['market_id']} — {r['market_question']}")
            L.append(f"- routed to **{r['variable_id']}** ({r['routing_rationale']})")
            L.append(f"- base rate {r['base_rate_probability']:g} -> adjustment: {r['adjustment_rationale']}")
            L.append(f"- our P = **{r['our_probability']:g}** (confidence: {r['confidence']}) vs. "
                     f"market P = **{r['market_probability']}** (edge: {edge_str})")
            L.append("")
    if unrouted:
        L.append(f"\n## Not routed to any variable ({len(unrouted)})\n")
        for u in unrouted:
            L.append(f"- {u['market_id']}: {u['rationale']}")
    return "\n".join(L)


def main() -> int:
    sync()
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="e.g. runs/iran_israel_war")
    ap.add_argument("--term", default=None, help="search term (default: the topic string)")
    ap.add_argument("--limit", type=int, default=20, help="max Manifold markets to fetch")
    ap.add_argument("--real-money-only", action="store_true", help="only consider CASH (real-money) markets")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    topic_path = os.path.join(args.run_dir, "topic.json")
    graph_path = os.path.join(args.run_dir, "decisiongraph.json")
    if not os.path.exists(graph_path) or not os.path.exists(topic_path):
        print(f"need both topic.json and decisiongraph.json in {args.run_dir} — "
              f"run run_explore.py then run_decisiongraph.py first")
        return 1

    graph = json.load(open(graph_path, encoding="utf-8"))
    topic_data = json.load(open(topic_path, encoding="utf-8"))
    topic = topic_data.get("topic", args.run_dir)
    term = args.term or topic

    print(f"=== {topic} — market comparison (question-first) ===")
    print(f"fetching Manifold markets for: \"{term}\"...")
    markets = fetch_manifold_markets(term, limit=args.limit, real_money_only=args.real_money_only)
    print(f"  found {len(markets)} open, unresolved market(s)")
    if not markets:
        print("no markets found — nothing to compare")
        return 0

    variables = graph["variables"]
    signals = graph["forecast_signals"]
    print(f"routing against {len(variables)} of our variables ({len(signals)} tracked questions)...")
    routing, cost1 = route_markets_to_variables(topic, markets, variables, signals=signals, model=args.model)
    total_cost = cost1 or 0.0

    markets_by_id = {m["id"]: m for m in markets}
    variables_by_id = {v["id"]: v for v in variables}
    rows, unrouted = [], []

    for r in routing.routings:
        market = markets_by_id.get(r.market_id)
        if market is None:
            continue
        if not r.relevant or r.variable_id not in variables_by_id:
            unrouted.append({"market_id": r.market_id, "rationale": r.rationale})
            continue
        variable = variables_by_id[r.variable_id]
        print(f"  [{r.market_id}] routed to {r.variable_id} — deriving independent probability...")
        derived, cost2 = derive_signal_for_market(topic, market, variable, topic_data, model=args.model)
        total_cost += cost2 or 0.0
        market_p = market.get("probability")
        edge = (derived.probability - market_p) if market_p is not None else None
        rows.append({
            "market_id": r.market_id, "market_question": market["name"], "market_url": market.get("url", ""),
            "market_probability": market_p, "variable_id": r.variable_id, "routing_rationale": r.rationale,
            "base_rate_probability": derived.base_rate_probability, "adjustment_rationale": derived.adjustment_rationale,
            "our_probability": derived.probability, "confidence": derived.confidence,
            "theory_basis": derived.theory_basis, "edge": edge,
        })

    out_json = os.path.join(args.run_dir, "market_comparison.json")
    out_md = os.path.join(args.run_dir, "market_comparison.md")
    json.dump({"term": term, "rows": rows, "unrouted": unrouted}, open(out_json, "w", encoding="utf-8"), indent=2)
    open(out_md, "w", encoding="utf-8").write(render_md(topic, term, rows, unrouted))
    if rows:
        log_market_comparisons(args.run_dir, rows)

    print(f"\n+ {len(rows)}/{len(markets)} market(s) routed and independently derived:")
    for r in rows:
        edge_str = f"{r['edge']:+.2f}" if r["edge"] is not None else "n/a"
        print(f"    {r['market_id']} ({r['variable_id']}): ours={r['our_probability']:g} "
              f"({r['confidence']}) theirs={r['market_probability']} edge={edge_str}")
    print(f"  {len(unrouted)} market(s) not routed to any variable we track")
    if total_cost:
        print(f"  cost: ${total_cost:.2f}")
    print(f"  wrote {out_json}")
    print(f"  wrote {out_md}")
    print("\n(read-only — no trade placed.)")
    push_or_warn(f"market_match: {topic} \"{term}\" ({len(rows)} routed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
