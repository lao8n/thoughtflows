"""Dashboard generation — read-only visualization over history.jsonl.

No execution, no trading logic here — this module only renders what
already happened (probability moves, market comparisons) so a human can
look at it and decide. Two views:

  1. Probability-over-time per ForecastSignal — a line per signal, one
     chart per topic, annotated with what triggered each move (initial
     synthesis, or a specific event).
  2. Edge vs. confidence scatter, across all logged market comparisons —
     the "where's a good time to look closer" view: big edge AND high
     confidence is the top-right/most-prominent quadrant; big edge with
     low confidence is a trap, not a signal.

Static Markdown + PNG, consistent with every other output in this project
(topic.md, decisiongraph.md, groundtrend.md) — no web server.
"""
from __future__ import annotations

import os
from datetime import datetime

import matplotlib
matplotlib.use("Agg")  # no display needed, just write PNGs
import matplotlib.pyplot as plt

from .history import load_history

CONFIDENCE_Y = {"low": 1, "medium": 2, "high": 3}


def _parse_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


def render_probability_chart(run_dir: str, topic: str, out_path: str) -> tuple[str | None, list[dict]]:
    """One chart, all of this topic's signals as separate lines. Returns
    (png path or None if nothing to plot, the raw snapshot rows used —
    for the companion trigger table)."""
    history = [h for h in load_history(run_dir) if h["kind"] == "signal_snapshot"]
    if not history:
        return None, []

    by_signal: dict[str, list[dict]] = {}
    for h in history:
        by_signal.setdefault(h["signal_id"], []).append(h)
    for rows in by_signal.values():
        rows.sort(key=lambda r: r["timestamp"])

    fig, ax = plt.subplots(figsize=(9, 5))
    for signal_id, rows in sorted(by_signal.items()):
        xs = [_parse_ts(r["timestamp"]) for r in rows]
        ys = [r["probability"] for r in rows]
        ax.plot(xs, ys, marker="o", label=signal_id)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability")
    ax.set_title(f"{topic} — probability over time")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path, history


def render_edge_confidence_scatter(run_dirs: list[str], out_path: str) -> tuple[str | None, list[dict]]:
    """One scatter across ALL given topics' logged market comparisons —
    edge (x) vs. confidence (y, jittered slightly so overlapping points are
    visible), point size scales with |edge|. Returns (png path or None,
    the rows plotted)."""
    rows = []
    for run_dir in run_dirs:
        for h in load_history(run_dir):
            if h["kind"] == "market_comparison" and h.get("edge") is not None:
                rows.append({**h, "topic_dir": os.path.basename(run_dir)})
    if not rows:
        return None, []

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, r in enumerate(rows):
        y = CONFIDENCE_Y.get(r["confidence"], 2) + (i % 3 - 1) * 0.08  # small jitter to separate overlaps
        size = 80 + 400 * abs(r["edge"])
        color = "tab:green" if r["edge"] > 0 else "tab:red"
        ax.scatter(r["edge"], y, s=size, color=color, alpha=0.6, edgecolors="black", linewidths=0.5)
        ax.annotate(f"{r['topic_dir']}/{r['variable_id']}", (r["edge"], y),
                    fontsize=7, xytext=(5, 3), textcoords="offset points")
    ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_yticks([1, 2, 3])
    ax.set_yticklabels(["low", "medium", "high"])
    ax.set_ylabel("Our confidence")
    ax.set_xlabel("Edge (our probability - market probability)")
    ax.set_title("Edge vs. conviction — top-right/prominent = worth a closer look")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path, rows


def render_dashboard_md(topic: str, prob_chart: str | None, prob_rows: list[dict],
                        scatter_chart: str | None, scatter_rows: list[dict]) -> str:
    L = [f"# {topic} — dashboard\n",
         "*Read-only. No execution — this is a visualization of what already happened, "
         "for a human to decide what (if anything) to act on.*\n"]
    if prob_chart:
        L.append(f"## Probability over time\n")
        L.append(f"![probability over time]({os.path.basename(prob_chart)})\n")
        L.append("| when | signal | probability | confidence | trigger |")
        L.append("|---|---|---|---|---|")
        for r in sorted(prob_rows, key=lambda r: r["timestamp"]):
            L.append(f"| {r['timestamp'][:19]} | {r['signal_id']} | {r['probability']:g} | "
                     f"{r.get('confidence', 'n/a')} | {r['trigger']} |")
        L.append("")
    else:
        L.append("No probability history logged yet for this topic.\n")

    if scatter_chart:
        L.append("## Edge vs. conviction (all topics)\n")
        L.append(f"![edge vs conviction]({os.path.basename(scatter_chart)})\n")
        L.append("| topic | variable | market | our P (conf) | market P | edge |")
        L.append("|---|---|---|---|---|---|")
        for r in sorted(scatter_rows, key=lambda r: -abs(r["edge"])):
            L.append(f"| {r['topic_dir']} | {r['variable_id']} | {r['market_question'][:60]} | "
                     f"{r['our_probability']:g} ({r['confidence']}) | {r['market_probability']:g} | "
                     f"{r['edge']:+.2f} |")
        L.append("")
    else:
        L.append("No market comparisons logged yet.\n")
    return "\n".join(L)
