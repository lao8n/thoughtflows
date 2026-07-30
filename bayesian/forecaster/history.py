"""Append-only history log — one file per topic, `runs/<topic>/history.jsonl`.

This is the calibration-log backbone (Roadmap item 1), and doubles as the
data source for the dashboard's time-series charts — the same underlying
need ("what did we believe, and when") serves both a future accuracy
metric and a present visualization.

Four kinds of entries, distinguished by `kind`:
  "signal_snapshot"   — a ForecastSignal's probability at a point in time,
                         written by decisiongraph.py (initial synthesis,
                         trigger="initial_synthesis") and update.py (a
                         revision, trigger="event:#E<id> <headline>").
  "market_comparison" — one routed-and-derived market comparison, written
                         by run_market_match.py.
  "resolution"         — whether a ForecastSignal's resolution_criteria has
                         actually come true, written by run_resolve.py. The
                         `probability` field is our LAST belief before this
                         check (not re-derived) — that's the number a Brier
                         score grades.
  "baseline"           — a naive single-prompt probability for the same
                         signal, written by run_baseline.py (Roadmap item
                         4) — no pipeline context at all. Graded against
                         the same resolution outcomes as the pipeline's
                         own probability, for a direct Brier comparison.

Plain append — never rewrites past entries. Logging starts from whenever
this was wired in; it does not retroactively backfill history for changes
that happened before it existed.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone


def append_history(run_dir: str, entry: dict) -> None:
    """Append one entry, stamping `timestamp` (UTC, ISO 8601) if not already set."""
    entry = dict(entry)
    entry.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
    path = os.path.join(run_dir, "history.jsonl")
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def load_history(run_dir: str) -> list[dict]:
    """All entries, oldest first. Empty list if no history yet."""
    path = os.path.join(run_dir, "history.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def log_signal_snapshots(run_dir: str, signals: list[dict], trigger: str) -> None:
    """Log every signal's current state in one call — used by decisiongraph.py
    (all signals, trigger='initial_synthesis') and update.py (just the
    signals that actually changed, trigger naming the event)."""
    for s in signals:
        append_history(run_dir, {
            "kind": "signal_snapshot",
            "signal_id": s["id"],
            "measures": s["measures"],
            "binary_question": s["binary_question"],
            "probability": s["probability"],
            "base_rate_probability": s.get("base_rate_probability"),
            "confidence": s.get("confidence"),
            "trigger": trigger,
        })


def latest_probability(run_dir: str, signal_id: str) -> float | None:
    """The most recent logged signal_snapshot probability for one signal —
    the belief a resolution check should grade, since resolving doesn't
    itself change what we believed right before it happened."""
    snapshots = [h for h in load_history(run_dir) if h["kind"] == "signal_snapshot" and h["signal_id"] == signal_id]
    if not snapshots:
        return None
    return sorted(snapshots, key=lambda h: h["timestamp"])[-1]["probability"]


def resolved_signal_ids(run_dir: str) -> set[str]:
    """Signal ids already logged as resolved=True — so run_resolve.py doesn't re-check them."""
    return {h["signal_id"] for h in load_history(run_dir)
            if h["kind"] == "resolution" and h.get("resolved")}


def log_resolution(run_dir: str, signal_id: str, binary_question: str, probability: float | None,
                   resolved: bool, outcome: bool, evidence: str, as_of: str) -> None:
    """Log one resolution check. `probability` is the last belief BEFORE this
    check (see `latest_probability`) — None if no snapshot was ever logged
    for this signal, in which case no Brier contribution is computable."""
    brier = (probability - (1.0 if outcome else 0.0)) ** 2 if (resolved and probability is not None) else None
    append_history(run_dir, {
        "kind": "resolution",
        "signal_id": signal_id,
        "binary_question": binary_question,
        "probability": probability,
        "resolved": resolved,
        "outcome": outcome if resolved else None,
        "brier": brier,
        "evidence": evidence,
        "as_of": as_of,
    })


def _latest_resolutions(run_dir: str) -> list[dict]:
    """One entry per signal_id — the LATEST logged resolution, not every
    one ever logged. A signal can legitimately be checked more than once
    (e.g. backfilled with a snapshot, then re-checked) — without this,
    every downstream Brier computation would silently double-count it."""
    by_signal: dict[str, dict] = {}
    for h in load_history(run_dir):
        if h["kind"] == "resolution" and h.get("resolved"):
            existing = by_signal.get(h["signal_id"])
            if existing is None or h["timestamp"] > existing["timestamp"]:
                by_signal[h["signal_id"]] = h
    return list(by_signal.values())


def compute_brier(run_dirs: list[str]) -> dict:
    """Brier score across every resolved signal with a gradeable probability,
    over the given topics. Lower is better; 0 is perfect, 0.25 is what a
    constant p=0.5 guess scores against a 50/50 base rate, 1.0 is maximally wrong."""
    rows = []
    for run_dir in run_dirs:
        for h in _latest_resolutions(run_dir):
            if h.get("brier") is not None:
                rows.append({**h, "topic_dir": os.path.basename(run_dir)})
    if not rows:
        return {"n": 0, "brier_score": None, "rows": []}
    return {"n": len(rows), "brier_score": sum(r["brier"] for r in rows) / len(rows), "rows": rows}


def log_baseline(run_dir: str, signal_id: str, binary_question: str, probability: float, rationale: str) -> None:
    """Log one naive single-prompt probability for one signal."""
    append_history(run_dir, {
        "kind": "baseline",
        "signal_id": signal_id,
        "binary_question": binary_question,
        "probability": probability,
        "rationale": rationale,
    })


def baselined_signal_ids(run_dir: str) -> set[str]:
    """Signal ids that already have a logged baseline — so run_baseline.py
    doesn't re-ask (and re-pay for) the same naive question by default."""
    return {h["signal_id"] for h in load_history(run_dir) if h["kind"] == "baseline"}


def latest_baseline(run_dir: str, signal_id: str) -> float | None:
    rows = [h for h in load_history(run_dir) if h["kind"] == "baseline" and h["signal_id"] == signal_id]
    if not rows:
        return None
    return sorted(rows, key=lambda h: h["timestamp"])[-1]["probability"]


def compute_baseline_brier(run_dirs: list[str]) -> dict:
    """Brier score for the NAIVE baseline, over the exact same resolved
    signals `compute_brier()` grades the pipeline against — a signal only
    contributes here if it's both resolved AND has a logged baseline, so
    the two scores are always comparing the same question set."""
    rows = []
    for run_dir in run_dirs:
        for r in _latest_resolutions(run_dir):
            bp = latest_baseline(run_dir, r["signal_id"])
            if bp is None:
                continue
            outcome = r["outcome"]
            rows.append({
                "topic_dir": os.path.basename(run_dir), "signal_id": r["signal_id"],
                "binary_question": r["binary_question"], "probability": bp, "outcome": outcome,
                "brier": (bp - (1.0 if outcome else 0.0)) ** 2,
            })
    if not rows:
        return {"n": 0, "brier_score": None, "rows": []}
    return {"n": len(rows), "brier_score": sum(x["brier"] for x in rows) / len(rows), "rows": rows}


def log_market_comparisons(run_dir: str, rows: list[dict]) -> None:
    """Log every routed-and-derived market comparison row from one run_market_match.py run."""
    for r in rows:
        append_history(run_dir, {
            "kind": "market_comparison",
            "market_id": r["market_id"],
            "market_question": r["market_question"],
            "variable_id": r["variable_id"],
            "our_probability": r["our_probability"],
            "confidence": r["confidence"],
            "market_probability": r["market_probability"],
            "edge": r["edge"],
        })
