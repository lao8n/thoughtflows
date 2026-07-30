"""Matchers — route ONE new item against a POOL of existing structured items.

Input shape:  one new item (e.g. an event) + a pool of existing structured
              items (e.g. variables) to search over.
Output shape: zero-or-one pointer into that pool (which item it's relevant
              to, and how) — never new primitive content.

The pool is the composable knob. Today update.py's classify_event scopes the
pool to one topic's variables via `format_pool(variables, [...])`. A future
cross-topic version is the SAME function with the pool widened to every
topic's variables (each dict carrying a 'topic' key so a multi-topic pool
reads unambiguously) — nothing about the matching logic itself needs to
change, only what's passed in.
"""
from __future__ import annotations

from typing import Type, TypeVar

from pydantic import BaseModel

from ..llm import LLM

T = TypeVar("T", bound=BaseModel)


def format_pool(pool: list[dict], fields: list[str]) -> str:
    """Format a pool of candidate items (e.g. variables — possibly from many
    topics at once) into listing text for a matcher prompt. Each item shows
    `id`/`name` plus the given fields; a 'topic' key, if present, is shown as
    a prefix so a multi-topic pool still reads unambiguously."""
    lines = []
    for item in pool:
        prefix = f"[{item['topic']}] " if "topic" in item else ""
        lines.append(f"- {prefix}{item.get('id', '')} · {item.get('name', '')}")
        for f in fields:
            if f not in item:
                continue
            v = item[f]
            v_str = " | ".join(v) if isinstance(v, list) else str(v)
            lines.append(f"    {f}: {v_str}")
    return "\n".join(lines)


def match_one(llm: LLM, *, system: str, user: str, schema: Type[T]) -> tuple[T, float | None]:
    """One classification call: given a prompt already describing the new
    item and the candidate pool, return the validated match/routing result."""
    result = llm.parse(system=system, user=user, schema=schema)
    return result, llm.last_cost_usd
