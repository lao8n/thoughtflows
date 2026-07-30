"""Live web search for grounded LLM calls — a bring-your-own-search tool,
since DeepSeek (unlike Claude Code) has no hosted web-search tool of its
own. `llm.py` offers this as a `web_search` function tool whenever a call
is grounded; the model decides when to call it.

Uses Tavily (https://tavily.com) — picked for the plainest agent-facing
API (one POST, clean text snippets, no HTML to fetch/parse) and a free
tier generous enough for development. Swappable: anything that turns a
query into `[{title, url, content}, ...]` works here — Brave Search API
and Serper are the other common drop-in choices.
"""
from __future__ import annotations

import os

import requests

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
TAVILY_URL = "https://api.tavily.com/search"


def web_search(query: str, max_results: int = 5) -> list[dict]:
    """[{title, url, content}, ...] — content truncated per result so
    results stay cheap to feed back into the model. Returns a single
    explanatory result (not an exception) if no API key is configured, so
    a misconfigured deployment degrades to "search found nothing useful"
    rather than crashing every grounded call."""
    if not TAVILY_API_KEY:
        return [{"title": "", "url": "", "content": "web_search unavailable: TAVILY_API_KEY is not set"}]
    if not query:
        return []
    resp = requests.post(
        TAVILY_URL,
        json={"api_key": TAVILY_API_KEY, "query": query, "max_results": max_results},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    return [
        {"title": r.get("title", ""), "url": r.get("url", ""), "content": (r.get("content") or "")[:500]}
        for r in data.get("results", [])
    ]
