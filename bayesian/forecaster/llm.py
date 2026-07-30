"""LLM layer for the bayesian pipeline, driven through OpenRouter's OpenAI-
compatible chat API (routed to a DeepSeek model by default). A real API
key, not an interactive CLI login — this is what makes the pipeline
runnable headless (cron, Cloud Run, etc.), which is the whole point of
this migration off the Claude Agent SDK.

Same public interface as before (`LLM(model).parse(system, user, schema,
tools=...)` -> validated instance, cost in `.last_cost_usd`), so every
call site in explore.py / decisiongraph.py / update.py / market.py /
groundtrend.py / resolve.py needed zero changes — only this file and
search.py (the new WebSearch replacement) changed.

Two things a provider reached through this generic chat-completions shape
doesn't give you natively, both worked around here rather than assumed
away:
  1. No structured-output mode -> `schema` is enforced by FORCING a single
     tool call (`submit_result`) whose parameters ARE the schema.
  2. No hosted web-search tool -> when `tools` is truthy, a `web_search`
     tool (backed by search.py's Tavily call) is offered alongside
     submit_result; the model can call it across several turns before
     being forced to submit on the final one.

Cost tracking: rather than maintain a per-model price table (brittle, and
OpenRouter can route to any of hundreds of models), every call asks
OpenRouter to return the actual USD cost via `extra_body={"usage":
{"include": True}}` — `resp.usage.cost` is read directly, no guessing.
"""
from __future__ import annotations

import json
import os
import time
from datetime import date
from typing import Any, Type, TypeVar

from openai import OpenAI
from pydantic import BaseModel

from .search import web_search

OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
# Optional, only used for OpenRouter's attribution headers (affects nothing
# functionally) — https://openrouter.ai/docs -> "Provisioning API Keys".
OPENROUTER_SITE_URL = os.getenv("OPENROUTER_SITE_URL", "")
OPENROUTER_APP_NAME = os.getenv("OPENROUTER_APP_NAME", "bayesian-forecaster")

# Model tiering: FAST mines at high volume (explore), DEEP does the
# decision-graph / update synthesis calls. Both default to the same
# OpenRouter-hosted DeepSeek model — check openrouter.ai/models for the
# current exact slug (these are occasionally renamed/versioned) and
# override via BAYESIAN_FAST_MODEL / BAYESIAN_DEEP_MODEL if it's changed,
# or to point the deep tier at a reasoning model instead.
DEFAULT_MODEL = os.getenv("BAYESIAN_MODEL", "deepseek/deepseek-chat")
FAST_MODEL = os.getenv("BAYESIAN_FAST_MODEL", "deepseek/deepseek-chat")
DEEP_MODEL = os.getenv("BAYESIAN_DEEP_MODEL", "deepseek/deepseek-chat")

SUBMIT_TOOL_NAME = "submit_result"
SEARCH_TOOL_NAME = "web_search"

T = TypeVar("T", bound=BaseModel)


def _json_schema(model: Type[BaseModel]) -> dict[str, Any]:
    """Pydantic -> a tool-parameters-compatible JSON schema (every object
    needs additionalProperties:false; Pydantic omits it by default)."""
    schema = model.model_json_schema()
    _force_no_additional(schema)
    return schema


def _force_no_additional(node: Any) -> None:
    if isinstance(node, dict):
        if node.get("type") == "object" and "additionalProperties" not in node:
            node["additionalProperties"] = False
        for v in node.values():
            _force_no_additional(v)
    elif isinstance(node, list):
        for v in node:
            _force_no_additional(v)


def _submit_tool(schema: Type[BaseModel]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": SUBMIT_TOOL_NAME,
            "description": "Submit the final structured result. Call this once, when you are done.",
            "parameters": _json_schema(schema),
        },
    }


_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": SEARCH_TOOL_NAME,
        "description": "Search the live web. Use this to find real, current, dated facts — "
                       "do not rely on memory for anything time-sensitive.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


class LLM:
    def __init__(self, model: str | None = None) -> None:
        self.model = model or DEFAULT_MODEL
        self.last_cost_usd: float | None = None
        default_headers = {"X-Title": OPENROUTER_APP_NAME}
        if OPENROUTER_SITE_URL:
            default_headers["HTTP-Referer"] = OPENROUTER_SITE_URL
        self._client = OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL,
                              default_headers=default_headers)

    def parse(self, *, system: str, user: str, schema: Type[T], retries: int = 2,
              tools: list[str] | None = None, max_turns: int = 8,
              call_timeout: int = 600, max_buffer_size: int | None = None) -> T:
        """One structured-output call. Returns a validated `schema` instance.

        `tools` truthy -> grounded: a web_search tool is offered alongside
        submit_result, and the model can call it across several turns.
        `max_buffer_size` is accepted only for call-site compatibility with
        the previous SDK-backed version; unused here.
        """
        last: Exception | None = None
        for attempt in range(retries + 1):
            try:
                return self._parse(system=system, user=user, schema=schema,
                                   grounded=bool(tools), max_turns=max_turns,
                                   call_timeout=call_timeout)
            except Exception as e:  # transient API/rate-limit hiccups
                last = e
                if attempt < retries:
                    time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"LLM.parse failed after {retries + 1} attempts: {last}")

    def _parse(self, *, system: str, user: str, schema: Type[T], grounded: bool,
              max_turns: int, call_timeout: int) -> T:
        tools_spec = [_submit_tool(schema)] + ([_SEARCH_TOOL] if grounded else [])
        # Claude Code's SDK implicitly told the model the real current date;
        # a raw chat-completions call gets nothing unless we say so, and
        # without it the model reasons about deadlines/dates using whatever
        # date its training data makes most likely — including dates already
        # in the past. Every call goes through here, so this is the one
        # place this needs fixing, not every system prompt individually.
        dated_system = f"{system}\n\nToday's actual date is {date.today().isoformat()}. Reason about all dates and deadlines relative to this real date, not any date your training might suggest."
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": dated_system},
            {"role": "user", "content": user},
        ]
        total_cost = 0.0

        for turn in range(max_turns):
            force_final = (not grounded) or turn == max_turns - 1
            resp = self._client.chat.completions.create(
                model=self.model, messages=messages, tools=tools_spec,
                tool_choice=({"type": "function", "function": {"name": SUBMIT_TOOL_NAME}}
                            if force_final else "auto"),
                timeout=call_timeout,
                extra_body={"usage": {"include": True}},
            )
            total_cost += self._cost(resp.usage)
            msg = resp.choices[0].message

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": msg.content}
            if msg.tool_calls:
                assistant_msg["tool_calls"] = [tc.model_dump() for tc in msg.tool_calls]
            messages.append(assistant_msg)

            if not msg.tool_calls:
                messages.append({"role": "user",
                                 "content": f"Call {SUBMIT_TOOL_NAME} with your final structured answer."})
                continue

            submitted_args: str | None = None
            for call in msg.tool_calls:
                if call.function.name == SUBMIT_TOOL_NAME:
                    submitted_args = call.function.arguments
                elif call.function.name == SEARCH_TOOL_NAME:
                    args = json.loads(call.function.arguments)
                    results = web_search(args.get("query", ""))
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(results)})

            if submitted_args is not None:
                self.last_cost_usd = total_cost
                return schema.model_validate(json.loads(submitted_args))

        self.last_cost_usd = total_cost
        raise RuntimeError(f"LLM.parse: model never called {SUBMIT_TOOL_NAME} within {max_turns} turns")

    def _cost(self, usage: Any) -> float:
        """OpenRouter reports the actual USD cost on `usage.cost` when the
        request asks for it (see `extra_body` above) — no per-model price
        table to keep in sync. Falls back to 0.0 (rather than guessing) if
        a provider/response doesn't include it."""
        if usage is None:
            return 0.0
        return float(getattr(usage, "cost", None) or 0.0)
