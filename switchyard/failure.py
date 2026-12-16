# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a failed turn leaves done: the tool calls of the user's current message that already ran.

Nothing a turn did is undone when a later call of it fails, but Hermes reports only the
provider's error. The tap puts the turn's finished tool calls ahead of that error's message,
which Hermes shows under "Provider said:". Only tool names go in: the calls themselves are in
the chat already, and Hermes classifies an error by its message, so it must not carry the
calls' arbitrary text.

It also words why one tier call failed, which the monitor keeps on the call and on the tier's health.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

import httpx

from .settings import ROLES

# The error code of a turn that failed because its tiers did, after Switchyard's own retries of each.
TIERS_FAILED_CODE = "switchyard_models_failed"
_MAX_NAMES = 4
_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]")
_MAX_PROVIDER_MESSAGE = 300
_DETAIL_CHARS = 200
# A tier call that failed with one of these says the endpoint is down, refuses its credential, has
# no such model or is overloaded; any other 4xx is a problem with that one request.
_ENDPOINT_FAILURES = frozenset({401, 403, 404, 408, 429})
# An account that cannot pay, as cloud providers word it; a retry cannot clear any of these.
_NO_CREDIT_CODES = frozenset({
    "insufficient_quota", "insufficient_credits", "billing_not_active", "payment_required", "balance_depleted",
    "credit_balance_exhausted", "no_usable_credits",
})
_NO_CREDIT_WORDS = (
    "insufficient_quota", "exceeded your current quota", "insufficient credits", "insufficient balance",
    "credit balance", "credits exhausted", "no credits", "out of credits", "top up your credits",
    "payment required", "billing hard limit", "budget limit exceeded",
)


def annotates(status: int) -> bool:
    """Whether a failure with ``status`` is annotated. Hermes reads a 400's message length to tell a
    context overflow from a format error, so request errors are left as they are."""
    return status >= 500 or status in (401, 403, 429)


def provider_detail(content: bytes) -> str:
    """The provider's own error message from a refused request, shortened for one line."""
    try:
        body = json.loads(content)
        error = body.get("error") if isinstance(body, dict) else None
        text = (error.get("message") if isinstance(error, dict) else error) or body.get("message") or body.get("detail")
    except (ValueError, AttributeError, UnicodeDecodeError):
        text = content.decode("utf-8", errors="replace")
    text = " ".join(str(text or "").split())
    return text[:_DETAIL_CHARS] + ("..." if len(text) > _DETAIL_CHARS else "")


def endpoint_failure(status: int) -> bool:
    """Whether a tier call that ended with ``status`` says the tier's endpoint is failing."""
    return status >= 500 or status in _ENDPOINT_FAILURES


def http_cause(status: int, data: bytes) -> str:
    """Why a tier call failed, in a line: its HTTP status and what the server said."""
    detail = provider_detail(data) if data else ""
    return f"HTTP {status}: {detail}" if detail else f"HTTP {status}"


def _server(url: str) -> str:
    """``url``'s host and port, without any credential it carries."""
    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError:
        port = None
    host = parts.hostname or "the server"
    host = f"[{host}]" if ":" in host else host
    return f"{host}:{port}" if port else host


def unfinished_cause(url: str) -> str:
    """Why a tier stream that closed without its final event is not a whole answer."""
    return f"{_server(url)} ended the stream before the response finished"


def connection_cause(error: Exception, url: str) -> str:
    """Why a tier call got no complete response, in a line, naming the server it went to."""
    where = _server(url)
    if isinstance(error, httpx.ConnectTimeout):
        return f"connecting to {where} timed out"
    if isinstance(error, httpx.ConnectError):
        return f"could not connect to {where}"
    if isinstance(error, httpx.ReadTimeout):
        return f"{where} stopped sending"
    if isinstance(error, (httpx.RemoteProtocolError, httpx.ReadError)):
        return f"{where} closed the connection before the response finished"
    return f"{type(error).__name__} from {where}"


def out_of_credits(status: int, data: bytes) -> Optional[str]:
    """The provider's message when a failed call says its account has no credit left, else None."""
    if status not in (402, 403, 429):
        return None
    try:
        payload = json.loads(data)
    except (ValueError, UnicodeDecodeError):
        payload = None
    error = payload.get("error") if isinstance(payload, dict) else None
    error = error if isinstance(error, dict) else {}
    codes = {str(error.get(key) or "").lower() for key in ("code", "type")}
    message = str(error.get("message") or (data[:_MAX_PROVIDER_MESSAGE].decode("utf-8", "replace") if not error else ""))
    if status == 402 or codes & _NO_CREDIT_CODES or any(word in message.lower() for word in _NO_CREDIT_WORDS):
        return " ".join(message.split())[:_MAX_PROVIDER_MESSAGE] or "the account has no credit left"
    return None


def out_of_credits_message(no_credit: Mapping[str, str]) -> str:
    """What the chat shows ahead of the error when a turn failed after a tier refused for lack of credit;
    worded so Hermes classifies it as billing, which it does not retry. ``no_credit`` is ``{"tier", "message"}``,
    with ``tiers`` naming every tier that refused."""
    if len(set(no_credit.get("tiers") or ())) > 1:
        return ("Both of Switchyard's models, efficient and capable, are out of credits (insufficient_quota). "
                "Add credits or set other models with `hermes switchyard setup`.")
    role = ROLES.get(no_credit["tier"], no_credit["tier"])
    return (f"Switchyard's {role} model is out of credits (insufficient_quota), and no other model answered in "
            f"its place. Add credits or set another {role} model with `hermes switchyard setup`.")


def _items(body: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    items = body.get("messages")
    if not isinstance(items, list):
        items = body.get("input")
    return [item for item in items if isinstance(item, Mapping)] if isinstance(items, list) else []


def _calls_and_results(item: Mapping[str, Any]) -> Tuple[List[Tuple[str, str]], List[str]]:
    """``([(call id, tool name)], [ids of the results])`` one message or Responses item carries."""
    calls = [(str(call.get("id")), str((call.get("function") or {}).get("name") or ""))
             for call in item.get("tool_calls") or () if isinstance(call, Mapping)]
    results = [str(item.get("tool_call_id"))] if item.get("role") == "tool" else []
    if item.get("type") == "function_call":
        calls.append((str(item.get("call_id")), str(item.get("name") or "")))
    elif item.get("type") == "function_call_output":
        results.append(str(item.get("call_id")))
    content = item.get("content")
    for block in content if isinstance(content, list) else ():
        if not isinstance(block, Mapping):
            continue
        if block.get("type") == "tool_use":
            calls.append((str(block.get("id")), str(block.get("name") or "")))
        elif block.get("type") == "tool_result":
            results.append(str(block.get("tool_use_id")))
    return calls, results


def ran_this_turn(body: Mapping[str, Any]) -> List[str]:
    """Names of the tool calls since the latest user message that have a result, in order."""
    names: Dict[str, str] = {}
    results: List[str] = []
    for item in _items(body):
        calls, done = _calls_and_results(item)
        # Anthropic carries tool results as a user message; that continues the turn.
        if item.get("role") == "user" and not done:
            names, results = {}, []
            continue
        names.update(calls)
        results.extend(done)
    return [names[call_id] for call_id in results if call_id in names]


def note(body: Mapping[str, Any]) -> Optional[str]:
    """The sentence naming what already ran, or None when no tool call of the turn has."""
    ran = ran_this_turn(body)
    if not ran:
        return None
    counts = Counter(_UNSAFE_NAME.sub("", name) or "tool" for name in ran)
    named = [f"{name} ({count})" if count > 1 else name for name, count in counts.most_common(_MAX_NAMES)]
    more = len(counts) - len(named)
    listed = ", ".join(named) + (f" and {more} more" if more > 0 else "")
    steps = "1 tool call" if len(ran) == 1 else f"{len(ran)} tool calls"
    return f"Before this error, {steps} for this message had already run, and nothing was undone: {listed}."


def failing_message(failing: Mapping[str, str]) -> Optional[str]:
    """Why each tier failed the turn, as the chat shows it ahead of the error; ``failing`` is the
    monitor's ``tier_failures``."""
    lines = [f"{tier.capitalize()} model: {failing[tier].rstrip('.')}." for tier in ROLES if failing.get(tier)]
    if not lines:
        return None
    lead = "Both of Switchyard's models failed." if len(lines) > 1 else "Switchyard's model failed."
    return " ".join([lead, *lines])


def tiers_failed_display(message: str) -> str:
    """What Hermes tells the user about a turn :func:`failing_message` failed: that message, then what to do."""
    return (f"{message.strip()} Nothing answered, and retrying won't help until one of them is back: "
            "`hermes switchyard status` shows each model's state.")


def annotate(data: bytes, body: Mapping[str, Any], no_credit: Optional[Mapping[str, str]] = None,
             failing: Optional[Mapping[str, str]] = None) -> bytes:
    """``data``, a failed completion's JSON error, with :func:`note` ahead of its message, and a tier's
    lack of credit ahead of it too when that is what the turn ran into, quoting the provider unless the
    message already does. Otherwise each failing tier's error goes there, and the error's code becomes
    :data:`TIERS_FAILED_CODE`, which the plugin tells Hermes not to retry."""
    failed = failing_message(failing) if failing and not no_credit else None
    text = " ".join(part for part in (
        note(body), out_of_credits_message(no_credit) if no_credit else None, failed,
    ) if part) or None
    if text is None:
        return data
    try:
        payload = json.loads(data)
    except (ValueError, UnicodeDecodeError):
        return data
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return data
    message = error.get("message") if isinstance(error.get("message"), str) else ""
    if no_credit and no_credit["message"] not in message:
        text = f"{text} Its provider said: {no_credit['message']}"
    # Switchyard's own message is the last provider's raw error body, which ``failed`` already quotes.
    error["message"] = f"{text} {message}" if message and not failed else text
    if failed:
        error["code"] = TIERS_FAILED_CODE
    return json.dumps(payload).encode()
