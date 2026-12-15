# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The efficient model's thinking, shown while VGR checks its draft.

VGR buffers the efficient model's whole draft before it decides, so with a thinking model Hermes has
nothing to show until the checks finish. For an active VGR preset, the tap relays the leading reasoning
of a streamed Chat Completions request's first draft as the model produces it; the draft's text and tool
calls wait for VGR. A served draft is replayed without the reasoning already shown. Once anything is
shown the reply is HTTP 200, so a later failure ends the stream with an error event whose ``code`` is
the status, which Hermes reads as that status.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from typing import Any, Dict, Iterable, Iterator, Mapping, Optional

from . import escalation

# How long the relayed stream may go quiet, as VGR checks the draft, before an empty chunk keeps it open.
KEEPALIVE_S = 10.0
FELL_BACK = ("The capable model did not answer, so the efficient model's answer follows. "
             "VGR did not check it.")
RETRIED = "VGR's checks sent the draft back, and the efficient model tried again with their feedback."


def _chunk(data: bytes) -> bytes:
    return f"{len(data):x}\r\n".encode() + data + b"\r\n"


def _line(text: str) -> str:
    return f"\n\n--- {text.rstrip('.')}. ---\n\n"


class Live:
    """One streamed front request's relay: opens Hermes's stream at the draft's first reasoning delta.

    Every write to Hermes goes through here, as whole SSE events under one lock, so the draft's
    thinking, the keepalives, the notes and Switchyard's answer never interleave mid-event.
    """

    def __init__(self, handler: Any, model: Any) -> None:
        self._handler = handler
        self._model = str(model or "")
        self._lock = threading.Lock()
        self._id = f"chatcmpl-switchyard-{secrets.token_hex(8)}"
        self._created = int(time.time())
        self._claimed = False
        self._drafting = True
        self._last_write = time.monotonic()
        self._done = threading.Event()
        self.shown = ""
        self.opened = False
        self.broken = False
        self.ended = False
        self.escalated = False

    def claim(self) -> bool:
        """Whether a local draft call may relay its reasoning: only the request's first draft does, so a
        draft retried with the checks' feedback stays unseen until VGR serves it."""
        with self._lock:
            if self._claimed or not self._drafting:
                return False
            self._claimed = True
            return True

    def relay(self, text: str) -> None:
        """Send one piece of the draft's leading reasoning, opening the stream on the first."""
        with self._lock:
            if not self._drafting or self.broken or self.ended:
                return
            if not self.opened:
                self._open()
            self._event({"role": "assistant", "reasoning_content": text} if not self.shown
                        else {"reasoning_content": text})
            self.shown += text

    def escalate(self, change: Mapping[str, Any]) -> None:
        """End the draft's relay, and when it showed anything, say that the capable model takes over."""
        with self._lock:
            self._drafting = False
            if not self.opened or self.escalated or self.broken or self.ended:
                return
            self.escalated = True
            self._event({"reasoning_content": _line(escalation.notice_text(change))})

    def take_over(self) -> bool:
        """End the draft's relay; whether Switchyard's answer must follow on the stream already open."""
        with self._lock:
            self._drafting = False
            return self.opened

    def note(self, text: str) -> None:
        """Add a line to the thinking shown, between two of Switchyard's events."""
        with self._lock:
            self._event({"reasoning_content": _line(text)})

    def send(self, event: bytes) -> None:
        """Forward one whole SSE event of Switchyard's answer."""
        with self._lock:
            self._write(event)

    def fail(self, status: int, data: bytes) -> None:
        """End the open stream with Switchyard's error, as an OpenAI stream reports one. Hermes reads a
        numeric ``code`` in it as the HTTP status, so that replaces a symbolic code, kept as the type."""
        try:
            parsed = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            parsed = None
        error = parsed.get("error") if isinstance(parsed, dict) else None
        if isinstance(error, str):
            error = {"message": error}
        if not isinstance(error, dict):
            error = {"message": f"Switchyard answered HTTP {status}"}
        code = error.get("code")
        error = {**error, "code": status}
        if code and not error.get("type"):
            error["type"] = code
        with self._lock:
            self._write(f"data: {json.dumps({'error': error})}\n\n".encode())
            self._end()

    def end(self) -> None:
        with self._lock:
            self._end()

    def finish(self) -> None:
        """Stop the keepalives; the request is over."""
        self._done.set()

    def _open(self) -> None:
        handler = self._handler
        try:
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Cache-Control", "no-cache")
            handler.send_header("Transfer-Encoding", "chunked")
            handler.end_headers()
        except OSError:
            self.broken = True
        self.opened = True
        self._last_write = time.monotonic()
        threading.Thread(target=self._keep_alive, name="switchyard-thinking-keepalive", daemon=True).start()

    def _event(self, delta: Dict[str, Any]) -> None:
        payload = {"id": self._id, "object": "chat.completion.chunk", "created": self._created, "model": self._model,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        self._write(f"data: {json.dumps(payload)}\n\n".encode())

    def _write(self, data: bytes) -> None:
        if self.broken or self.ended:
            return
        try:
            self._handler.wfile.write(_chunk(data))
            self._handler.wfile.flush()
            self._last_write = time.monotonic()
        except OSError:
            self.broken = True

    def _end(self) -> None:
        if self.ended or self.broken:
            self.ended = True
            return
        try:
            self._handler.wfile.write(b"0\r\n\r\n")
            self._handler.wfile.flush()
        except OSError:
            self.broken = True
        self.ended = True

    def _keep_alive(self) -> None:
        # Hermes restarts its stale-stream clock on each parsed chunk; an SSE comment does not count.
        while not self._done.wait(KEEPALIVE_S / 4):
            with self._lock:
                if self.ended or self.broken:
                    return
                if time.monotonic() - self._last_write >= KEEPALIVE_S:
                    self._event({})


def events(chunks: Iterable[bytes]) -> Iterator[bytes]:
    """The whole SSE events of a byte stream, so a relay's own events go only between two of them."""
    buffer = b""
    for chunk in chunks:
        *whole, buffer = (buffer + chunk).replace(b"\r\n", b"\n").split(b"\n\n")
        yield from (event + b"\n\n" for event in whole if event.strip())
    if buffer.strip():
        yield buffer + b"\n\n"


class Unshown:
    """Switchyard's answer without the leading reasoning the relay already showed.

    ``diverged`` turns True when the answer's reasoning is not the reasoning shown, as when VGR serves
    a retried draft; from there on everything in it is shown.
    """

    def __init__(self, shown: str) -> None:
        self._left = shown
        self.diverged = False

    def event(self, event: bytes) -> Optional[bytes]:
        """``event`` with the shown reasoning taken out, or None when nothing else is left in it."""
        line = event.strip()
        if not self._left or not line.startswith(b"data:"):
            return event
        try:
            payload = json.loads(line[len(b"data:"):])
            (choice,) = payload["choices"]
            delta = choice["delta"]
        except (ValueError, UnicodeDecodeError, KeyError, TypeError):
            return event
        if not isinstance(delta, dict):
            return event
        texts = {key: delta[key] for key in ("reasoning_content", "reasoning")
                 if isinstance(delta.get(key), str) and delta[key]}
        changed = False
        if texts:
            text = next(iter(texts.values()))
            rest: Optional[str] = None
            if self._left.startswith(text):
                rest, self._left = "", self._left[len(text):]
            elif text.startswith(self._left):
                rest, self._left = text[len(self._left):], ""
            else:
                self._left, self.diverged = "", True
            if rest is not None:
                changed = True
                # A server can send the same reasoning in both fields.
                for key, value in texts.items():
                    if value == text and rest:
                        delta[key] = rest
                    elif value == text:
                        del delta[key]
        if delta.get("content") or delta.get("tool_calls"):
            self._left = ""
        if not changed:
            return event
        if not set(delta) - {"role"} and not choice.get("finish_reason") and not payload.get("usage"):
            return None
        return f"data: {json.dumps(payload)}\n\n".encode()
