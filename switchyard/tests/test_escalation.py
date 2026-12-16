# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the chat and the CLI notice say when a chat moves between the local and the cloud model."""

from __future__ import annotations

import time
from typing import Optional

from plugins.switchyard import escalation
from plugins.switchyard.monitor import Monitor

_VGR = {"vgr": {"algorithm": "vgr", "mode": None, "route": {}}}
_TOOL_STEP = [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                                                                   "function": {"name": "ls", "arguments": "{}"}}]},
              {"role": "tool", "tool_call_id": "c1", "content": "README.md"}]


def _monitor() -> Monitor:
    return Monitor(local_model="qwen", cloud_model="aws/anthropic/opus", presets=_VGR, default_preset="vgr")


def _begin(monitor: Monitor, session: str, tier: str, reason: Optional[str] = None, step: bool = False):
    messages = [{"role": "user", "content": "fix the build"}, *(_TOOL_STEP if step else [])]
    turn = monitor.begin_turn({"messages": messages}, session, "vgr")
    call = monitor.begin_call(tier, {"messages": []}, turn)
    monitor.end_call(call, status=200, usage={"prompt_tokens": 10, "completion_tokens": 2},
                     text="ok", tool_call=False, p_yes=None)
    if reason:
        monitor.record_decision({"session_id": session, "reason": reason, "branch": "chat", "served": tier,
                                 "at": time.time()})
    return turn


def _request(monitor: Monitor, session: str, tier: str, reason: Optional[str] = None, step: bool = False) -> None:
    turn = _begin(monitor, session, tier, reason, step)
    monitor.end_turn(turn, status=200, served_model="qwen" if tier == "local" else "aws/anthropic/opus")


def _headline(state, index: int) -> str:
    return state["turns"][index]["why"]["headline"]


def _changes(state, started_at: float):
    return [(c["step"], c["escalated"], c["model"]) for c in escalation.since(state, "s1", started_at)["changes"]]


def test_a_turn_reports_the_step_that_escalated_and_a_turn_back_on_the_local_model(monkeypatch):
    monkeypatch.setattr(escalation, "_CLOCK_SLACK_S", 0)
    monitor = _monitor()
    _request(monitor, "s1", "local", "decided")
    turn = time.time()
    _request(monitor, "s1", "local", "decided")
    _request(monitor, "s1", "cloud", "decided", step=True)
    _request(monitor, "s1", "cloud", escalation.LATCHED, step=True)
    _request(monitor, "s2", "local", "decided")
    state = monitor.snapshot()

    assert _changes(state, turn) == [(2, True, "aws/anthropic/opus")]
    assert escalation.since(state, "s1", turn)["changes"][0]["why"]["headline"] == "No check confirmed the local answer"
    assert escalation.since(state, "s2", turn)["changes"] == []
    assert escalation.since(state, "unknown", turn) is None
    assert escalation.since({**state, "pin": "cloud"}, "s1", turn)["changes"] == []

    escalated_again = time.time()
    _request(monitor, "s1", "cloud", "decided")
    back = time.time()
    _request(monitor, "s1", "local", "decided")
    _request(monitor, "s1", "local", "decided", step=True)
    state = monitor.snapshot()
    assert _changes(state, escalated_again) == [(1, True, "aws/anthropic/opus"), (2, False, "qwen")]
    assert _changes(state, back) == [(1, False, "qwen")]
    assert escalation.since(state, "s1", back)["changes"][0]["why"]["headline"] == _headline(state, 1)
    assert escalation.since({**state, "pin": "local"}, "s1", back)["changes"] == []


def test_a_tier_without_credit_is_named_when_the_other_one_answers(monkeypatch):
    monkeypatch.setattr(escalation, "_CLOCK_SLACK_S", 0)
    monitor = _monitor()
    for refused, served, model in (("cloud", "local", "qwen"), ("local", "cloud", "aws/anthropic/opus")):
        started_at = time.time()
        turn = monitor.begin_turn({"messages": [{"role": "user", "content": "fix the build"}]}, "s1", "vgr")
        call = monitor.begin_call(refused, {"messages": []}, turn)
        monitor.end_call(call, status=403, usage=None, text="", tool_call=False, p_yes=None,
                         out_of_credits="You exceeded your current quota")
        served_call = monitor.begin_call(served, {"messages": []}, turn)
        monitor.end_call(served_call, status=200, usage=None, text="ok", tool_call=False, p_yes=None)
        monitor.end_turn(turn, status=200, served_model=model)
        state = monitor.snapshot()

        change = escalation.since(state, "s1", started_at)["changes"][0]
        role, other = ("Capable", "efficient") if refused == "cloud" else ("Efficient", "capable")
        assert (change["escalated"], change["model"]) == (served == "cloud", model)
        assert change["why"]["headline"] == f"{role} model is out of credits"
        assert change["why"]["summary"].startswith(f"The {other} model answered in its place.")
        assert change["why"]["error"] == "You exceeded your current quota"
        assert state["credit_alerts"] == {refused: {"message": "You exceeded your current quota",
                                                    "at": state["credit_alerts"][refused]["at"]}}
        assert state["turns"][0]["stages"][0]["status"] == "out_of_credits"
        # The tier's next answer clears its alert.
        clear = monitor.begin_call(refused, {"messages": []})
        monitor.end_call(clear, status=200, usage=None, text="ok", tool_call=False, p_yes=None)
        assert monitor.snapshot()["credit_alerts"] == {}


def test_a_cloud_failure_the_local_model_covers_is_shown_even_after_a_local_step(monkeypatch):
    monkeypatch.setattr(escalation, "_CLOCK_SLACK_S", 0)
    monitor = _monitor()
    _request(monitor, "s1", "local", "decided")
    started_at = time.time()
    turn = monitor.begin_turn({"messages": [{"role": "user", "content": "fix the build"}]}, "s1", "vgr")
    _fail(monitor, "cloud", 500, "HTTP 500: overloaded", turn)
    _fail(monitor, "local", 200, None, turn)
    monitor.record_decision({"session_id": "s1", "reason": "decided", "branch": "answer", "served": "cloud",
                             "at": time.time()})
    monitor.end_turn(turn, status=200, served_model="qwen")
    found = escalation.since(monitor.snapshot(), "s1", started_at)

    change, = found["changes"]
    assert (change["kind"], change["escalated"], change["model"]) == ("fallback", False, "qwen")
    assert change["why"]["headline"] == "Cloud model failed, so the local model answered"
    assert change["why"]["error"] == "HTTP 500: overloaded"
    assert escalation.notice_text(change) == (
        "Switchyard fell back to qwen: Cloud model failed, so the local model answered (HTTP 500: overloaded)")
    marked = escalation.mark_reply("done", found)
    assert marked.startswith('::switchyard-route{change="fallback" tier="local" model="qwen"')
    assert marked.endswith('error="HTTP 500: overloaded"}\n\ndone')
    assert escalation.unmark(marked) == "done"


def _fail(monitor: Monitor, tier: str, status: int, error: Optional[str] = None, turn: Optional[int] = None) -> None:
    call = monitor.begin_call(tier, {"messages": []}, turn)
    monitor.end_call(call, status=status, usage=None, text="", tool_call=False, p_yes=None, error=error)


def test_only_failures_that_say_the_endpoint_is_failing_raise_its_alert():
    monitor = _monitor()
    _fail(monitor, "local", 400, "HTTP 400: context too long")
    _fail(monitor, "local", 499)
    assert monitor.snapshot()["tier_alerts"] == {}

    _fail(monitor, "local", 502, "could not connect to 127.0.0.1:8080")
    _fail(monitor, "local", 503, "HTTP 503: Loading model")
    _fail(monitor, "cloud", 401)
    alerts = monitor.snapshot()["tier_alerts"]
    assert (alerts["local"]["failures"], alerts["local"]["error"]) == (2, "HTTP 503: Loading model")
    assert alerts["local"]["since"] <= alerts["local"]["at"]
    assert alerts["cloud"]["error"] == "HTTP 401"

    # A replayed draft reached no model, so it says nothing about the endpoint.
    replay = monitor.begin_call("local", {"messages": []})
    monitor.end_call(replay, status=200, usage=None, text="ok", tool_call=False, p_yes=None, replayed=True)
    assert set(monitor.snapshot()["tier_alerts"]) == {"local", "cloud"}

    _fail(monitor, "local", 200)
    assert set(monitor.snapshot()["tier_alerts"]) == {"cloud"}


def test_the_cli_says_once_when_a_tier_starts_failing_and_when_it_answers_again():
    monitor = _monitor()
    shown = []
    notice = escalation.CliNotice(lambda: None, shown.append)
    _fail(monitor, "local", 502, "could not connect to 127.0.0.1:8080")
    notice.check_health(monitor.snapshot())
    _fail(monitor, "local", 502, "could not connect to 127.0.0.1:8080")
    notice.check_health(monitor.snapshot())
    assert shown == ["Switchyard's local model (qwen) is failing. Its last call failed, the latest with: could not "
                     "connect to 127.0.0.1:8080. Its steps go to the cloud model instead."]

    _fail(monitor, "local", 200)
    notice.check_health(monitor.snapshot())
    notice.check_health(monitor.snapshot())
    assert shown[1:] == ["Switchyard's local model (qwen) is answering again."]

    _fail(monitor, "cloud", 500, "HTTP 500")
    _fail(monitor, "cloud", 500, "HTTP 500")
    notice.check_health({**monitor.snapshot(), "pin": "cloud"})
    assert shown[2:] == ["Switchyard's cloud model (aws/anthropic/opus) is failing. Its last 2 calls failed, the "
                         "latest with: HTTP 500. Every request is pinned to it, so chats fail until it answers."]

    # A restarted sidecar starts with no alerts, which is not the cloud model answering again.
    restarted = _monitor().snapshot()
    notice.check_health({**restarted, "started_at": restarted["started_at"] + 1})
    assert len(shown) == 3

    # A provider message that ends its sentence gets no second period.
    alert = {"failures": 1, "error": "HTTP 401: Incorrect API key provided."}
    assert "HTTP 401: Incorrect API key provided. Steps VGR" in escalation.alert_text("cloud", alert, {})


def test_a_gateway_run_cli_turn_gets_its_lines_as_cards_in_its_conversation(monkeypatch):
    import plugins.switchyard as plugin

    posted = []

    class Ctx:
        def post_card(self, card, *, session_key=None):
            posted.append((session_key, card))
            return {"ok": True}

    monkeypatch.setattr(plugin, "_plugin_ctx", Ctx())
    plugin._cli_shower("agent:main:local:dm:s1")("Switchyard's local model (qwen) is failing.")
    plugin._cli_shower("")("no conversation to post to")
    assert posted == [("agent:main:local:dm:s1", {"text": "Switchyard's local model (qwen) is failing."})]


def test_a_turn_its_tiers_failed_is_not_retried_by_hermes():
    import plugins.switchyard as plugin
    from plugins.switchyard import failure
    from plugins.switchyard import settings as sy_settings

    body = {"error": {"message": "Both of Switchyard's models failed.", "code": failure.TIERS_FAILED_CODE}}
    verdict = plugin._on_api_error_classification(provider=sy_settings.PROVIDER, status_code=502, error_body=body)
    assert verdict["reason"] == "server_error" and verdict["retryable"] is False
    assert verdict["error_context"]["display_message"].startswith("Both of Switchyard's models failed. Nothing answered")
    assert "rejected" not in verdict["error_context"]["display_message"]
    unwrapped = plugin._on_api_error_classification(provider=sy_settings.PROVIDER, status_code=502, error_body=body["error"])
    assert unwrapped["error_context"] == verdict["error_context"]
    raised = type("APIStatusError", (Exception,), {"body": body["error"]})()
    from_error = plugin._on_api_error_classification(provider=sy_settings.PROVIDER, status_code=502, error_body={},
                                                     error_code=failure.TIERS_FAILED_CODE, error=raised)
    assert from_error["error_context"] == verdict["error_context"]
    assert plugin._on_api_error_classification(provider="openai", status_code=502, error_body=body) is None


def test_the_cli_notice_waits_for_the_request_and_shows_each_change_once(monkeypatch):
    monkeypatch.setattr(escalation, "_SETTLE_S", 0)
    monkeypatch.setattr(escalation, "_CLOCK_SLACK_S", 0)
    monitor = _monitor()
    _request(monitor, "s1", "cloud", "decided")
    started_at = time.time()
    turn = _begin(monitor, "s1", "local", "decided")
    states = [monitor.snapshot()]
    monitor.end_turn(turn, status=200, served_model="qwen")
    states.append(monitor.snapshot())
    shown = []
    notice = escalation.CliNotice(lambda: states.pop(0) if len(states) > 1 else states[0], shown.append)

    notice.check("s1", "t1", started_at)
    assert shown == [f"Switchyard returned this turn to qwen: {_headline(states[0], 0)}"]
    later = time.time()
    _request(monitor, "s1", "cloud", "decided")
    states[0] = monitor.snapshot()
    notice.check("s1", "t2", later)
    _request(monitor, "s1", "cloud", escalation.LATCHED, step=True)
    states[0] = monitor.snapshot()
    notice.check("s1", "t2", later)
    assert shown[1:] == ["Switchyard escalated this turn to aws/anthropic/opus: No check confirmed the local answer"]
