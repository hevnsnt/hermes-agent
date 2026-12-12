"""A delegation completion reaches only the profile that dispatched it, even when two profiles share a session id.

Stored session ids are ``%Y%m%d_%H%M%S_<6 hex>`` timestamps, and one host process serves several profiles off one
process-wide completion queue. When two profiles' stores both hold the same id (a resume of a minted key under
another profile writes a row there), a completion keyed on the session id alone was injected into whichever
profile's live session polled it first, and that agent acted on work it never dispatched. These tests dispatch a
real delegation under profile A's home (a temporary HERMES_HOME per profile, never a live one) and route the real
completion event through two live sessions that share one session key.
"""

from __future__ import annotations

import collections
import contextlib
import logging
import queue
import threading
from types import SimpleNamespace

import pytest

from agent.subagents import background as ad
from hermes_constants import hermes_home_key, reset_hermes_home_override, set_hermes_home_override
from tests.waiting import wait_until
from tui_gateway import notification_park, server

SHARED_KEY = "20261122_112906_e672d2"


def _session(profile_home) -> dict:
    return {"session_key": SHARED_KEY, "history_lock": threading.RLock(), "running": False, "history": [],
            "agent": None, "profile_home": str(profile_home), "_finalized": False}


def _registry() -> SimpleNamespace:
    return SimpleNamespace(completion_queue=queue.Queue(), is_completion_consumed=lambda _sid: False,
                           restore_completions=lambda: 0)


@pytest.fixture
def profiles(tmp_path, monkeypatch):
    homes = {}
    for name in ("profile-a", "profile-b"):
        homes[name] = tmp_path / name
        homes[name].mkdir()
    monkeypatch.setattr(notification_park, "_parked", [])
    monkeypatch.setattr(ad, "_held_copies", collections.Counter())
    monkeypatch.setattr(server, "_emit", lambda *a, **k: None)

    @contextlib.contextmanager
    def _fake_session_db(_session_):
        yield None

    monkeypatch.setattr(server, "_session_db", _fake_session_db)
    monkeypatch.setattr(ad, "claim_event_delivery", lambda evt, consumer: "claim")
    monkeypatch.setattr(ad, "complete_event_delivery", lambda evt, claim: None)
    monkeypatch.setattr(ad, "maybe_sweep_orphaned_completions", lambda q: 0)
    ad._reset_for_tests()
    yield homes["profile-a"], homes["profile-b"]
    ad._reset_for_tests()


def _dispatch_under(home, queue_) -> dict:
    """Run one real delegation to completion under ``home`` and return the event it put on the queue."""
    token = set_hermes_home_override(str(home))
    try:
        result = ad.dispatch_async_delegation(
            goal="adversarial review", context=None, toolsets=None, role="leaf", model="m",
            session_key=SHARED_KEY, parent_session_id=SHARED_KEY, runner=lambda: {"summary": "done", "status": "completed"})
        assert result["status"] != "rejected", result
        wait_until(lambda: not queue_.empty() or None)
    finally:
        reset_hermes_home_override(token)
    return queue_.get_nowait()


def test_completion_is_stamped_with_the_dispatching_profile(profiles, monkeypatch):
    home_a, _home_b = profiles
    registry = _registry()
    monkeypatch.setattr("terminal_backends.process_registry.process_registry", registry)

    evt = _dispatch_under(home_a, registry.completion_queue)

    assert evt["session_key"] == SHARED_KEY
    assert evt["origin_profile_key"] == hermes_home_key(home_a)


def test_a_completion_from_profile_a_never_reaches_profile_b(profiles, monkeypatch, caplog):
    """Profile A's session is not live when B's poller dequeues the event (A's chat closed or its backend
    restarted): B must not run a turn on it, says so once, and the event waits for A's session to return."""
    home_a, home_b = profiles
    registry = _registry()
    monkeypatch.setattr("terminal_backends.process_registry.process_registry", registry)
    evt = _dispatch_under(home_a, registry.completion_queue)

    session_a, session_b = _session(home_a), _session(home_b)
    monkeypatch.setattr(server, "_sessions", {"sid-b": session_b})
    started: list = []

    def _submit(rid, sid, session, text, **kwargs):
        started.append(sid)
        return True

    monkeypatch.setattr(server, "_run_prompt_submit", _submit)

    with caplog.at_level(logging.WARNING):
        server._notif_handle_ready("sid-b", session_b, [dict(evt)], set(), registry, lambda _evt: "text", None)
    assert started == []
    assert not server._session_owns_notification_event("sid-b", session_b, evt)
    refusals = [r for r in caplog.records if "Not delivering" in r.getMessage()]
    assert len(refusals) == 1 and hermes_home_key(home_a) in refusals[0].getMessage()
    assert registry.completion_queue.empty()  # not requeued: a foreign event in the queue spins every poller

    # A's session returns and claims it exactly once; B still owns nothing.
    monkeypatch.setattr(server, "_sessions", {"sid-a": session_a, "sid-b": session_b})
    assert notification_park.claim(lambda e: server._session_owns_notification_event("sid-b", session_b, e)) == []
    server._notif_handle_ready("sid-a", session_a, [dict(evt)], set(), registry, lambda _evt: "text", None)
    assert started == ["sid-a"]


def test_a_live_owner_on_the_dispatching_profile_keeps_the_event_off_profile_b(profiles, monkeypatch):
    home_a, home_b = profiles
    registry = _registry()
    monkeypatch.setattr("terminal_backends.process_registry.process_registry", registry)
    evt = _dispatch_under(home_a, registry.completion_queue)
    session_a, session_b = _session(home_a), _session(home_b)
    monkeypatch.setattr(server, "_sessions", {"sid-a": session_a, "sid-b": session_b})
    monkeypatch.setattr(server, "_run_prompt_submit", lambda *a, **k: pytest.fail("a turn started on the wrong profile"))

    server._notif_handle_ready("sid-b", session_b, [dict(evt)], set(), registry, lambda _evt: "text", None)

    assert registry.completion_queue.get_nowait() == evt  # handed back for A's poller


def test_a_foreign_profile_event_is_requeued_while_the_owner_session_is_live(profiles, monkeypatch):
    home_a, home_b = profiles
    registry = _registry()
    monkeypatch.setattr("terminal_backends.process_registry.process_registry", registry)
    evt = _dispatch_under(home_a, registry.completion_queue)
    session_a, session_b = _session(home_a), _session(home_b)
    monkeypatch.setattr(server, "_sessions", {"sid-a": session_a, "sid-b": session_b})
    monkeypatch.setattr(server, "_run_prompt_submit", lambda *a, **k: pytest.fail("a turn started on the wrong profile"))

    assert server._notification_event_belongs_elsewhere("sid-b", session_b, evt)
    assert not server._notification_event_belongs_elsewhere("sid-a", session_a, evt)


def test_events_without_a_profile_stamp_keep_key_routing(profiles, monkeypatch):
    """Older rows and process notifications carry no stamp: they route on the key exactly as before."""
    home_a, home_b = profiles
    legacy = {"type": "async_delegation", "delegation_id": "deleg_legacy", "session_key": SHARED_KEY,
              "origin_ui_session_id": "", "results": []}
    assert server._session_owns_notification_event("sid-b", _session(home_b), legacy)
    assert server._session_owns_notification_event("sid-a", _session(home_a), legacy)
