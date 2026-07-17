from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.memory_activity_registry import MemoryActivityRegistry
from gateway.run import GatewayRunner
from gateway.session import SessionSource


class _Adapter:
    def __init__(self) -> None:
        self.sent = []
        self.edited = []
        self.edit_success = True

    async def send(self, chat_id, content, **kwargs):
        self.sent.append((chat_id, content, kwargs))
        return SimpleNamespace(success=True, message_id="42")

    async def edit_message(self, chat_id, message_id, content, **kwargs):
        self.edited.append((chat_id, message_id, content, kwargs))
        return SimpleNamespace(success=self.edit_success, message_id=message_id)


def _runner(adapter: _Adapter) -> GatewayRunner:
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._memory_activity_registry = MemoryActivityRegistry()
    runner._memory_activity_delivery_lock = asyncio.Lock()
    runner._memory_activity_sources = __import__("collections").OrderedDict()
    runner._adapter_for_source = lambda source: adapter
    return runner


def _source(thread_id: str = "topic-1") -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        chat_id="chat-1",
        thread_id=thread_id,
        chat_type="dm",
    )


def _event(**overrides):
    payload = {
        "operation_id": "recall-op",
        "turn_id": "turn-1",
        "provider": "jas0",
        "operation": "recall",
        "phase": "started",
        "session_id": "session-1",
    }
    payload.update(overrides)
    return payload


@pytest.mark.asyncio
async def test_recall_start_sends_and_completion_edits_same_bubble():
    adapter = _Adapter()
    runner = _runner(adapter)
    source = _source()

    await runner._present_memory_activity(source, "session-1", "on", _event())
    await runner._present_memory_activity(
        source,
        "session-1",
        "on",
        _event(phase="completed", status="ok", recalled_count=2),
    )

    assert len(adapter.sent) == 1
    assert adapter.sent[0][2]["metadata"]["thread_id"] == "topic-1"
    assert len(adapter.edited) == 1
    assert adapter.edited[0][1] == "42"
    assert "recall ✓" in adapter.edited[0][2]


@pytest.mark.asyncio
async def test_terminal_observe_is_held_until_truthful_final_delivery():
    adapter = _Adapter()
    runner = _runner(adapter)
    source = _source()

    await runner._present_memory_activity(source, "session-1", "on", _event())
    await runner._present_memory_activity(
        source,
        "session-1",
        "on",
        _event(
            operation_id="observe-op",
            operation="observe",
            phase="completed",
            status="changed",
            created=1,
            reinforced=0,
        ),
    )
    assert adapter.edited == []

    await runner._mark_memory_activity_final_delivered(
        source, "session-1", "turn-1", "on"
    )
    assert len(adapter.edited) == 1
    assert "observed ✓" in adapter.edited[0][2]


@pytest.mark.asyncio
async def test_failed_late_edit_never_creates_second_notification():
    adapter = _Adapter()
    runner = _runner(adapter)
    source = _source()

    await runner._present_memory_activity(source, "session-1", "on", _event())
    adapter.edit_success = False
    await runner._present_memory_activity(
        source,
        "session-1",
        "on",
        _event(
            operation_id="observe-op",
            operation="observe",
            phase="completed",
            status="changed",
            created=1,
        ),
    )
    await runner._mark_memory_activity_final_delivered(
        source, "session-1", "turn-1", "on"
    )

    assert len(adapter.sent) == 1
    assert len(adapter.edited) == 1


@pytest.mark.asyncio
async def test_late_completion_uses_originating_thread_route():
    adapter = _Adapter()
    runner = _runner(adapter)
    old_source = _source("topic-old")
    new_source = _source("topic-new")

    await runner._present_memory_activity(old_source, "session-1", "on", _event())
    await runner._present_memory_activity(
        new_source,
        "session-1",
        "on",
        _event(
            operation_id="observe-op",
            operation="observe",
            phase="completed",
            status="changed",
            created=1,
        ),
    )
    route = runner._memory_activity_registry.route_for("turn-1", "session-1")
    assert route is not None
    assert route[2] == "topic-old"
