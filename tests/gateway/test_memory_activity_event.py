"""Phase 1 memory activity — ``memory.activity`` gateway event.

The gateway exposes a structured, sanitized ``MemoryActivity`` event that
mirrors the agent-side dataclass one-to-one. The event must NEVER carry
sensitive fields (query/content, memory IDs, tenant, URLs, paths, headers,
secrets, exception strings, or tracebacks).

Tests cover:
  * the event is exported and part of ``StreamEvent``
  * the dataclass shape matches the readiness gate
  * the dispatcher routes the event through an ``on_memory_activity`` hook
  * the dispatcher uses an independent ``memory_activity_enabled`` gate
    (``display.memory_activity``)
  * sanitization strips disallowed payload fields before crossing the
    transport boundary
"""

from __future__ import annotations

import dataclasses

import pytest

from gateway.stream_events import MemoryActivity, StreamEvent


def _base_adapter():
    """A real BasePlatformAdapter instance (abstract methods cleared)."""
    from gateway.platforms.base import BasePlatformAdapter

    Concrete = type("Concrete", (BasePlatformAdapter,), {})
    Concrete.__abstractmethods__ = frozenset()
    return Concrete.__new__(Concrete)


class _FakeSink:
    def __init__(self):
        self.deltas = []
        self.commentary = []
        self.segment_breaks = 0

    def on_delta(self, text):
        self.deltas.append(text)

    def on_commentary(self, text):
        self.commentary.append(text)

    def on_segment_break(self):
        self.segment_breaks += 1


# ---------------------------------------------------------------------------
# MemoryActivity dataclass shape and union membership
# ---------------------------------------------------------------------------


class TestMemoryActivityEventShape:
    """The event is in the StreamEvent union and the field set matches the
    contract from the readiness gate."""

    def test_memory_activity_is_in_stream_event_union(self):
        # StreamEvent is a Union; get its members
        import typing
        members = typing.get_args(StreamEvent)
        assert MemoryActivity in members

    def test_memory_activity_field_set(self):
        names = {f.name for f in dataclasses.fields(MemoryActivity)}
        # required
        required = {
            "operation_id", "turn_id", "provider",
            "operation", "phase", "session_id",
        }
        assert required <= names

    def test_event_is_frozen(self):
        activity = MemoryActivity(
            operation_id="op",
            turn_id="t",
            provider="p",
            operation="recall",
            phase="started",
            session_id="s",
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            activity.phase = "completed"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Sanitization: the event must NEVER carry disallowed fields
# ---------------------------------------------------------------------------


class TestMemoryActivitySanitization:
    """The agent-to-gateway handoff sanitizes payload before constructing the
    structured event. Disallowed fields must be stripped with a warning, not
    silently forwarded."""

    def test_forbids_query_field(self):
        """``query`` must never appear in the final event payload."""
        raw = {
            "operation_id": "op1",
            "turn_id": "t1",
            "provider": "p",
            "operation": "recall",
            "phase": "started",
            "session_id": "s",
            "query": "what's the weather",
            "status": None,
            "error_category": None,
            "latency_ms": 12.0,
            "recalled_count": 0,
            "created": 0,
            "reinforced": 0,
        }
        from gateway.stream_events import sanitize_memory_activity_payload
        clean = sanitize_memory_activity_payload(raw)
        assert "query" not in clean
        # Required fields retained
        for k in ("operation_id", "turn_id", "provider", "operation",
                  "phase", "session_id"):
            assert k in clean

    def test_forbids_content_field(self):
        raw = {
            "operation_id": "op1", "turn_id": "t1", "provider": "p",
            "operation": "observe", "phase": "completed",
            "session_id": "s", "content": "user said this",
        }
        from gateway.stream_events import sanitize_memory_activity_payload
        clean = sanitize_memory_activity_payload(raw)
        assert "content" not in clean

    def test_forbids_memory_ids(self):
        raw = {
            "operation_id": "op1", "turn_id": "t1", "provider": "p",
            "operation": "observe", "phase": "completed",
            "session_id": "s", "memory_id": "mem-123",
            "memory_ids": ["a", "b"],
        }
        from gateway.stream_events import sanitize_memory_activity_payload
        clean = sanitize_memory_activity_payload(raw)
        assert "memory_id" not in clean
        assert "memory_ids" not in clean

    def test_forbids_tenant_namespace_url_path(self):
        raw = {
            "operation_id": "op1", "turn_id": "t1", "provider": "p",
            "operation": "recall", "phase": "started", "session_id": "s",
            "tenant": "t1", "namespace": "user-x", "url": "https://api/x",
            "path": "/var/data/x", "headers": {"X-API-Key": "secret"},
            "secret": "shh", "exception": "boom",
            "traceback": "Traceback (most recent call last):\n  ...",
        }
        from gateway.stream_events import sanitize_memory_activity_payload
        clean = sanitize_memory_activity_payload(raw)
        for bad in ("tenant", "namespace", "url", "path", "headers",
                    "secret", "exception", "traceback"):
            assert bad not in clean, f"forbidden field {bad!r} leaked"

    def test_keeps_only_whitelisted_fields(self):
        """The sanitizer rejects unknown payload fields too — surprise fields
        must not silently ride along to the gateway."""
        raw = {
            "operation_id": "op1", "turn_id": "t1", "provider": "p",
            "operation": "recall", "phase": "started", "session_id": "s",
            "latency_ms": 1.5, "status": "ok", "error_category": None,
            "recalled_count": 0, "created": 0, "reinforced": 0,
            "extra_field": "surprise",
        }
        from gateway.stream_events import sanitize_memory_activity_payload
        clean = sanitize_memory_activity_payload(raw)
        assert "extra_field" not in clean
        # Whitelisted set retained
        assert "latency_ms" in clean
        assert "status" in clean

    def test_keeps_optional_status_fields(self):
        raw = {
            "operation_id": "op1", "turn_id": "t1", "provider": "p",
            "operation": "observe", "phase": "completed", "session_id": "s",
            "status": "changed", "error_category": None,
            "latency_ms": 2.5, "recalled_count": 3, "created": 1,
            "reinforced": 2,
        }
        from gateway.stream_events import sanitize_memory_activity_payload
        clean = sanitize_memory_activity_payload(raw)
        assert clean["status"] == "changed"
        assert clean["latency_ms"] == 2.5
        assert clean["recalled_count"] == 3
        assert clean["created"] == 1
        assert clean["reinforced"] == 2


# ---------------------------------------------------------------------------
# Dispatcher routing: independent ``memory_activity_enabled`` gate
# ---------------------------------------------------------------------------


class TestDispatcherRouting:
    """``GatewayEventDispatcher`` routes ``MemoryActivity`` events to an
    ``on_memory_activity`` hook when the gate is on. The gate is independent
    of tool_progress."""

    def test_memory_activity_off_drops_event(self):
        seen = []
        from gateway.stream_dispatch import GatewayEventDispatcher
        d = GatewayEventDispatcher(
            _base_adapter(),
            _FakeSink(),
            tool_mode="all",
            memory_activity_enabled=False,
            on_memory_activity=seen.append,
        )
        event = MemoryActivity(
            operation_id="op1", turn_id="t", provider="p",
            operation="recall", phase="started", session_id="s",
        )
        d.dispatch(event)
        assert seen == []

    def test_memory_activity_on_delivers_event(self):
        seen = []
        from gateway.stream_dispatch import GatewayEventDispatcher
        d = GatewayEventDispatcher(
            _base_adapter(),
            _FakeSink(),
            tool_mode="all",
            memory_activity_enabled=True,
            on_memory_activity=seen.append,
        )
        event = MemoryActivity(
            operation_id="op1", turn_id="t", provider="p",
            operation="recall", phase="started", session_id="s",
        )
        d.dispatch(event)
        assert len(seen) == 1
        assert seen[0] is event

    def test_memory_activity_independent_of_tool_progress(self):
        """tool_progress=off must NOT suppress memory.activity events."""
        seen = []
        from gateway.stream_dispatch import GatewayEventDispatcher
        d = GatewayEventDispatcher(
            _base_adapter(),
            _FakeSink(),
            tool_mode="off",  # tool progress suppressed
            memory_activity_enabled=True,  # but memory activity still on
            on_memory_activity=seen.append,
        )
        event = MemoryActivity(
            operation_id="op1", turn_id="t", provider="p",
            operation="recall", phase="started", session_id="s",
        )
        d.dispatch(event)
        assert len(seen) == 1

    def test_tool_progress_independent_of_memory_activity(self):
        """memory_activity=off must NOT suppress tool_progress."""
        lines = []
        from gateway.stream_dispatch import GatewayEventDispatcher
        d = GatewayEventDispatcher(
            _base_adapter(),
            _FakeSink(),
            enqueue_tool_line=lines.append,
            tool_mode="all",
            memory_activity_enabled=False,  # memory activity suppressed
        )
        from gateway.stream_events import ToolCallChunk
        d.dispatch(ToolCallChunk(
            tool_name="terminal", preview="ls", args=None, index=0,
        ))
        # Tool progress still delivered
        assert lines  # tool chrome line emitted

    def test_dispatch_swallows_render_errors(self):
        """A raising ``on_memory_activity`` must not break the dispatcher."""
        from gateway.stream_dispatch import GatewayEventDispatcher

        def boom(a):
            raise RuntimeError("observer crashed")

        d = GatewayEventDispatcher(
            _base_adapter(),
            _FakeSink(),
            memory_activity_enabled=True,
            on_memory_activity=boom,
        )
        event = MemoryActivity(
            operation_id="op1", turn_id="t", provider="p",
            operation="recall", phase="started", session_id="s",
        )
        d.dispatch(event)  # must not raise

    def test_dispatch_without_hook_is_safe(self):
        """With no hook configured, the event is just dropped."""
        from gateway.stream_dispatch import GatewayEventDispatcher
        d = GatewayEventDispatcher(
            _base_adapter(),
            _FakeSink(),
            memory_activity_enabled=True,
            # no on_memory_activity passed
        )
        event = MemoryActivity(
            operation_id="op1", turn_id="t", provider="p",
            operation="recall", phase="started", session_id="s",
        )
        d.dispatch(event)  # must not raise
