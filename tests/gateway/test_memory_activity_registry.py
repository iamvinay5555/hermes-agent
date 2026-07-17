from __future__ import annotations

import threading

from gateway.memory_activity_registry import (
    MemoryActivityRegistry,
    format_memory_activity,
    sanitize_activity,
)


def _route(thread_id: str = "topic-1") -> tuple[str, str, str, str]:
    return ("telegram", "chat-1", thread_id, "session-1")


def _event(**overrides):
    payload = {
        "operation_id": "op-1",
        "turn_id": "turn-1",
        "provider": "jas0",
        "operation": "recall",
        "phase": "started",
        "session_id": "session-1",
    }
    payload.update(overrides)
    return payload


def test_explicit_allowlist_drops_private_content_and_exception_details():
    payload = sanitize_activity(
        _event(
            query="secret query",
            content="private memory",
            memory_ids=["m1"],
            tenant="private",
            exception="raw backend failure",
        )
    )
    assert payload == _event()


def test_public_values_are_validated_before_storage_or_rendering():
    payload = sanitize_activity(
        _event(
            provider="private query text!",
            status="secret-status",
            error_category="raw backend: user@example.com",
            latency_ms="private",
            recalled_count=-1,
            created=True,
            reinforced=10**20,
        )
    )
    assert payload["provider"] == "memory"
    assert payload["error_category"] == "unknown"
    assert "status" not in payload
    assert "latency_ms" not in payload
    assert "recalled_count" not in payload
    assert "created" not in payload
    assert "reinforced" not in payload
    assert "private query text" not in format_memory_activity(payload)
    assert sanitize_activity(_event(operation="private-query")) == {}
    assert sanitize_activity(_event(phase="private-query")) == {}


def test_observe_terminal_waits_for_final_delivery():
    registry = MemoryActivityRegistry()
    completed = _event(operation="observe", phase="completed", status="changed", created=1)
    assert registry.record(_route(), completed) is None
    update = registry.mark_final_delivered(_route(), "turn-1")
    assert update is not None
    assert update.payloads[-1] == completed


def test_recall_is_visible_before_final_and_observe_start_is_verbose_only():
    registry = MemoryActivityRegistry()
    recall = registry.record(_route(), _event())
    observe = registry.record(
        _route(), _event(operation_id="op-2", operation="observe")
    )
    assert recall is not None
    assert observe is not None
    assert "recall" in registry.render(_route(), "turn-1", mode="on")
    assert "observe" not in registry.render(_route(), "turn-1", mode="on")
    assert "observe" in registry.render(_route(), "turn-1", mode="verbose")


def test_duplicate_phase_is_suppressed():
    registry = MemoryActivityRegistry()
    event = _event()
    assert registry.record(_route(), event) is not None
    assert registry.record(_route(), event) is None


def test_registry_is_bounded_by_turn_lru():
    registry = MemoryActivityRegistry(max_entries=4)
    for index in range(12):
        registry.record(
            _route(thread_id=f"topic-{index}"),
            _event(turn_id=f"turn-{index}", operation_id=f"op-{index}"),
        )
    assert len(registry) <= 4


def test_per_turn_event_budget_drops_overflow():
    registry = MemoryActivityRegistry(max_events_per_turn=3)
    for index in range(3):
        assert registry.record(
            _route(), _event(operation_id=f"op-{index}", phase="started")
        ) is not None
    assert registry.record(
        _route(), _event(operation_id="op-overflow", phase="started")
    ) is None
    assert registry.event_count(_route(), "turn-1") == 3


def test_registry_thread_handoff_is_safe():
    registry = MemoryActivityRegistry(max_entries=64)

    def writer(offset: int) -> None:
        for index in range(25):
            registry.record(
                _route(thread_id=f"topic-{offset}"),
                _event(turn_id=f"turn-{offset}-{index}", operation_id=f"{offset}-{index}"),
            )

    threads = [threading.Thread(target=writer, args=(offset,)) for offset in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(registry) <= 64


def test_route_identity_includes_thread_and_stale_turn_does_not_attach():
    registry = MemoryActivityRegistry()
    registry.record(_route("topic-old"), _event())
    registry.record(
        _route("topic-new"), _event(turn_id="turn-2", operation_id="op-2")
    )
    assert registry.route_for("turn-1", "session-1") == _route("topic-old")
    assert registry.route_for("turn-2", "session-1") == _route("topic-new")


def test_message_id_is_scoped_to_route_and_turn():
    registry = MemoryActivityRegistry()
    registry.record(_route(), _event())
    registry.set_message_id(_route(), "turn-1", "42")
    assert registry.message_id(_route(), "turn-1") == "42"
    assert registry.message_id(_route("topic-2"), "turn-1") is None


def test_reset_turn_drops_stale_pending_observe():
    registry = MemoryActivityRegistry()
    registry.record(_route(), _event(operation="observe", phase="completed"))
    registry.reset_turn(_route(), "turn-1")
    assert registry.mark_final_delivered(_route(), "turn-1") is None


def test_formatter_uses_only_sanitized_counts_and_categories():
    line = format_memory_activity(
        _event(phase="failed", error_category="timeout", exception="do not leak")
    )
    assert "timeout" in line
    assert "do not leak" not in line


def test_compact_observe_claim_requires_durable_change():
    registry = MemoryActivityRegistry()
    registry.record(_route(), _event())
    registry.mark_final_delivered(_route(), "turn-1")
    registry.record(
        _route(),
        _event(operation_id="op-2", operation="observe", phase="completed", status="no_change"),
    )
    assert "observed" not in registry.render(_route(), "turn-1", mode="on")
    registry.record(
        _route(),
        _event(
            operation_id="op-3",
            operation="observe",
            phase="completed",
            status="changed",
            created=1,
            reinforced=2,
        ),
    )
    rendered = registry.render(_route(), "turn-1", mode="on")
    assert "observed" in rendered
    assert "1 created" in rendered
    assert "2 reinforced" in rendered
