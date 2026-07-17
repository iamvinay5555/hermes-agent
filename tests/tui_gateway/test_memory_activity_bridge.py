from __future__ import annotations

from types import SimpleNamespace

from tui_gateway import server


_REQUIRED = {
    "operation_id": "op-1",
    "turn_id": "turn-1",
    "provider": "jas0",
    "operation": "recall",
    "phase": "completed",
    "session_id": "session-1",
}


def test_memory_activity_bridge_emits_only_public_allowlist(monkeypatch):
    emitted = []
    monkeypatch.setattr(
        server,
        "_emit",
        lambda event, sid, payload=None: emitted.append((event, sid, payload)),
    )

    server._on_memory_activity(
        "tui-session",
        {
            **_REQUIRED,
            "status": "ok",
            "recalled_count": 2,
            "query": "private raw query",
            "memory_ids": ["secret-id"],
            "exception": "secret traceback",
            "assistant_text": "private answer",
        },
    )

    assert emitted == [
        (
            "memory.activity",
            "tui-session",
            {**_REQUIRED, "status": "ok", "recalled_count": 2},
        )
    ]


def test_memory_activity_bridge_accepts_structured_object(monkeypatch):
    emitted = []
    monkeypatch.setattr(
        server,
        "_emit",
        lambda event, sid, payload=None: emitted.append((event, sid, payload)),
    )

    server._on_memory_activity(
        "tui-session",
        SimpleNamespace(**_REQUIRED, latency_ms=17, private_content="never"),
    )

    assert emitted[0][2] == {**_REQUIRED, "latency_ms": 17}


def test_memory_activity_bridge_rejects_incomplete_payload(monkeypatch):
    emitted = []
    monkeypatch.setattr(
        server,
        "_emit",
        lambda *args, **kwargs: emitted.append((args, kwargs)),
    )

    server._on_memory_activity("tui-session", {"provider": "jas0"})

    assert emitted == []
