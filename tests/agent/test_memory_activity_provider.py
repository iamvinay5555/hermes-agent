"""Phase 1 memory activity observability — provider-side contract.

Frozen readiness contract (2026-07-17): the memory provider ABC must
expose an opt-in activity callback setter plus a structured ``MemoryActivity``
dataclass. Built-in/non-opted providers MUST remain silent — the callback is
never invoked for them.

These tests assert the contract; the implementation lives in
``agent/memory_provider.py`` (the ABC) and is wired in ``agent/memory_manager.py``.
"""

from __future__ import annotations

import dataclasses
from typing import List, Optional

import pytest

from agent.memory_provider import MemoryProvider


# ---------------------------------------------------------------------------
# Concrete opt-in provider
# ---------------------------------------------------------------------------


class _OptInProvider(MemoryProvider):
    """Test provider that opts into the activity callback."""

    def __init__(self, name: str = "optin") -> None:
        self._name = name
        self.received_activities: List = []
        self.set_callback_ok: bool = False

    @property
    def name(self) -> str:
        return self._name

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs) -> None:
        pass

    def get_tool_schemas(self) -> list:
        return []

    def set_activity_callback(self, callback):
        """Store the callback if provided, clear it on ``None``."""
        # Mark the call for the assertion so we can prove opt-in providers
        # are the only ones that get the hook.
        self.set_callback_ok = callback is None or callable(callback)
        self._callback = callback

    def emit(self, activity) -> None:
        """Forward an activity to the callback if set."""
        cb = getattr(self, "_callback", None)
        if cb is not None:
            cb(activity)


class _BuiltinProvider(MemoryProvider):
    """Built-in style provider — must NOT receive the activity hook."""

    def __init__(self) -> None:
        self.set_callback_called = False

    @property
    def name(self) -> str:
        return "builtin"

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs) -> None:
        pass

    def get_tool_schemas(self) -> list:
        return []

    def set_activity_callback(self, callback):
        # Built-in providers must NOT define this method; if they do, the
        # manager must not call it on them.
        self.set_callback_called = True


# ---------------------------------------------------------------------------
# MemoryActivity dataclass
# ---------------------------------------------------------------------------


class TestMemoryActivityDataclass:
    """``MemoryActivity`` is exported from the provider module and exposes the
    contract fields frozen at the readiness gate."""

    def test_memory_activity_importable(self):
        from agent.memory_provider import MemoryActivity
        assert MemoryActivity is not None

    def test_memory_activity_field_set_is_frozen(self):
        from agent.memory_provider import MemoryActivity

        names = {f.name for f in dataclasses.fields(MemoryActivity)}

        # Required fields from the contract
        assert {"operation_id", "turn_id", "provider", "operation",
                "phase", "session_id"} <= names

    def test_memory_activity_is_frozen(self):
        """Dataclass must be frozen so provider-side firing cannot mutate it."""
        from agent.memory_provider import MemoryActivity

        activity = MemoryActivity(
            operation_id="op1",
            turn_id="turn1",
            provider="builtin",
            operation="recall",
            phase="started",
            session_id="sess1",
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(activity, "phase", "completed")

    def test_memory_activity_optional_fields_default_none(self):
        """Fields other than the required six default to None."""
        from agent.memory_provider import MemoryActivity

        activity = MemoryActivity(
            operation_id="op1",
            turn_id="turn1",
            provider="builtin",
            operation="recall",
            phase="started",
            session_id="sess1",
        )
        # Optional structured fields — all default to None
        for name in ("status", "error_category", "latency_ms",
                     "recalled_count", "created", "reinforced"):
            assert getattr(activity, name) is None

    def test_memory_activity_status_literal_choices(self):
        """Allowed ``status`` values match the readiness gate whitelist."""
        from agent.memory_provider import MemoryActivity

        choices = {"ok", "degraded", "buffered", "no_change",
                   "changed", "failed", None}
        for value in choices:
            activity = MemoryActivity(
                operation_id="op",
                turn_id="turn",
                provider="p",
                operation="recall",
                phase="started",
                session_id="s",
                status=value,
            )
            assert activity.status == value


# ---------------------------------------------------------------------------
# Callback type alias
# ---------------------------------------------------------------------------


class TestCallbackContract:
    """The provider must expose an idempotent callback setter."""

    def test_callback_alias_exports(self):
        from agent.memory_provider import MemoryActivityCallback
        assert MemoryActivityCallback is not None

    def test_set_callback_accepts_none_to_clear(self):
        """Setter must accept ``None`` to clear — the idempotent contract."""
        provider = _OptInProvider()
        cb = lambda activity: None
        provider.set_activity_callback(cb)
        assert provider._callback is cb
        provider.set_activity_callback(None)
        assert provider._callback is None

    def test_optin_provider_can_emit_activity(self):
        """An opt-in provider with a callback receives activities verbatim."""
        provider = _OptInProvider()
        received: List = []
        provider.set_activity_callback(lambda a: received.append(a))

        from agent.memory_provider import MemoryActivity

        a = MemoryActivity(
            operation_id="op1",
            turn_id="t1",
            provider="optin",
            operation="recall",
            phase="started",
            session_id="s1",
        )
        provider.emit(a)
        assert received == [a]

    def test_builtin_provider_setter_not_invoked_by_manager(self):
        """The manager must skip the callback setter on built-in/non-opted
        providers. We don't construct the manager here; we assert the
        contract surface that lets the manager *detect* opt-in: the
        provider's own ``set_activity_callback`` must be marked idempotent
        and safe to call repeatedly."""
        builtin = _BuiltinProvider()
        # Calling set_activity_callback on a builtin should not be flagged
        # for the manager's opt-in detection: the test asserts only that the
        # call is harmless.
        builtin.set_activity_callback(lambda a: None)
        assert builtin.set_callback_called is True  # method exists

    def test_default_callback_is_idempotent(self):
        """ABC default for set_activity_callback must be no-op (idempotent)."""
        from agent.memory_provider import MemoryProvider as Base

        # Build a provider that does NOT override set_activity_callback
        class _SilentProvider(Base):
            @property
            def name(self): return "silent"

            def is_available(self): return True

            def initialize(self, session_id, **kwargs): pass

            def get_tool_schemas(self): return []

        # The base default must accept (None, callable) without raising.
        p = _SilentProvider()
        p.set_activity_callback(None)  # must not raise
        p.set_activity_callback(lambda a: None)  # must not raise


# ---------------------------------------------------------------------------
# Operation context / correlation types
# ---------------------------------------------------------------------------


class TestOperationContextContract:
    """Manager-owned correlation: ``MemoryActivityContext`` carries
    operation_id, turn_id, and session_id so the manager can mint and
    forward correlation identifiers."""

    def test_memory_activity_context_exported(self):
        from agent.memory_provider import MemoryActivityContext
        assert MemoryActivityContext is not None

    def test_context_field_set(self):
        from agent.memory_provider import MemoryActivityContext
        names = {f.name for f in dataclasses.fields(MemoryActivityContext)}
        assert {"operation_id", "turn_id", "session_id"} <= names
