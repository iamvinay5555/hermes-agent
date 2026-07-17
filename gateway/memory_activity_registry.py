"""Bounded, thread-safe memory activity presentation registry.

The registry is presentation-only and memory-only. It stores a strict public
field allowlist, route/turn correlation, one Telegram bubble id, a truthful
final-delivery latch, and bounded lifecycle state. It never stores queries,
assistant text, memory content or ids, tenant metadata, or exception details.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

RouteKey = Tuple[str, str, str, str]
TurnKey = Tuple[RouteKey, str]

_ALLOWED_FIELDS = frozenset(
    {
        "operation_id",
        "turn_id",
        "provider",
        "operation",
        "phase",
        "session_id",
        "status",
        "error_category",
        "latency_ms",
        "recalled_count",
        "created",
        "reinforced",
    }
)
_SAFE_LABEL_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_ALLOWED_STATUS = frozenset(
    {"ok", "degraded", "buffered", "no_change", "changed", "failed"}
)


@dataclass(frozen=True)
class RegistryUpdate:
    route: RouteKey
    turn_id: str
    payloads: tuple[Dict[str, Any], ...]
    message_id: Optional[str]


@dataclass
class _TurnState:
    created_at: float
    updated_at: float
    payloads: "OrderedDict[tuple[str, str], Dict[str, Any]]" = field(
        default_factory=OrderedDict
    )
    message_id: Optional[str] = None
    final_delivered: bool = False
    event_count: int = 0


def _safe_opaque(value: Any, *, max_length: int = 512) -> Optional[str]:
    if not isinstance(value, str) or not value or len(value) > max_length:
        return None
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        return None
    return value


def _safe_count(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 0 <= value <= 1_000_000_000 else None


def sanitize_activity(activity: Any) -> Dict[str, Any]:
    if isinstance(activity, dict):
        source = activity
    else:
        source = {key: getattr(activity, key, None) for key in _ALLOWED_FIELDS}

    operation_id = _safe_opaque(source.get("operation_id"))
    turn_id = _safe_opaque(source.get("turn_id"))
    session_id = _safe_opaque(source.get("session_id"))
    operation = source.get("operation")
    phase = source.get("phase")
    if (
        operation_id is None
        or turn_id is None
        or session_id is None
        or operation not in {"recall", "observe"}
        or phase not in {"started", "completed", "failed"}
    ):
        return {}

    provider_value = source.get("provider")
    provider = (
        provider_value
        if isinstance(provider_value, str) and _SAFE_LABEL_RE.fullmatch(provider_value)
        else "memory"
    )
    payload: Dict[str, Any] = {
        "operation_id": operation_id,
        "turn_id": turn_id,
        "provider": provider,
        "operation": operation,
        "phase": phase,
        "session_id": session_id,
    }

    status = source.get("status")
    if status in _ALLOWED_STATUS:
        payload["status"] = status

    if source.get("error_category") is not None:
        category = source.get("error_category")
        payload["error_category"] = (
            category
            if isinstance(category, str) and _SAFE_LABEL_RE.fullmatch(category)
            else "unknown"
        )

    latency = source.get("latency_ms")
    if (
        not isinstance(latency, bool)
        and isinstance(latency, (int, float))
        and math.isfinite(float(latency))
        and 0 <= float(latency) <= 86_400_000
    ):
        payload["latency_ms"] = latency

    for key in ("recalled_count", "created", "reinforced"):
        if (count := _safe_count(source.get(key))) is not None:
            payload[key] = count
    return payload


def format_memory_activity(payload: Dict[str, Any], *, verbose: bool = False) -> str:
    payload = sanitize_activity(payload)
    if not payload:
        return ""
    provider = str(payload.get("provider") or "memory")
    operation = payload.get("operation")
    phase = payload.get("phase")
    status = payload.get("status")
    latency = payload.get("latency_ms")
    elapsed = (
        f" · {round(float(latency))}ms"
        if verbose and isinstance(latency, (int, float))
        else ""
    )

    if phase == "started":
        if operation == "recall":
            return f"⚡ {provider} recall…"
        return f"💾 {provider} observe…" if verbose else ""
    if phase == "failed" or status == "degraded":
        category = str(payload.get("error_category") or "unknown")
        if operation == "recall":
            return f"⚠️ {provider} recall unavailable · continuing without memory ({category}){elapsed}"
        return (
            f"⚠️ {provider} observe failed · memory update unavailable ({category}){elapsed}"
            if verbose
            else ""
        )
    if operation == "recall":
        detail = ""
        if verbose and payload.get("recalled_count") is not None:
            count = int(payload["recalled_count"])
            noun = "memory" if count == 1 else "memories"
            detail = f" · {count} {noun}"
        return f"⚡ {provider} recall ✓{detail}{elapsed}"
    if status == "changed":
        created = int(payload.get("created") or 0)
        reinforced = int(payload.get("reinforced") or 0)
        if created + reinforced < 1:
            return ""
        return (
            f"💾 {provider} observed ✓ · {created} created · "
            f"{reinforced} reinforced{elapsed}"
        )
    if not verbose:
        return ""
    if status == "buffered":
        return f"💾 {provider} observe buffered{elapsed}"
    return f"💾 {provider} observe · no durable change{elapsed}"


class MemoryActivityRegistry:
    """Correlate bounded activity state across provider and gateway threads."""

    def __init__(
        self,
        *,
        max_entries: int = 64,
        ttl_seconds: float = 900.0,
        max_events_per_turn: int = 8,
    ) -> None:
        if max_entries < 1 or ttl_seconds <= 0 or max_events_per_turn < 1:
            raise ValueError("registry bounds must be positive")
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.max_events_per_turn = max_events_per_turn
        self._lock = threading.Lock()
        self._turns: "OrderedDict[TurnKey, _TurnState]" = OrderedDict()

    def _purge_locked(self, now: float) -> None:
        cutoff = now - self.ttl_seconds
        for key, state in list(self._turns.items()):
            if state.updated_at < cutoff:
                self._turns.pop(key, None)
        while len(self._turns) > self.max_entries:
            self._turns.popitem(last=False)

    def _update_locked(self, route: RouteKey, turn_id: str, state: _TurnState) -> RegistryUpdate:
        return RegistryUpdate(
            route=route,
            turn_id=turn_id,
            payloads=tuple(state.payloads.values()),
            message_id=state.message_id,
        )

    def reset_turn(self, route: RouteKey, turn_id: str) -> None:
        with self._lock:
            self._purge_locked(time.monotonic())
            self._turns.pop((route, turn_id), None)

    def record(self, route: RouteKey, activity: Any) -> Optional[RegistryUpdate]:
        payload = sanitize_activity(activity)
        if not payload:
            return None
        now = time.monotonic()
        turn_id = str(payload["turn_id"])
        turn_key = (route, turn_id)
        event_key = (str(payload["operation_id"]), str(payload["phase"]))
        terminal_observe = (
            payload["operation"] == "observe"
            and payload["phase"] in {"completed", "failed"}
        )
        with self._lock:
            self._purge_locked(now)
            state = self._turns.get(turn_key)
            if state is None:
                state = _TurnState(created_at=now, updated_at=now)
                self._turns[turn_key] = state
            else:
                self._turns.move_to_end(turn_key)
            if event_key in state.payloads or state.event_count >= self.max_events_per_turn:
                return None
            state.payloads[event_key] = payload
            state.event_count += 1
            state.updated_at = now
            self._purge_locked(now)
            if terminal_observe and not state.final_delivered:
                return None
            return self._update_locked(route, turn_id, state)

    def mark_final_delivered(
        self, route: RouteKey, turn_id: str
    ) -> Optional[RegistryUpdate]:
        now = time.monotonic()
        with self._lock:
            self._purge_locked(now)
            state = self._turns.get((route, turn_id))
            if state is None:
                return None
            state.final_delivered = True
            state.updated_at = now
            self._turns.move_to_end((route, turn_id))
            return self._update_locked(route, turn_id, state)

    def route_for(self, turn_id: str, session_id: str) -> Optional[RouteKey]:
        with self._lock:
            self._purge_locked(time.monotonic())
            for (route, stored_turn), state in reversed(self._turns.items()):
                if stored_turn == turn_id and route[3] == session_id:
                    state.updated_at = time.monotonic()
                    return route
        return None

    def set_message_id(self, route: RouteKey, turn_id: str, message_id: str) -> None:
        with self._lock:
            self._purge_locked(time.monotonic())
            state = self._turns.get((route, turn_id))
            if state is not None:
                state.message_id = str(message_id)
                state.updated_at = time.monotonic()

    def message_id(self, route: RouteKey, turn_id: str) -> Optional[str]:
        with self._lock:
            self._purge_locked(time.monotonic())
            state = self._turns.get((route, turn_id))
            return state.message_id if state is not None else None

    def event_count(self, route: RouteKey, turn_id: str) -> int:
        with self._lock:
            self._purge_locked(time.monotonic())
            state = self._turns.get((route, turn_id))
            return state.event_count if state is not None else 0

    def render(self, route: RouteKey, turn_id: str, *, mode: str = "on") -> str:
        verbose = str(mode).lower() == "verbose"
        with self._lock:
            self._purge_locked(time.monotonic())
            state = self._turns.get((route, turn_id))
            payloads = tuple(state.payloads.values()) if state is not None else ()
        lines = []
        latest_by_operation: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        for payload in payloads:
            latest_by_operation[str(payload["operation_id"])] = payload
        for payload in latest_by_operation.values():
            line = format_memory_activity(payload, verbose=verbose)
            if line:
                lines.append(line)
        return "\n".join(lines)

    def __len__(self) -> int:
        with self._lock:
            self._purge_locked(time.monotonic())
            return len(self._turns)
