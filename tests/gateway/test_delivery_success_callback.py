from __future__ import annotations

import pytest

from gateway.platforms.base import BasePlatformAdapter, SendResult


class _ConcreteAdapter(BasePlatformAdapter):
    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(
        self,
        chat_id: str,
        content: str,
        reply_to: str | None = None,
        metadata: dict | None = None,
    ) -> SendResult:
        return SendResult(success=True, message_id="sent")

    async def get_chat_info(self, chat_id: str) -> dict:
        return {}


def _adapter():
    adapter = _ConcreteAdapter.__new__(_ConcreteAdapter)
    adapter._delivery_success_callbacks = {}
    return adapter


@pytest.mark.asyncio
async def test_delivery_success_callback_fires_only_when_delivery_succeeded():
    adapter = _adapter()
    seen = []
    adapter.register_delivery_success_callback("session", lambda: seen.append("ok"), generation=3)

    await adapter._finish_delivery_success_callback(
        "session", generation=3, delivered=False
    )
    assert seen == []

    adapter.register_delivery_success_callback("session", lambda: seen.append("ok"), generation=4)
    await adapter._finish_delivery_success_callback(
        "session", generation=4, delivered=True
    )
    assert seen == ["ok"]


@pytest.mark.asyncio
async def test_delivery_success_callback_awaits_async_callback():
    adapter = _adapter()
    seen = []

    async def callback():
        seen.append("async")

    adapter.register_delivery_success_callback("session", callback)
    await adapter._finish_delivery_success_callback(
        "session", generation=None, delivered=True
    )
    assert seen == ["async"]
