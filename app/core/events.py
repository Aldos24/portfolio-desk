"""In-process asyncio pub/sub.

Telegram bots never receive each other's messages, so all bot-to-bot coordination goes
through this bus. A failing subscriber is logged and never breaks the publisher or
the other subscribers.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
from collections import defaultdict
from typing import Any, Awaitable, Callable

log = logging.getLogger(__name__)

Payload = dict[str, Any]
Handler = Callable[[Payload], Awaitable[None]]

# Event names
DEMO_EVENT = "demo_event"
PING_ALL = "ping_all"
MENTION = "mention"              # group text addressed to a role bot, relayed by Trader
ORDER_FILLED = "order_filled"    # fill / partial_fill (source=alpaca) or manual trade
ORDER_UPDATE = "order_update"    # rejected / canceled / expired


class EventBus:
    def __init__(self) -> None:
        self._subs: dict[str, list[Handler]] = defaultdict(list)

    def subscribe(self, event_name: str, handler: Handler) -> None:
        if not inspect.iscoroutinefunction(handler):
            raise TypeError("event handler must be an async function")
        if handler not in self._subs[event_name]:
            self._subs[event_name].append(handler)

    def unsubscribe(self, event_name: str, handler: Handler) -> None:
        if handler in self._subs.get(event_name, []):
            self._subs[event_name].remove(handler)

    def subscribers(self, event_name: str) -> list[Handler]:
        return list(self._subs.get(event_name, []))

    def clear(self) -> None:
        self._subs.clear()

    async def publish(self, event_name: str, payload: Payload | None = None) -> int:
        """Run all subscribers concurrently and wait for them. Returns number of handlers run.

        Each handler gets its own shallow copy of the payload.
        """
        handlers = self.subscribers(event_name)
        if not handlers:
            log.debug("event %s: no subscribers", event_name)
            return 0
        base = dict(payload or {})
        results = await asyncio.gather(
            *(h(dict(base)) for h in handlers), return_exceptions=True
        )
        for h, res in zip(handlers, results):
            if isinstance(res, BaseException):
                log.error("event %s: handler %s failed: %r",
                          event_name, getattr(h, "__qualname__", h), res,
                          exc_info=res)
        return len(handlers)


bus = EventBus()


def subscribe(event_name: str, handler: Handler) -> None:
    bus.subscribe(event_name, handler)


async def publish(event_name: str, payload: Payload | None = None) -> int:
    return await bus.publish(event_name, payload)
