"""One Alpaca trade_updates websocket per connected user (paper only)."""
from __future__ import annotations

import asyncio
import logging
from typing import Awaitable, Callable

from app.adapters.alpaca_client import TradeUpdateInfo, convert_trade_update, make_trade_stream

log = logging.getLogger(__name__)

OnUpdate = Callable[[int, TradeUpdateInfo], Awaitable[None]]


class TradeStreamManager:
    def __init__(self, accounts, on_update: OnUpdate, stream_factory=make_trade_stream) -> None:
        self.accounts = accounts
        self.on_update = on_update
        self.stream_factory = stream_factory
        self._streams: dict[int, object] = {}
        self._tasks: dict[int, asyncio.Task] = {}

    def is_running(self, tg_id: int) -> bool:
        t = self._tasks.get(tg_id)
        return t is not None and not t.done()

    def start(self, tg_id: int) -> None:
        """(Re)start the stream for a user. Must be called from the running event loop."""
        self.stop(tg_id)
        key_id, secret = self.accounts.get_credentials(tg_id)
        stream = self.stream_factory(key_id, secret)

        async def handler(update) -> None:
            try:
                info = convert_trade_update(update)
            except Exception:
                log.exception("bad trade update for user %s", tg_id)
                return
            await self.on_update(tg_id, info)

        stream.subscribe_trade_updates(handler)
        self._streams[tg_id] = stream
        self._tasks[tg_id] = asyncio.create_task(self._run(tg_id, stream),
                                                 name=f"trade-stream-{tg_id}")
        log.info("trade_updates stream started for user %s", tg_id)

    async def _run(self, tg_id: int, stream) -> None:
        try:
            await stream._run_forever()
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("trade_updates stream for user %s crashed", tg_id)

    def stop(self, tg_id: int) -> None:
        stream = self._streams.pop(tg_id, None)
        task = self._tasks.pop(tg_id, None)
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                log.exception("stream.stop failed for user %s", tg_id)
        if task is not None:
            task.cancel()

    def start_all(self) -> int:
        n = 0
        for tg_id in self.accounts.connected_user_ids():
            try:
                self.start(tg_id)
                n += 1
            except Exception as exc:
                log.warning("can't start stream for user %s: %r", tg_id, exc)
        return n

    def stop_all(self) -> None:
        for tg_id in list(self._tasks):
            self.stop(tg_id)
