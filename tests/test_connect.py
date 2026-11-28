"""Phase 3: key encryption, Alpaca paper guard, /connect FSM, /status, /disconnect.
No network: Alpaca is replaced by fakes, Telegram by FakeSession from test_bots."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from decimal import Decimal
from itertools import count
from types import SimpleNamespace

import pytest
from aiogram import Bot
from aiogram.types import Chat, Message, MessageEntity, Update, User as TgUser
from alpaca.common.exceptions import APIError
from sqlalchemy import select

from app.adapters import alpaca_client as ac
from app.adapters.alpaca_client import (
    AccountSummary,
    AlpacaAuthError,
    AlpacaUnavailable,
    LiveTradingForbidden,
    check_key_format,
    ensure_paper,
    fetch_account_summary,
    make_trading_client,
)
from app.bots.dispatcher import build_dispatcher
from app.core.crypto import Crypto, CryptoNotConfigured, DecryptionError, generate_key
from app.core.events import EventBus
from app.core.roles import Role
from app.core.speaker import Speaker
from app.db.models import AuditLog, User, init_db, make_session_factory
from app.services.accounts import AccountService, KeysUnreadable, NotConnected
from tests.test_bots import GROUP_ID, TOKENS, USERNAMES, FakeSession

# Fake paper credentials (format-valid, never sent anywhere)
KEY_ID = "PKTESTKEY1234567890X"
SECRET = "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8s9T0"
WRONG_SECRET = "Z" * 40
SUMMARY = AccountSummary(status="ACTIVE", equity=Decimal("100000"),
                         buying_power=Decimal("200000"), cash=Decimal("100000"))
TG_USER = TgUser(id=555, is_bot=False, first_name="Aldiyar", username="aldiyar")


# --- crypto ------------------------------------------------------------------

def test_encrypt_decrypt_roundtrip():
    c = Crypto(generate_key())
    token = c.encrypt(SECRET)
    assert token != SECRET and SECRET not in token
    assert c.decrypt(token) == SECRET
    assert c.encrypt(SECRET) != token  # Fernet uses a random IV


def test_decrypt_with_other_key_fails():
    token = Crypto(generate_key()).encrypt(SECRET)
    with pytest.raises(DecryptionError):
        Crypto(generate_key()).decrypt(token)
    with pytest.raises(DecryptionError):
        Crypto(generate_key()).decrypt("garbage")


@pytest.mark.parametrize("bad", [None, "", "not-a-fernet-key"])
def test_crypto_requires_valid_key(bad):
    with pytest.raises(CryptoNotConfigured):
        Crypto(bad)


# --- Alpaca adapter: paper only -----------------------------------------------

def test_client_is_always_paper():
    client = make_trading_client(KEY_ID, SECRET)
    assert ensure_paper(client) is client
    assert client._base_url.value == "https://paper-api.alpaca.markets"


def test_live_endpoint_refused():
    fake_live = SimpleNamespace(_base_url=ac.BaseURL.TRADING_LIVE)
    with pytest.raises(LiveTradingForbidden):
        ensure_paper(fake_live)
    with pytest.raises(LiveTradingForbidden):
        ensure_paper(SimpleNamespace(_base_url="https://evil.example"))


def test_live_key_id_refused_before_any_request():
    with pytest.raises(LiveTradingForbidden):
        make_trading_client("AK" + KEY_ID[2:], SECRET)


@pytest.mark.parametrize("key,secret", [("pk-lower", SECRET), (KEY_ID, "short"), ("", "")])
def test_malformed_keys_rejected(key, secret):
    with pytest.raises(AlpacaAuthError):
        check_key_format(key, secret)


class FakeTradingClient:
    _base_url = ac.BaseURL.TRADING_PAPER

    def __init__(self, behaviour):
        self.behaviour = behaviour

    def get_account(self):
        if isinstance(self.behaviour, Exception):
            raise self.behaviour
        return self.behaviour


def _api_error(status):
    http_error = SimpleNamespace(response=SimpleNamespace(status_code=status))
    return APIError('{"message": "forbidden"}', http_error)


def test_fetch_summary_maps_errors():
    with pytest.raises(AlpacaAuthError):
        fetch_account_summary(FakeTradingClient(_api_error(401)))
    with pytest.raises(AlpacaAuthError):
        fetch_account_summary(FakeTradingClient(_api_error(403)))
    with pytest.raises(AlpacaUnavailable):
        fetch_account_summary(FakeTradingClient(_api_error(500)))
    with pytest.raises(AlpacaUnavailable):
        fetch_account_summary(FakeTradingClient(ConnectionError("no network")))


def test_fetch_summary_parses_decimals():
    acc = SimpleNamespace(status=SimpleNamespace(value="ACTIVE"), equity="100000.5",
                          buying_power="200001", cash="99999.99", currency="USD")
    s = fetch_account_summary(FakeTradingClient(acc))
    assert s == AccountSummary("ACTIVE", Decimal("100000.5"), Decimal("200001"),
                               Decimal("99999.99"))


# --- AccountService ---------------------------------------------------------------

def fake_alpaca():
    """client_factory + summary_fetcher pair. Only (KEY_ID, SECRET) is a valid account."""
    calls = []

    def factory(key_id, secret):
        check_key_format(key_id, secret)  # keeps the live-key / format guard
        calls.append((key_id, secret))
        return SimpleNamespace(key_id=key_id, secret=secret)

    def fetcher(client):
        if (client.key_id, client.secret) != (KEY_ID, SECRET):
            raise AlpacaAuthError("rejected")
        return SUMMARY

    return factory, fetcher, calls


@pytest.fixture
def svc():
    engine = init_db("sqlite://")
    sf = make_session_factory(engine)
    factory, fetcher, calls = fake_alpaca()
    service = AccountService(sf, Crypto(generate_key()), factory, fetcher)
    yield service
    engine.dispose()


def _raw_user(svc, tg_id):
    with svc.session_factory() as s:
        return s.get(User, tg_id)


def test_connect_stores_encrypted_keys(svc):
    assert svc.connect(1, KEY_ID, SECRET) == SUMMARY
    row = _raw_user(svc, 1)
    assert row.alpaca_key_enc and KEY_ID not in row.alpaca_key_enc
    assert row.alpaca_secret_enc and SECRET not in row.alpaca_secret_enc
    assert svc.is_connected(1)
    client = svc.get_alpaca_client(1)
    assert (client.key_id, client.secret) == (KEY_ID, SECRET)


def test_invalid_key_refused_and_nothing_stored(svc):
    with pytest.raises(AlpacaAuthError):
        svc.connect(1, KEY_ID, WRONG_SECRET)
    assert _raw_user(svc, 1) is None
    assert not svc.is_connected(1)


def test_failed_reconnect_keeps_previous_keys(svc):
    svc.connect(1, KEY_ID, SECRET)
    with pytest.raises(AlpacaAuthError):
        svc.connect(1, KEY_ID, WRONG_SECRET)
    assert svc.get_alpaca_client(1).secret == SECRET


def test_live_key_refused_by_service(svc):
    with pytest.raises(LiveTradingForbidden):
        svc.connect(1, "AK" + KEY_ID[2:], SECRET)
    assert _raw_user(svc, 1) is None


def test_disconnect_and_not_connected(svc):
    with pytest.raises(NotConnected):
        svc.get_alpaca_client(1)
    assert svc.disconnect(1) is False
    svc.connect(1, KEY_ID, SECRET)
    assert svc.disconnect(1) is True
    assert not svc.is_connected(1)
    with pytest.raises(NotConnected):
        svc.get_alpaca_client(1)


def test_changed_fernet_key_means_reconnect(svc):
    svc.connect(1, KEY_ID, SECRET)
    svc.crypto = Crypto(generate_key())
    with pytest.raises(KeysUnreadable):
        svc.get_alpaca_client(1)


# --- Telegram flow -----------------------------------------------------------------

@pytest.fixture
def tg(tmp_path):
    # file DB: handlers run AccountService in a worker thread (asyncio.to_thread)
    sent: list = []
    speaker, bus = Speaker(), EventBus()
    bots = {r: Bot(TOKENS[r], session=FakeSession(USERNAMES[r], sent)) for r in Role}
    for r, b in bots.items():
        speaker.register(r, b)
    asyncio.run(speaker.load_identities())
    engine = init_db(f"sqlite:///{(tmp_path / 'desk.db').as_posix()}")
    sf = make_session_factory(engine)
    factory, fetcher, calls = fake_alpaca()
    accounts = AccountService(sf, Crypto(generate_key()), factory, fetcher)
    dp = build_dispatcher(allowed_chat_id=GROUP_ID, session_factory=sf, bus=bus,
                          speaker=speaker, accounts=accounts)
    ids = count(1)
    loop = asyncio.new_event_loop()

    def feed(text, private=True, role=Role.TRADER):
        chat = (Chat(id=TG_USER.id, type="private") if private
                else Chat(id=GROUP_ID, type="supergroup"))
        entities = None
        if text.startswith("/"):
            entities = [MessageEntity(type="bot_command", offset=0,
                                      length=len(text.split()[0]))]
        msg = Message(message_id=next(ids), date=datetime.now(timezone.utc), chat=chat,
                      from_user=TG_USER, text=text, entities=entities)
        loop.run_until_complete(dp.feed_update(bots[role], Update(update_id=next(ids),
                                                                  message=msg)))
        return msg.message_id

    def replies():
        return [t for (u, _, t) in sent if u == USERNAMES[Role.TRADER]]

    yield SimpleNamespace(feed=feed, replies=replies, sent=sent, accounts=accounts, sf=sf,
                          deleted=bots[Role.TRADER].session.deleted, calls=calls)
    loop.close()
    engine.dispose()


def test_connect_in_group_is_refused(tg):
    tg.feed("/connect", private=False)
    (reply,) = tg.replies()
    assert "личк" in reply and f"@{USERNAMES[Role.TRADER]}" in reply
    # no dialog was started: a key-looking text in the group is treated as a leak, not a key
    tg.feed(KEY_ID, private=False)
    assert "скомпрометирован" in tg.replies()[-1]
    assert tg.calls == []
    assert not tg.accounts.is_connected(TG_USER.id)


def test_full_connect_flow_private(tg):
    tg.feed("/connect")
    key_msg = tg.feed(KEY_ID)
    secret_msg = tg.feed(SECRET)
    # both key messages were deleted from the chat
    assert (TG_USER.id, key_msg) in tg.deleted and (TG_USER.id, secret_msg) in tg.deleted
    assert "подключён" in tg.replies()[-1] and "$100,000.00" in tg.replies()[-1]
    assert tg.calls == [(KEY_ID, SECRET)]
    with tg.sf() as s:
        row = s.get(User, TG_USER.id)
        assert KEY_ID not in row.alpaca_key_enc and SECRET not in row.alpaca_secret_enc
    # /status works and /disconnect removes keys
    tg.feed("/status")
    assert "Equity: $100,000.00" in tg.replies()[-1]
    assert "Buying power: $200,000.00" in tg.replies()[-1]
    tg.feed("/disconnect")
    assert "удалены" in tg.replies()[-1]
    tg.feed("/status")
    assert "не подключён" in tg.replies()[-1]


def test_connect_with_invalid_key_is_refused(tg):
    tg.feed("/connect")
    tg.feed(KEY_ID)
    tg.feed(WRONG_SECRET)
    assert "не приняла" in tg.replies()[-1] and "Ничего не сохранено" in tg.replies()[-1]
    assert not tg.accounts.is_connected(TG_USER.id)
    # dialog is over: next text is not treated as a secret
    tg.feed("привет")
    assert len(tg.calls) == 1


def test_connect_with_live_key_is_refused(tg):
    tg.feed("/connect")
    tg.feed("AK" + KEY_ID[2:])
    assert "live" in tg.replies()[-1]
    assert tg.calls == []
    assert not tg.accounts.is_connected(TG_USER.id)


def test_cancel_connect(tg):
    tg.feed("/connect")
    tg.feed(KEY_ID)
    tg.feed("/cancel")
    assert "отменено" in tg.replies()[-1]
    assert tg.calls == [] and not tg.accounts.is_connected(TG_USER.id)


def test_keys_never_reach_audit_log(tg):
    tg.feed("/connect")
    tg.feed(KEY_ID)
    tg.feed(SECRET)
    tg.feed(SECRET, private=False)  # leaked into the group by mistake
    with tg.sf() as s:
        payloads = [r.payload_json for r in s.scalars(select(AuditLog))]
    blob = "\n".join(payloads)
    assert KEY_ID not in blob and SECRET not in blob
    texts = [json.loads(p)["text"] for p in payloads]
    assert texts.count("[redacted]") == 3 and "/connect" in texts


def test_status_without_fernet_key():
    engine = init_db("sqlite://")
    svc = AccountService(make_session_factory(engine), None)
    assert not svc.configured
    with pytest.raises(CryptoNotConfigured):
        svc.connect(1, KEY_ID, SECRET)
    engine.dispose()
