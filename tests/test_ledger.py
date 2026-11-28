"""Ledger tests. Every expected number is computed by hand in the comment above the assert.

Formulas:
  buy:  avg1 = (q0*p0 + q*p + fees) / (q0 + q)
  sell: realized = (p - avg) * q - fees, avg unchanged
"""
from __future__ import annotations

from decimal import Decimal as D

import pytest
from sqlalchemy import select

from app.db.models import Position, Trade, init_db, make_session_factory
from app.services.ledger import (
    LedgerError,
    MissingPriceError,
    OversellError,
    PositionState,
    TradeInput,
    apply_trade,
    load_positions,
    portfolio_unrealized_pnl,
    portfolio_value,
    position_weights,
    record_trade,
    replay_trades,
    unrealized_pnl,
)


def buy(sym, qty, price, fees="0"):
    return TradeInput("buy", sym, D(qty), D(price), D(fees))


def sell(sym, qty, price, fees="0"):
    return TradeInput("sell", sym, D(qty), D(price), D(fees))


# 1 ---------------------------------------------------------------------------
def test_first_buy_opens_position():
    # empty + buy 10 @ 100, no fees -> qty 10, avg (0 + 1000 + 0)/10 = 100
    r = apply_trade(None, buy("AAPL", "10", "100"))
    assert r.position == PositionState("AAPL", D("10"), D("100"))
    assert r.realized_pnl == 0


# 2 ---------------------------------------------------------------------------
def test_buy_fees_are_capitalised_into_avg_cost():
    # buy 10 @ 100, fees 5 -> avg = (1000 + 5) / 10 = 100.5
    r = apply_trade(None, buy("AAPL", "10", "100", "5"))
    assert r.position.avg_cost == D("100.5")
    assert r.position.cost_basis == D("1005")


# 3 ---------------------------------------------------------------------------
def test_two_buys_different_prices():
    # 10 @ 100 -> avg 100
    # + 30 @ 120 -> avg = (10*100 + 30*120) / 40 = (1000 + 3600) / 40 = 4600/40 = 115
    p = apply_trade(None, buy("MSFT", "10", "100")).position
    p = apply_trade(p, buy("MSFT", "30", "120")).position
    assert p.qty == D("40")
    assert p.avg_cost == D("115")


# 4 ---------------------------------------------------------------------------
def test_three_buys_with_fees_non_terminating_intermediate():
    # 10 @ 100 fee 1 -> avg = 1001/10 = 100.1
    # +5 @ 110 fee 1 -> avg = (1001 + 550 + 1)/15 = 1552/15 = 103.4666...
    # +5 @ 90  fee 2 -> avg = (1552 + 450 + 2)/20 = 2004/20 = 100.2
    p = apply_trade(None, buy("NVDA", "10", "100", "1")).position
    assert p.avg_cost == D("100.1")
    p = apply_trade(p, buy("NVDA", "5", "110", "1")).position
    assert p.avg_cost.quantize(D("0.0001")) == D("103.4667")
    p = apply_trade(p, buy("NVDA", "5", "90", "2")).position
    assert p.qty == D("20")
    # Decimal keeps 28 significant digits, so the repeating 1552/15 doesn't drift
    assert p.avg_cost.quantize(D("0.00000001")) == D("100.2")


# 5 ---------------------------------------------------------------------------
def test_partial_sell_keeps_avg_and_realizes_pnl():
    # position 40 @ 115; sell 10 @ 130 fee 2
    # realized = (130 - 115) * 10 - 2 = 150 - 2 = 148; qty 30; avg stays 115
    p = PositionState("MSFT", D("40"), D("115"))
    r = apply_trade(p, sell("MSFT", "10", "130", "2"))
    assert r.realized_pnl == D("148")
    assert r.position == PositionState("MSFT", D("30"), D("115"))


# 6 ---------------------------------------------------------------------------
def test_full_sell_closes_position_and_pnl_matches_cash_flows():
    # buy 10 @ 100 fee 5 -> avg 100.5 (paid 1005)
    # sell 10 @ 110 fee 5 -> realized = (110 - 100.5)*10 - 5 = 95 - 5 = 90
    # cash check: received 1100 - 5 = 1095; 1095 - 1005 = 90  ✓
    p = apply_trade(None, buy("AAPL", "10", "100", "5")).position
    r = apply_trade(p, sell("AAPL", "10", "110", "5"))
    assert r.realized_pnl == D("90")
    assert r.position.is_flat
    assert r.position.avg_cost == 0  # flat position has no cost basis


# 7 ---------------------------------------------------------------------------
def test_sell_at_loss():
    # 20 @ 50; sell 5 @ 40 fee 1 -> realized = (40 - 50)*5 - 1 = -50 - 1 = -51
    p = PositionState("TSLA", D("20"), D("50"))
    r = apply_trade(p, sell("TSLA", "5", "40", "1"))
    assert r.realized_pnl == D("-51")
    assert r.position.qty == D("15")
    assert r.position.avg_cost == D("50")


# 8 ---------------------------------------------------------------------------
def test_oversell_raises_and_no_shorts():
    # holding 10, selling 11 -> would be -1 -> forbidden
    p = PositionState("AAPL", D("10"), D("100"))
    with pytest.raises(OversellError):
        apply_trade(p, sell("AAPL", "11", "100"))
    # selling from nothing is also a short
    with pytest.raises(OversellError):
        apply_trade(None, sell("AAPL", "1", "100"))


# 9 ---------------------------------------------------------------------------
def test_rebuy_after_full_close_starts_fresh_cost_basis():
    # buy 10 @ 100, sell 10 @ 120 (realized (120-100)*10 = 200), then buy 5 @ 80
    # new avg = (0*0 + 5*80)/5 = 80  (old 100 must not leak in)
    p = apply_trade(None, buy("AMD", "10", "100")).position
    r = apply_trade(p, sell("AMD", "10", "120"))
    assert r.realized_pnl == D("200")
    p = apply_trade(r.position, buy("AMD", "5", "80")).position
    assert p == PositionState("AMD", D("5"), D("80"))


# 10 --------------------------------------------------------------------------
def test_fractional_shares():
    # 0.5 @ 200.10 -> avg 200.10
    # +1.5 @ 199.90 -> avg = (0.5*200.10 + 1.5*199.90)/2 = (100.05 + 299.85)/2 = 399.90/2 = 199.95
    p = apply_trade(None, buy("SPY", "0.5", "200.10")).position
    p = apply_trade(p, buy("SPY", "1.5", "199.90")).position
    assert p.qty == D("2.0")
    assert p.avg_cost == D("199.95")
    # sell 0.25 @ 210 -> realized = (210 - 199.95)*0.25 = 10.05*0.25 = 2.5125
    r = apply_trade(p, sell("SPY", "0.25", "210"))
    assert r.realized_pnl == D("2.5125")
    assert r.position.qty == D("1.75")


# 11 --------------------------------------------------------------------------
def test_unrealized_pnl():
    # 30 @ 115: price 125 -> (125-115)*30 = 300; price 100 -> (100-115)*30 = -450
    p = PositionState("MSFT", D("30"), D("115"))
    assert unrealized_pnl(p, D("125")) == D("300")
    assert unrealized_pnl(p, D("100")) == D("-450")
    assert unrealized_pnl(p, D("115")) == 0


# 12 --------------------------------------------------------------------------
def test_portfolio_value_and_weights():
    # AAPL 10 * 200 = 2000; MSFT 5 * 400 = 2000; cash 1000 -> total 5000
    # weights: AAPL 2000/5000 = 0.4, MSFT 0.4 (cash takes the remaining 0.2)
    # without cash: total 4000 -> 0.5 / 0.5
    positions = [
        PositionState("AAPL", D("10"), D("150")),
        PositionState("MSFT", D("5"), D("300")),
        PositionState("NVDA", D("0"), D("0")),  # flat -> ignored, needs no price
    ]
    prices = {"AAPL": D("200"), "MSFT": D("400")}
    assert portfolio_value(positions, prices, cash=D("1000")) == D("5000")
    assert position_weights(positions, prices, cash=D("1000")) == {
        "AAPL": D("0.4"), "MSFT": D("0.4"),
    }
    w = position_weights(positions, prices)
    assert w == {"AAPL": D("0.5"), "MSFT": D("0.5")}
    assert sum(w.values()) == 1
    # unrealized: AAPL (200-150)*10 = 500; MSFT (400-300)*5 = 500 -> 1000
    assert portfolio_unrealized_pnl(positions, prices) == D("1000")


def test_weights_empty_portfolio_and_missing_price():
    assert position_weights([], {}) == {}
    with pytest.raises(MissingPriceError):
        portfolio_value([PositionState("AAPL", D("1"), D("1"))], {})


# 13 --------------------------------------------------------------------------
def test_replay_trades_rebuilds_positions():
    # AAPL: buy 10@100, buy 10@110 -> avg (1000+1100)/20 = 105; sell 5@120 fee 1
    #       realized = (120-105)*5 - 1 = 74; left 15 @ 105
    # MSFT: buy 2@400, sell 2@390 -> realized (390-400)*2 = -20; closed
    # total realized = 74 - 20 = 54
    trades = [
        buy("AAPL", "10", "100"), buy("MSFT", "2", "400"), buy("AAPL", "10", "110"),
        sell("AAPL", "5", "120", "1"), sell("MSFT", "2", "390"),
    ]
    positions, realized = replay_trades(trades)
    assert positions == {"AAPL": PositionState("AAPL", D("15"), D("105"))}
    assert realized == D("54")


# 14 --------------------------------------------------------------------------
@pytest.mark.parametrize("kwargs", [
    dict(side="buy", symbol="AAPL", qty=D("0"), price=D("1")),
    dict(side="buy", symbol="AAPL", qty=D("-1"), price=D("1")),
    dict(side="buy", symbol="AAPL", qty=D("1"), price=D("0")),
    dict(side="buy", symbol="AAPL", qty=D("1"), price=D("1"), fees=D("-0.01")),
    dict(side="short", symbol="AAPL", qty=D("1"), price=D("1")),
    dict(side="buy", symbol="  ", qty=D("1"), price=D("1")),
    dict(side="buy", symbol="AAPL", qty=1.5, price=D("1")),  # float rejected
])
def test_invalid_trades_rejected(kwargs):
    with pytest.raises(LedgerError):
        TradeInput(**kwargs)


def test_symbol_normalised_and_mismatch_rejected():
    r = apply_trade(None, buy(" aapl ", "1", "100"))
    assert r.position.symbol == "AAPL"
    with pytest.raises(LedgerError):
        apply_trade(r.position, buy("MSFT", "1", "100"))


def test_apply_trade_does_not_mutate_input():
    p = PositionState("AAPL", D("10"), D("100"))
    apply_trade(p, buy("AAPL", "10", "200"))
    assert p == PositionState("AAPL", D("10"), D("100"))


# 15 --- DB layer on in-memory SQLite ------------------------------------------
@pytest.fixture
def session():
    engine = init_db("sqlite://")
    with make_session_factory(engine)() as s:
        yield s
    engine.dispose()


def test_record_trade_persists_trades_and_positions(session):
    # buy 10@100 fee 1 -> avg 100.1; buy 10@110 fee 1 -> (1001 + 1101)/20 = 2102/20 = 105.1
    record_trade(session, 7, buy("AAPL", "10", "100", "1"), source="manual")
    record_trade(session, 7, buy("AAPL", "10", "110", "1"), source="alpaca")
    # sell 5 @ 120 fee 1 -> realized = (120 - 105.1)*5 - 1 = 74.5 - 1 = 73.5
    r = record_trade(session, 7, sell("AAPL", "5", "120", "1"), source="alpaca")
    session.commit()
    assert r.realized_pnl == D("73.5")

    pos = session.get(Position, (7, "AAPL"))
    assert (pos.qty, pos.avg_cost) == (D("15"), D("105.1"))
    assert len(session.scalars(select(Trade)).all()) == 3

    # DB positions == replay of DB trades (basis for reconciliation)
    db_trades = [TradeInput(t.side, t.symbol, t.qty, t.price, t.fees)
                 for t in session.scalars(select(Trade).order_by(Trade.id))]
    replayed, _ = replay_trades(db_trades)
    assert replayed == load_positions(session, 7)


def test_record_trade_full_close_deletes_row(session):
    record_trade(session, 7, buy("MSFT", "3", "400"), source="manual")
    record_trade(session, 7, sell("MSFT", "3", "410"), source="manual")
    session.commit()
    assert session.get(Position, (7, "MSFT")) is None
    assert load_positions(session, 7) == {}


def test_record_trade_oversell_writes_nothing(session):
    record_trade(session, 7, buy("NVDA", "1", "120"), source="manual")
    session.commit()
    with pytest.raises(OversellError):
        record_trade(session, 7, sell("NVDA", "2", "120"), source="manual")
    session.rollback()
    assert len(session.scalars(select(Trade)).all()) == 1
    assert session.get(Position, (7, "NVDA")).qty == D("1")


def test_positions_are_per_user(session):
    record_trade(session, 1, buy("AAPL", "1", "100"), source="manual")
    record_trade(session, 2, buy("AAPL", "5", "200"), source="manual")
    session.commit()
    assert load_positions(session, 1)["AAPL"].qty == D("1")
    assert load_positions(session, 2)["AAPL"].avg_cost == D("200")
