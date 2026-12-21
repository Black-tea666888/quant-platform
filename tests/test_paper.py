import pandas as pd
import pytest

from quant_platform.backtest import CostModel
from quant_platform.paper import PaperAccount, advance

FREE = CostModel(commission=0.0, discount=1.0, sell_tax=0.0, slippage=0.0)


def _prices(closes):
    return pd.DataFrame({"date": pd.date_range("2024-01-01", periods=len(closes), freq="D"), "close": closes})


def test_buy_then_sell_round_trip_free_costs():
    prices = _prices([100.0, 100.0, 110.0])
    position = pd.Series([1.0, 1.0, 0.0])
    account = PaperAccount.new(1000.0)
    orders = advance(account, prices, position, FREE)
    assert [o["side"] for o in orders] == ["BUY", "SELL"]
    assert account.shares == 0
    assert account.cash == pytest.approx(1100.0)


def test_orders_execute_at_the_decision_bar_close():
    prices = _prices([100.0, 120.0])
    position = pd.Series([0.0, 1.0])
    account = PaperAccount.new(1000.0)
    orders = advance(account, prices, position, FREE)
    assert len(orders) == 1
    assert orders[0]["date"] == "2024-01-02"
    assert orders[0]["price"] == pytest.approx(120.0)


def test_lot_size_is_respected():
    prices = _prices([100.0])
    account = PaperAccount.new(1000.0)
    advance(account, prices, pd.Series([1.0]), FREE, lot_size=1000)
    assert account.shares == 0  # cannot afford one full lot of 1000 at 100 with 1000 capital


def test_fees_and_tax_reduce_cash():
    costs = CostModel(commission=0.001425, discount=1.0, sell_tax=0.003, slippage=0.0)
    prices = _prices([100.0, 100.0])
    account = PaperAccount.new(10_000.0)
    advance(account, prices, pd.Series([1.0, 0.0]), costs)
    assert account.cash < 10_000.0
    assert account.shares == 0


def test_running_again_does_not_duplicate_orders(tmp_path):
    prices = _prices([100.0, 101.0, 102.0])
    position = pd.Series([1.0, 1.0, 1.0])
    account = PaperAccount.new(1000.0)
    first = advance(account, prices, position, FREE)
    second = advance(account, prices, position, FREE)
    assert len(first) == 1
    assert second == []
    assert len(account.equity_curve) == 3


def test_incremental_run_matches_single_run():
    prices = _prices([100.0, 105.0, 95.0, 110.0])
    position = pd.Series([1.0, 1.0, 0.0, 1.0])

    whole = PaperAccount.new(1000.0)
    advance(whole, prices, position, FREE)

    piecewise = PaperAccount.new(1000.0)
    advance(piecewise, prices.iloc[:2].reset_index(drop=True), position.iloc[:2].reset_index(drop=True), FREE)
    advance(piecewise, prices, position, FREE)

    assert piecewise.cash == pytest.approx(whole.cash)
    assert piecewise.shares == pytest.approx(whole.shares)


def test_state_round_trip(tmp_path):
    path = tmp_path / "state.json"
    account = PaperAccount.new(1000.0)
    advance(account, _prices([100.0, 101.0]), pd.Series([1.0, 1.0]), FREE)
    account.save(path)
    loaded = PaperAccount.load(path)
    assert loaded.to_dict() == account.to_dict()


def test_cash_never_goes_negative():
    costs = CostModel(commission=0.001425, discount=0.6, sell_tax=0.003, slippage=0.0005)
    prices = _prices([50.0, 51.0, 49.0, 52.0, 48.0])
    account = PaperAccount.new(777.0)
    advance(account, prices, pd.Series([1.0, 0.5, 1.0, 0.0, 1.0]), costs, lot_size=1)
    assert account.cash >= 0


def test_no_churn_while_signal_is_unchanged():
    # Holding a full position through price moves should not generate extra orders.
    prices = _prices([100.0, 105.0, 98.0, 110.0, 120.0])
    account = PaperAccount.new(1000.0)
    orders = advance(account, prices, pd.Series([1.0, 1.0, 1.0, 1.0, 1.0]), FREE)
    assert len(orders) == 1
    assert orders[0]["side"] == "BUY"


def test_rejects_capital_not_positive():
    with pytest.raises(ValueError):
        PaperAccount.new(0)


def test_buy_is_retried_when_one_lot_becomes_affordable():
    # 150,000 cash cannot buy a 1,000-share lot at 200, but can at 140. The signal stays long the whole time.
    prices = _prices([200.0, 180.0, 140.0, 150.0])
    account = PaperAccount.new(150_000.0)
    orders = advance(account, prices, pd.Series([1.0, 1.0, 1.0, 1.0]), FREE, lot_size=1000)
    assert [o["date"] for o in orders] == ["2024-01-03"]
    assert account.shares == 1000
    assert account.waiting_to_enter is False


def test_retry_survives_saving_and_loading(tmp_path):
    path = tmp_path / "paper.json"
    account = PaperAccount.new(150_000.0)
    advance(account, _prices([200.0]), pd.Series([1.0]), FREE, lot_size=1000)
    assert account.shares == 0 and account.waiting_to_enter
    account.save(path)
    again = PaperAccount.load(path)
    orders = advance(again, _prices([200.0, 140.0]), pd.Series([1.0, 1.0]), FREE, lot_size=1000)
    assert len(orders) == 1 and again.shares == 1000


def test_old_state_files_without_retry_flag_still_load(tmp_path):
    path = tmp_path / "old.json"
    data = PaperAccount.new(1000.0).to_dict()
    data.pop("waiting_to_enter")
    path.write_text(__import__("json").dumps(data), encoding="utf-8")
    assert PaperAccount.load(path).waiting_to_enter is False


def test_no_retry_once_a_position_is_held():
    # A partial position counts as entered, so price moves do not trigger top-up orders.
    prices = _prices([100.0, 90.0, 80.0])
    account = PaperAccount.new(1050.0)
    orders = advance(account, prices, pd.Series([1.0, 1.0, 1.0]), FREE, lot_size=1)
    assert len(orders) == 1


def test_minimum_fee_applies_to_small_orders():
    costs = CostModel(commission=0.001425, discount=1.0, sell_tax=0.0, slippage=0.0, min_commission=20.0)
    account = PaperAccount.new(10_000.0)
    orders = advance(account, _prices([100.0]), pd.Series([0.1]), costs, lot_size=1)
    # 10 shares = 1,000 TWD; 0.1425% would be 1.43, but the minimum is 20.
    assert orders[0]["fee"] == pytest.approx(20.0)
    assert account.cash == pytest.approx(10_000.0 - 1_000.0 - 20.0)


def test_minimum_fee_never_overdraws_cash():
    costs = CostModel(commission=0.001425, discount=1.0, sell_tax=0.0, slippage=0.0, min_commission=20.0)
    account = PaperAccount.new(1_000.0)
    advance(account, _prices([100.0]), pd.Series([1.0]), costs, lot_size=1)
    # 10 shares would cost 1,000 + 20; only 9 fit.
    assert account.shares == 9
    assert account.cash >= 0


def test_taiwan_market_has_twenty_dollar_minimum():
    from quant_platform.markets import get_market
    assert CostModel.from_market(get_market("TW")).min_commission == 20.0
    assert CostModel.from_market(get_market("US")).min_commission == 0.0


def test_taiwan_fees_and_tax_drop_fractions_of_a_dollar():
    from quant_platform.markets import get_market
    costs = CostModel.from_market(get_market("TW"), slippage=0.0)
    account = PaperAccount.new(1_000_000.0)
    orders = advance(account, _prices([123.45, 123.45]), pd.Series([1.0, 0.0]), costs, lot_size=1000)
    buy, sell = orders
    # 8 lots = 987,600; 0.1425% = 1,407.33 -> 1,407. Sell tax 0.3% = 2,962.8 -> 2,962.
    assert buy["fee"] == 1407
    assert sell["fee"] == 1407 and sell["tax"] == 2962
