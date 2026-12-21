import json

import pytest

from quant_platform.backtest import CostModel
from quant_platform.markets import MARKETS, get_market, load_market_file


def test_taiwan_profile_matches_documented_rates():
    tw = get_market("TW")
    assert tw.currency == "TWD"
    assert tw.ticker_suffix == ".TW"
    assert tw.commission == pytest.approx(0.001425)
    assert tw.sell_tax == pytest.approx(0.003)


def test_market_lookup_is_case_insensitive_and_rejects_unknown():
    assert get_market("tw").code == "TW"
    with pytest.raises(ValueError, match="Unknown market"):
        get_market("XX")


def test_cost_model_from_market_uses_profile_rates():
    tw = get_market("TW")
    costs = CostModel.from_market(tw, discount=0.6)
    assert costs.commission == tw.commission
    assert costs.discount == 0.6
    assert costs.sell_tax == tw.sell_tax
    assert costs.sell_rate > costs.buy_rate  # selling also pays the tax


def test_slippage_override_wins_over_profile_default():
    costs = CostModel.from_market(get_market("US"), slippage=0.0)
    assert costs.slippage == 0.0


def test_load_market_file_round_trip(tmp_path):
    path = tmp_path / "custom.json"
    path.write_text(
        json.dumps(
            {
                "code": "JP",
                "name": "Japan (test)",
                "currency": "JPY",
                "timezone": "Asia/Tokyo",
                "ticker_suffix": ".T",
                "trading_days_per_year": 245,
                "commission": 0.001,
                "sell_tax": 0.0,
                "default_slippage": 0.0005,
            }
        ),
        encoding="utf-8",
    )
    market = load_market_file(path)
    assert market.code == "JP"
    assert market.trading_days_per_year == 245


def test_every_builtin_market_has_required_fields():
    for code, market in MARKETS.items():
        assert market.code == code
        assert market.currency and market.timezone
        assert market.trading_days_per_year > 0


def test_taiwan_etf_sell_tax_is_lower_than_stocks():
    from quant_platform.backtest import CostModel
    from quant_platform.markets import get_market, is_etf, sell_tax_for
    tw = get_market("TW")
    assert is_etf(tw, "0050.TW") and is_etf(tw, "00878") and not is_etf(tw, "2330.TW")
    assert sell_tax_for(tw, "0050.TW") == 0.001
    assert sell_tax_for(tw, "2330.TW") == 0.003
    assert sell_tax_for(tw, None) == 0.003  # CSV input with no symbol keeps the stock rate
    assert CostModel.from_market(tw, symbol="006208.TW").sell_tax == 0.001
    assert sell_tax_for(get_market("US"), "0050") == get_market("US").sell_tax


def test_old_market_files_without_etf_fields_still_load(tmp_path):
    import json
    from quant_platform.markets import load_market_file, sell_tax_for
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"code": "X", "name": "X", "currency": "XXX", "timezone": "UTC", "ticker_suffix": "", "sell_tax": 0.002}))
    market = load_market_file(path)
    assert sell_tax_for(market, "0050") == 0.002
