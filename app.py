"""Streamlit dashboard: SMA crossover backtest and paper trading.

Run locally:
    pip install -r requirements-ui.txt
    streamlit run app.py
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from datetime import datetime

import pandas as pd
import streamlit as st

from quant_platform.accounts import AccountError, AccountStore
from quant_platform.quant_math import bootstrap_sharpe_ci
from quant_platform.report import build_report_html
from quant_platform.backtest import CostModel, run_backtest, summarize
from quant_platform.data import clean_prices
from quant_platform.data_sources import get_source
from quant_platform.i18n import DEFAULT_LANG, SUPPORTED_LANGS, t
from quant_platform.markets import MARKETS, get_market
from quant_platform.paper import PaperAccount, advance
from quant_platform.research import cost_sensitivity, split_periods
from quant_platform.portfolio import FREQ_CODES, align_prices, run_portfolio, signal_weights
from quant_platform.risk import cap_weights
from quant_platform.validation import make_grid, stats_from_returns, walk_forward
from quant_platform.strategy import (
    DEFAULT_STRATEGY, DONCHIAN_ENTRY_DAYS, DONCHIAN_EXIT_DAYS, MOMENTUM_LOOKBACK, STRATEGIES, build_position,
)

PERCENT_KEYS = {"total_return", "cagr", "max_drawdown", "exposure", "win_rate", "buy_hold", "avg_trade"}
TW_LOT_SIZE = 1000
DEFAULT_START = "2015-01-01"


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_cached(source_name: str, symbol: str, start: str) -> pd.DataFrame:
    """Prices cached for an hour, so repeated runs do not hit the provider again."""
    return get_source(source_name).fetch(symbol, start)


def _read_upload(uploaded) -> pd.DataFrame:
    return clean_prices(pd.read_csv(io.BytesIO(uploaded.getvalue())))


def _load_prices(lang: str, symbol: str, start: str, uploaded, source_name: str = "yahoo") -> pd.DataFrame:
    """Prices from a Yahoo symbol when one is entered, otherwise from the uploaded CSV. Raises ValueError."""
    symbol = symbol.strip()
    if symbol:
        try:
            datetime.strptime(start.strip(), "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError(t("error_bad_date", lang)) from exc
        try:
            return _fetch_cached(source_name, symbol, start.strip())
        except ValueError:
            raise
        except Exception as exc:  # network and provider errors from yfinance
            raise ValueError(str(exc)) from exc
    if uploaded is None:
        raise ValueError(t("ui_need_file", lang))
    return _read_upload(uploaded)


def _strategy_error(lang: str, strategy: str, params: dict) -> str | None:
    if strategy == "sma" and params["fast"] >= params["slow"]:
        return t("error_bad_windows", lang)
    if strategy == "donchian" and params["exit_days"] >= params["entry_days"]:
        return t("error_bad_donchian", lang)
    return None


def _format(key: str, value: object, lang: str) -> str:
    if isinstance(value, float):
        if value != value:  # NaN
            return t("not_available", lang)
        return f"{value:.2%}" if key in PERCENT_KEYS else f"{value:.4f}"
    return str(value)


def _render_backtest(lang: str, market_code: str, source: tuple, run: bool, strategy: str, params: dict, discount: float) -> None:
    if not run:
        st.info(t("ui_upload_hint", lang))
        return
    error = _strategy_error(lang, strategy, params)
    if error:
        st.error(error)
        return

    try:
        prices = _load_prices(lang, *source)
    except ValueError as exc:
        st.error(str(exc))
        return

    dmin, dmax = prices["date"].min().date(), prices["date"].max().date()
    picked = st.date_input(t("ui_range", lang), value=(dmin, dmax), min_value=dmin, max_value=dmax, key="bt_range")
    if isinstance(picked, (tuple, list)) and len(picked) == 2:
        start_d, end_d = picked
        prices = prices[(prices["date"].dt.date >= start_d) & (prices["date"].dt.date <= end_d)].reset_index(drop=True)
    if len(prices) < 2:
        st.error(t("error_bad_date", lang))
        return

    market = get_market(market_code)
    costs = CostModel.from_market(market, discount=discount, symbol=source[0] or None)
    position = build_position(strategy, prices["close"], **params)
    result = run_backtest(prices, position, costs)
    stats = summarize(result, prices, periods_per_year=market.trading_days_per_year)

    cols = st.columns(4)
    cols[0].metric(t("total_return", lang), _format("total_return", stats["total_return"], lang))
    cols[1].metric(t("cagr", lang), _format("cagr", stats["cagr"], lang))
    cols[2].metric(t("max_drawdown", lang), _format("max_drawdown", stats["max_drawdown"], lang))
    cols[3].metric(t("buy_hold", lang), _format("buy_hold", stats["buy_hold"], lang))

    low, high = bootstrap_sharpe_ci(result.net_returns.iloc[1:], market.trading_days_per_year)
    ci_text = t("not_available", lang) if low != low else f"[{low:.2f}, {high:.2f}]"
    cols2 = st.columns(4)
    cols2[0].metric(t("sharpe", lang), _format("sharpe", stats["sharpe"], lang), help=t("help_sharpe", lang))
    cols2[1].metric(t("sortino", lang), _format("sortino", stats["sortino"], lang), help=t("help_sortino", lang))
    cols2[2].metric(t("calmar", lang), _format("calmar", stats["calmar"], lang), help=t("help_calmar", lang))
    cols2[3].metric(t("sharpe_ci", lang), ci_text, help=t("help_sharpe_ci", lang))
    cols3 = st.columns(4)
    cols3[0].metric(t("profit_factor", lang), _format("profit_factor", stats["profit_factor"], lang), help=t("help_profit_factor", lang))
    cols3[1].metric(t("avg_trade", lang), _format("avg_trade", stats["avg_trade"], lang))
    cols3[2].metric(t("win_rate", lang), _format("win_rate", stats["win_rate"], lang))
    cols3[3].metric(t("trades", lang), str(stats["trades"]))

    st.subheader(t("ui_equity", lang))
    buy_hold = prices["close"] / prices["close"].iloc[0]
    comparison = pd.DataFrame(
        {t("ui_strategy_curve", lang): result.equity.to_numpy(), t("ui_buy_hold_curve", lang): buy_hold.to_numpy()},
        index=result.equity.index,
    )
    view_options = [t("ui_view_equity", lang), t("ui_view_drawdown", lang)]
    view = st.radio(t("ui_chart_view", lang), view_options, horizontal=True, key="bt_view")
    show_bh = st.checkbox(t("ui_show_buy_hold", lang), value=True, key="bt_show_bh")
    if view == view_options[1]:
        chart = pd.DataFrame({t("ui_strategy_curve", lang): (result.equity / result.equity.cummax() - 1.0).to_numpy()}, index=result.equity.index)
        if show_bh:
            chart[t("ui_buy_hold_curve", lang)] = (buy_hold / buy_hold.cummax() - 1.0).to_numpy()
        st.line_chart(chart)
    else:
        st.line_chart(comparison if show_bh else comparison.drop(columns=[t("ui_buy_hold_curve", lang)]))
    with st.expander(t("ui_assumptions", lang)):
        st.markdown(t("ui_assumptions_body", lang))

    st.subheader(t("trades", lang))
    if result.trades:
        trades = pd.DataFrame(
            [
                {
                    "entry": trade.entry_date.date(),
                    "exit": trade.exit_date.date() if trade.exit_date is not None else "open",
                    "return": f"{trade.return_:.2%}",
                }
                for trade in result.trades
            ]
        )
        st.dataframe(trades, use_container_width=True, hide_index=True)
    else:
        st.write(t("ui_no_trades", lang))

    st.download_button(
        t("ui_download_equity", lang),
        data=result.equity.rename("equity").to_csv(),
        file_name="equity.csv",
        mime="text/csv",
        key="bt_download_equity",
    )
    trade_rows = pd.DataFrame(
        [
            {
                "entry_date": trade.entry_date.date().isoformat(),
                "exit_date": trade.exit_date.date().isoformat() if trade.exit_date is not None else "",
                "return": trade.return_,
            }
            for trade in result.trades
        ],
        columns=["entry_date", "exit_date", "return"],
    )
    report_html = build_report_html(
        f"{strategy} — {market.code}",
        result.equity,
        stats,
        result.trades,
        lang=lang,
        benchmark=buy_hold.set_axis(result.equity.index).rename("buy_hold"),
        subtitle=f"{market.name} · {market.currency}",
    )
    st.download_button(
        t("ui_download_report", lang),
        data=report_html,
        file_name="report.html",
        mime="text/html",
        key="bt_download_report",
    )
    st.download_button(
        t("ui_download_trades", lang),
        data=trade_rows.to_csv(index=False),
        file_name="trades.csv",
        mime="text/csv",
        key="bt_download_trades",
    )

    st.subheader(t("ui_research", lang))
    default_split = prices["date"].iloc[int(len(prices) * 0.7)].date().isoformat()
    split_date = st.text_input(t("ui_split_date", lang), value=default_split, key="split_date")
    try:
        periods = split_periods(prices, position, costs, split_date.strip())
    except ValueError:
        st.error(t("error_bad_date", lang))
    else:
        table = pd.DataFrame(periods).T.round(4)
        table.index = [t("ui_in_sample", lang), t("ui_out_sample", lang)]
        st.dataframe(table, use_container_width=True)
    st.write(t("ui_cost_sensitivity", lang))
    st.dataframe(cost_sensitivity(prices, position, costs).round(4), use_container_width=True, hide_index=True)


def _render_paper(lang: str, market_code: str, source: tuple, run_hint: bool, strategy: str, params: dict, discount: float) -> None:
    st.caption(t("paper_intro", lang))
    capital = st.number_input(
        t("paper_capital", lang), min_value=1.0, value=1_000_000.0, step=100_000.0, key="paper_capital"
    )
    state_upload = st.file_uploader(t("paper_state_label", lang), type="json", key="paper_state")
    run = st.button(t("paper_run", lang), type="primary", key="paper_run")

    if not run:
        st.info(t("paper_hint", lang))
        return
    error = _strategy_error(lang, strategy, params)
    if error:
        st.error(error)
        return

    market = get_market(market_code)
    try:
        prices = _load_prices(lang, *source)
        if state_upload is not None:
            account = PaperAccount.from_dict(json.loads(state_upload.getvalue().decode("utf-8")))
        else:
            account = PaperAccount.new(capital)
        if account.market and account.market != market.code:
            raise ValueError(t("paper_market_mismatch", lang, state=account.market, market=market.code))
        account.market = account.market or market.code

        costs = CostModel.from_market(market, discount=discount, symbol=source[0] or None)
        lot_size = TW_LOT_SIZE if market.code == "TW" else 1
        position = build_position(strategy, prices["close"], **params)
        orders = advance(account, prices, position, costs, lot_size=lot_size)
    except (ValueError, TypeError) as exc:
        st.error(str(exc))
        return

    last = account.equity_curve[-1] if account.equity_curve else None
    cols = st.columns(3)
    cols[0].metric(t("paper_equity", lang), f"{last['equity']:,.0f}" if last else t("not_available", lang))
    if last:
        cols[0].metric(t("paper_return", lang), f"{last['equity'] / account.capital - 1:.2%}")
    cols[1].metric(t("paper_cash", lang), f"{account.cash:,.0f}")
    cols[2].metric(t("paper_shares", lang), f"{account.shares:,.0f}")

    st.subheader(t("paper_orders", lang))
    if orders:
        st.dataframe(pd.DataFrame(orders), use_container_width=True, hide_index=True)
    else:
        st.write(t("paper_no_orders", lang))

    if account.equity_curve:
        st.subheader(t("paper_equity_curve", lang))
        curve = pd.DataFrame(account.equity_curve).set_index("date")["equity"]
        closes = prices.assign(date=prices["date"].dt.strftime("%Y-%m-%d")).set_index("date")["close"]
        held = closes.reindex(curve.index).dropna()
        comparison = pd.DataFrame({t("ui_strategy_curve", lang): curve.reindex(held.index)})
        if not held.empty:
            comparison[t("ui_buy_hold_curve", lang)] = held / held.iloc[0] * comparison.iloc[0, 0]
        st.line_chart(comparison)

    st.download_button(
        t("paper_download_state", lang),
        data=json.dumps(account.to_dict(), ensure_ascii=False, indent=2),
        file_name="paper_state.json",
        mime="application/json",
        key="paper_download",
    )


def _qp(key: str, default: str) -> str:
    """Value from the page address (query parameters), or the default when absent or unreadable."""
    try:
        value = st.query_params.get(key, default)
    except Exception:
        return default
    return str(value)


def _qp_index(key: str, options: list[str], default: str) -> int:
    value = _qp(key, default)
    return options.index(value) if value in options else options.index(default)


def _qp_int(key: str, default: int, minimum: int) -> int:
    try:
        value = int(_qp(key, str(default)))
    except ValueError:
        return default
    return value if value >= minimum else default


def _qp_float(key: str, default: float, low: float, high: float) -> float:
    try:
        value = float(_qp(key, str(default)))
    except ValueError:
        return default
    return value if low <= value <= high else default


def _share_settings(lang: str, market_code: str, symbol: str, start: str, strategy: str, params: dict, discount: float) -> dict[str, str]:
    """Settings written into the page address so the link reproduces this view. CSV uploads are not included."""
    settings = {"lang": lang, "market": market_code, "start": start, "strategy": strategy, "discount": f"{discount:g}"}
    if symbol:
        settings["symbol"] = symbol
    settings.update({key: str(value) for key, value in params.items()})
    return settings


def _write_share_settings(settings: dict[str, str]) -> None:
    try:
        for key, value in settings.items():
            st.query_params[key] = value
    except Exception:
        pass


def _parse_int_list(text: str, lang: str) -> list[int]:
    """Comma-separated positive integers. Raises ValueError with a message the UI can show."""
    try:
        values = [int(part) for part in text.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(t("error_bad_int_list", lang)) from exc
    if not values or any(v <= 0 for v in values):
        raise ValueError(t("error_bad_int_list", lang))
    return values


def _render_validation(lang: str, source: tuple, discount: float, market_code: str) -> None:
    """Walk-forward validation: parameters are chosen on each training window only."""
    cols = st.columns(2)
    fast_text = cols[0].text_input(t("ui_fast_list", lang), value="5,10,20", key="wf_fast")
    slow_text = cols[1].text_input(t("ui_slow_list", lang), value="40,60,120", key="wf_slow")
    train_bars = int(cols[0].number_input(t("ui_train_bars", lang), min_value=50, value=750, step=50, key="wf_train"))
    test_bars = int(cols[1].number_input(t("ui_test_bars", lang), min_value=10, value=250, step=10, key="wf_test"))
    if not st.button(t("ui_wf_run", lang), key="wf_run"):
        return
    try:
        combos = make_grid(_parse_int_list(fast_text, lang), _parse_int_list(slow_text, lang))
        if not combos:
            raise ValueError(t("error_wf_grid", lang))
        prices = _load_prices(lang, *source)
        market = get_market(market_code)
        costs = CostModel.from_market(market, discount=discount, symbol=source[0] or None)
        result = walk_forward(
            prices, combos, costs,
            periods_per_year=market.trading_days_per_year,
            train_bars=train_bars, test_bars=test_bars,
        )
    except ValueError as exc:
        st.error(str(exc))
        return
    rows = [
        {
            "train": f"{w.train_start.date()} → {w.train_end.date()}",
            "test": f"{w.test_start.date()} → {w.test_end.date()}",
            "fast": w.fast, "slow": w.slow,
            "in-sample Sharpe": round(w.in_sample_sharpe, 2) if w.in_sample_sharpe == w.in_sample_sharpe else None,
            "out-of-sample Sharpe": round(w.out_of_sample_sharpe, 2) if w.out_of_sample_sharpe == w.out_of_sample_sharpe else None,
        }
        for w in result.windows
    ]
    st.subheader(t("wf_title", lang))
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    oos = result.oos_stats
    cols = st.columns(4)
    cols[0].metric(t("total_return", lang), _format("total_return", oos["total_return"], lang))
    cols[1].metric(t("cagr", lang), _format("cagr", oos["cagr"], lang))
    cols[2].metric(t("max_drawdown", lang), _format("max_drawdown", oos["max_drawdown"], lang))
    cols[3].metric(t("sharpe", lang), _format("sharpe", oos["sharpe"], lang))
    st.subheader(t("wf_oos", lang))
    if result.warnings:
        st.warning(t("wf_warnings", lang) + ":\n- " + "\n- ".join(result.warnings))
    else:
        st.info(t("wf_no_warnings", lang))


def _render_portfolio(lang: str, market_code: str, start: str, discount: float, source_name: str) -> None:
    """Multi-stock backtest against an equal-weight buy-and-hold benchmark."""
    symbols_text = st.text_input(t("ui_pf_symbols", lang), value="", key="pf_symbols")
    cols = st.columns(3)
    freq = cols[0].selectbox(
        t("ui_pf_freq", lang), list(FREQ_CODES), index=2,
        format_func=lambda name: t(f"freq_{name}", lang), key="pf_freq",
    )
    mode = cols[1].selectbox(
        t("ui_pf_mode", lang), ["equal", "signal"],
        format_func=lambda name: t(f"pf_mode_{name}", lang), key="pf_mode",
    )
    max_weight_text = cols[2].text_input(t("ui_max_weight", lang), value="", key="pf_max")
    fast = slow = 20
    if mode == "signal":
        fast_col, slow_col = st.columns(2)
        fast = int(fast_col.number_input(t("ui_fast", lang), min_value=1, value=20, step=1, key="pf_fast"))
        slow = int(slow_col.number_input(t("ui_slow", lang), min_value=2, value=60, step=1, key="pf_slow"))
    if not st.button(t("ui_pf_run", lang), key="pf_run"):
        return
    try:
        symbols = [part.strip() for part in symbols_text.split(",") if part.strip()]
        if len(symbols) < 2:
            raise ValueError(t("error_pf_symbols", lang))
        try:
            datetime.strptime(start.strip(), "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError(t("error_bad_date", lang)) from exc
        frames = {}
        for symbol in symbols:
            try:
                frames[symbol] = _fetch_cached(source_name, symbol, start.strip())
            except ValueError:
                raise
            except Exception as exc:  # network and provider errors
                raise ValueError(str(exc)) from exc
        wide = align_prices(frames)
        market = get_market(market_code)
        costs = CostModel.from_market(market, discount=discount)
        periods = market.trading_days_per_year
        if mode == "signal":
            if fast >= slow:
                raise ValueError(t("error_bad_windows", lang))
            weights = signal_weights(wide, fast=fast, slow=slow)
        else:
            weights = pd.DataFrame(1.0 / len(wide.columns), index=wide.index, columns=wide.columns)
        if max_weight_text.strip():
            weights = cap_weights(weights, float(max_weight_text))
        result = run_portfolio(wide, weights, costs, freq=freq, periods_per_year=periods)
        bench = run_portfolio(wide, None, costs, freq="never", periods_per_year=periods)
    except ValueError as exc:
        st.error(str(exc))
        return
    stats = stats_from_returns(result.net_returns.iloc[1:], periods)
    bench_stats = stats_from_returns(bench.net_returns.iloc[1:], periods)
    cols = st.columns(4)
    cols[0].metric(t("total_return", lang), _format("total_return", stats["total_return"], lang))
    cols[1].metric(t("cagr", lang), _format("cagr", stats["cagr"], lang))
    cols[2].metric(t("max_drawdown", lang), _format("max_drawdown", stats["max_drawdown"], lang))
    cols[3].metric(t("sharpe", lang), _format("sharpe", stats["sharpe"], lang))
    st.dataframe(
        pd.DataFrame(
            {
                t("pf_orders", lang): [result.trades, bench.trades],
                t("pf_rebalances", lang): [result.rebalances, bench.rebalances],
                t("pf_turnover", lang): [f"{result.turnover_per_year:.2f}x", f"{bench.turnover_per_year:.2f}x"],
                t("pf_costs", lang): [_format("total_costs", result.total_costs, lang), _format("total_costs", bench.total_costs, lang)],
            },
            index=[t("ui_strategy_curve", lang), t("pf_bench", lang)],
        ),
        use_container_width=True,
    )
    st.line_chart(pd.DataFrame({t("ui_strategy_curve", lang): result.equity, t("pf_bench", lang): bench.equity}))


def _open_store() -> AccountStore | None:
    """Accounts are optional. Set QP_AUTH_DB to a SQLite path to require sign-in."""
    db = os.environ.get("QP_AUTH_DB", "").strip()
    if not db:
        return None
    root = os.environ.get("QP_WORKSPACE", "").strip() or str(Path(db).parent / "workspace")
    return AccountStore(db, root)


def _require_login(lang: str) -> bool:
    """True when the page may render. Opens and closes its own store on each run (thread-safe)."""
    store = _open_store()
    if store is None:
        return True
    try:
        user_id = st.session_state.get("user_id")
        if user_id is not None and store.get_user(user_id) is not None:
            if st.sidebar.button(t("auth_logout", lang), key="logout"):
                st.session_state.pop("user_id", None)
                st.rerun()
            return True
        st.session_state.pop("user_id", None)
        st.title(t("auth_title", lang))
        with st.form("login"):
            email = st.text_input(t("auth_email", lang), key="auth_email")
            password = st.text_input(t("auth_password", lang), type="password", key="auth_password")
            submitted = st.form_submit_button(t("auth_submit", lang))
        if submitted:
            try:
                st.session_state["user_id"] = store.authenticate(email, password).id
                st.rerun()
            except AccountError:
                st.error(t("auth_failed", lang))
        return False
    finally:
        store.close()


_STYLE = """
<style>
@keyframes qp-fade-in {
  from { opacity: 0; transform: translateY(6px); }
  to { opacity: 1; transform: none; }
}
@keyframes qp-pulse {
  0%, 100% { box-shadow: 0 0 0 0 rgba(60, 120, 220, 0.25); }
  50% { box-shadow: 0 0 0 6px rgba(60, 120, 220, 0); }
}
.main .block-container { animation: qp-fade-in 0.4s ease-out; }
div[data-testid="stMetric"] {
  background: rgba(128, 128, 128, 0.08);
  border: 1px solid rgba(128, 128, 128, 0.15);
  border-radius: 12px;
  padding: 0.75rem 1rem;
  transition: transform 0.2s ease, box-shadow 0.2s ease;
}
div[data-testid="stMetric"]:hover {
  transform: translateY(-2px);
  box-shadow: 0 6px 18px rgba(0, 0, 0, 0.08);
}
button[kind="primary"] { animation: qp-pulse 2.4s ease-in-out infinite; }
button[kind="primary"]:hover { animation: none; }
@media (prefers-reduced-motion: reduce) {
  .main .block-container, div[data-testid="stMetric"], button[kind="primary"] {
    animation: none !important;
    transition: none !important;
  }
}
</style>
"""


def main() -> None:
    st.set_page_config(page_title="quant-platform", layout="wide")
    st.markdown(_STYLE, unsafe_allow_html=True)

    with st.sidebar:
        langs = list(SUPPORTED_LANGS)
        lang = st.selectbox(t("ui_language", DEFAULT_LANG), langs, index=_qp_index("lang", langs, DEFAULT_LANG), key="lang")
        market_codes = sorted(MARKETS)
        market_code = st.selectbox(t("market", lang), market_codes, index=_qp_index("market", market_codes, "TW"))
        symbol = st.text_input(t("ui_symbol", lang), value=_qp("symbol", ""), key="symbol")
        source_name = st.selectbox(
            t("ui_source", lang), ["yahoo", "twse"], index=_qp_index("source", ["yahoo", "twse"], "yahoo"),
            format_func=lambda name: t(f"source_name_{name}", lang), key="source",
        )
        start = st.text_input(t("ui_start", lang), value=_qp("start", DEFAULT_START), key="start")
        uploaded = st.file_uploader(t("ui_csv_label", lang), type="csv")
        strategy = st.selectbox(
            t("ui_strategy", lang), list(STRATEGIES),
            index=_qp_index("strategy", list(STRATEGIES), DEFAULT_STRATEGY),
            format_func=lambda name: t(f"strategy_name_{name}", lang), key="strategy",
        )
        params: dict[str, int] = {}
        if strategy == "sma":
            params["fast"] = int(st.number_input(t("ui_fast", lang), min_value=1, value=_qp_int("fast", 20, 1), step=1))
            params["slow"] = int(st.number_input(t("ui_slow", lang), min_value=2, value=_qp_int("slow", 60, 2), step=1))
        else:
            params["entry_days"] = int(st.number_input(t("ui_entry_days", lang), min_value=2, value=_qp_int("entry", DONCHIAN_ENTRY_DAYS, 2), step=1))
            params["exit_days"] = int(st.number_input(t("ui_exit_days", lang), min_value=1, value=_qp_int("exit", DONCHIAN_EXIT_DAYS, 1), step=1))
        if strategy == "momentum":
            params["lookback"] = int(st.number_input(t("ui_lookback", lang), min_value=1, value=_qp_int("lookback", MOMENTUM_LOOKBACK, 1), step=1))
        discount = st.number_input(
            t("ui_discount", lang), min_value=0.01, max_value=1.0,
            value=_qp_float("discount", 1.0, 0.01, 1.0), step=0.05,
        )
        clicked = st.button(t("ui_run", lang), type="primary", use_container_width=True)
        run = clicked

    if not _require_login(lang):
        st.stop()
    source = (symbol, start, uploaded, source_name)
    if strategy == "sma":
        st.title(t("strategy_sma", lang, fast=params["fast"], slow=params["slow"]))
    elif strategy == "donchian":
        st.title(t("strategy_donchian", lang, entry=params["entry_days"], exit=params["exit_days"]))
    else:
        st.title(t("strategy_momentum", lang, lookback=params["lookback"]))
    st.caption(t("disclaimer", lang))
    _write_share_settings(_share_settings(lang, market_code, symbol.strip(), start.strip(), strategy, params, discount))
    if source_name != "yahoo":
        st.query_params["source"] = source_name
    if source_name == "twse":
        st.caption(t("source_twse_caveat", lang))
    st.caption(t("ui_share_hint", lang))

    tab_backtest, tab_paper, tab_validation, tab_portfolio = st.tabs(
        [t("tab_backtest", lang), t("tab_paper", lang), t("tab_validation", lang), t("tab_portfolio", lang)]
    )
    # Backtest results stay on screen for the same inputs; changing any input requires a new run.
    bt_sig = repr((market_code, symbol.strip(), start.strip(), source_name, getattr(uploaded, "name", None), strategy, sorted(params.items()), discount))
    if run:
        st.session_state["bt_sig"] = bt_sig
    bt_run = run or st.session_state.get("bt_sig") == bt_sig
    with tab_backtest:
        _render_backtest(lang, market_code, source, bt_run, strategy, params, discount)
    with tab_paper:
        _render_paper(lang, market_code, source, run, strategy, params, discount)
    with tab_validation:
        _render_validation(lang, source, discount, market_code)
    with tab_portfolio:
        _render_portfolio(lang, market_code, start, discount, source_name)


if __name__ == "__main__":
    main()
