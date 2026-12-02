"""Factor IC check from local price CSVs: does past momentum predict the next period's return?

Example:
    python -m quant_platform.ic_cli --csv A=a.csv --csv B=b.csv --csv C=c.csv --lookback 20 --horizon 5

Factor = return over the last `lookback` bars. Target = return over the next `horizon` bars.
For each date the Spearman rank correlation between factor and target is computed (IC).
No network access.
"""

from __future__ import annotations

import argparse
import math
import sys

from quant_platform.data_sources import get_source
from quant_platform.i18n import DEFAULT_LANG, SUPPORTED_LANGS, t
from quant_platform.portfolio import align_prices
from quant_platform.quant_math import factor_ic, ic_summary


def _parse_csv_args(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise argparse.ArgumentTypeError(f"expected SYMBOL=path.csv, got {item!r}")
        symbol, path = item.split("=", 1)
        if not symbol or not path:
            raise argparse.ArgumentTypeError(f"expected SYMBOL=path.csv, got {item!r}")
        out[symbol] = path
    return out


def _positive(name: str):
    def parse(value: str) -> int:
        number = int(value)
        if number <= 0:
            raise argparse.ArgumentTypeError(f"{name} must be a positive integer")
        return number
    return parse


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Momentum factor IC check from price CSVs")
    p.add_argument("--lang", default=DEFAULT_LANG, choices=SUPPORTED_LANGS)
    p.add_argument("--csv", action="append", required=True, type=str, help="SYMBOL=path.csv, repeat for each asset")
    p.add_argument("--lookback", type=_positive("--lookback"), default=20, help="factor window in bars")
    p.add_argument("--horizon", type=_positive("--horizon"), default=5, help="forward return window in bars")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        csv_map = _parse_csv_args(args.csv)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
        return 2
    lang = args.lang
    if len(csv_map) < 3:
        print(t("ic_need_three", lang), file=sys.stderr)
        return 2

    frames = {symbol: get_source("csv").fetch(path) for symbol, path in csv_map.items()}
    try:
        wide = align_prices(frames)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    factor = wide / wide.shift(args.lookback) - 1.0
    target = wide.shift(-args.horizon) / wide - 1.0
    ic = factor_ic(factor.dropna(how="all"), target.dropna(how="all"))
    s = ic_summary(ic)
    if s["n"] < 2:
        print(t("ic_not_enough", lang), file=sys.stderr)
        return 2

    def fmt(value: float, digits: int = 4) -> str:
        return t("not_available", lang) if isinstance(value, float) and math.isnan(value) else f"{value:.{digits}f}"

    print(t("ic_title", lang))
    print(f"{t('ic_lookback', lang)}: {args.lookback}  {t('ic_horizon', lang)}: {args.horizon}")
    print("-" * 52)
    print(f"{t('ic_dates', lang):<38}{s['n']:>12}")
    print(f"{t('ic_mean', lang):<38}{fmt(s['mean_ic']):>12}")
    print(f"{t('ic_icir', lang):<38}{fmt(s['icir']):>12}")
    print(f"{t('ic_t_stat', lang):<38}{fmt(s['t_stat'], 2):>12}")
    print(f"{t('ic_hit_rate', lang):<38}{fmt(s['hit_rate'], 4):>12}")
    print("-" * 52)
    print(t("disclaimer", lang))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
