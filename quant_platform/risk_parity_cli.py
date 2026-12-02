"""Risk-parity weights from local price CSVs. No network access.

Example:
    python -m quant_platform.risk_parity_cli --csv A=a.csv --csv B=b.csv --csv C=c.csv

Each asset gets a weight so that its share of portfolio risk is equal. Covariance is
estimated from daily returns with Ledoit-Wolf constant-correlation shrinkage.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from quant_platform.data_sources import get_source
from quant_platform.i18n import DEFAULT_LANG, SUPPORTED_LANGS, t
from quant_platform.portfolio import align_prices
from quant_platform.quant_math import ledoit_wolf_constant_correlation, risk_contributions, risk_parity_weights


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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Risk-parity weights from price CSVs")
    p.add_argument("--lang", default=DEFAULT_LANG, choices=SUPPORTED_LANGS)
    p.add_argument("--csv", action="append", required=True, type=str, help="SYMBOL=path.csv, repeat for each asset")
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
    if len(csv_map) < 2:
        print(t("rp_need_two", lang), file=sys.stderr)
        return 2

    frames = {symbol: get_source("csv").fetch(path) for symbol, path in csv_map.items()}
    try:
        wide = align_prices(frames)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    returns = wide.pct_change().dropna()
    cov, delta = ledoit_wolf_constant_correlation(returns)
    weights = risk_parity_weights(cov)
    shares = risk_contributions(cov, weights)

    print(t("rp_title", lang))
    print(f"{t('rp_period', lang)}: {wide.index[0].date()} -> {wide.index[-1].date()}")
    print(f"{t('rp_shrinkage', lang)}: {delta:.4f}")
    print("-" * 52)
    print(f"{'':<12}{t('rp_weight', lang):>18}{t('rp_risk_share', lang):>20}")
    for symbol in weights.index:
        print(f"{symbol:<12}{weights[symbol]:>18.2%}{shares[symbol]:>20.2%}")
    print("-" * 52)
    print(t("disclaimer", lang))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
