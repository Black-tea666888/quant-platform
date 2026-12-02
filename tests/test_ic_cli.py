import numpy as np
import pandas as pd
import pytest

from quant_platform.ic_cli import main


@pytest.fixture
def trending_csvs(tmp_path):
    """Assets with persistent, different drifts: past return should predict the next return."""
    rng = np.random.default_rng(21)
    dates = pd.bdate_range("2015-01-01", periods=900)
    args = []
    for name, drift in (("A", 0.002), ("B", 0.0), ("C", -0.002), ("D", 0.001)):
        close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, len(dates))))
        path = tmp_path / f"{name}.csv"
        pd.DataFrame({"date": dates, "close": close}).to_csv(path, index=False)
        args += ["--csv", f"{name}={path}"]
    return args


def _value(out: str, label: str) -> str:
    line = next(line for line in out.splitlines() if line.startswith(label))
    return line[len(label):].strip()


def test_momentum_on_trending_assets_has_positive_mean_ic(trending_csvs, capsys):
    assert main(trending_csvs + ["--lookback", "20", "--horizon", "5"]) == 0
    out = capsys.readouterr().out
    assert "Momentum factor IC check" in out
    mean_ic = float(_value(out, "Mean IC"))
    assert mean_ic > 0


def test_needs_at_least_three_assets(trending_csvs, capsys):
    assert main(trending_csvs[:4]) == 2  # only two assets
    assert "at least three" in capsys.readouterr().err


def test_zero_lookback_is_rejected(trending_csvs):
    with pytest.raises(SystemExit) as exc:
        main(trending_csvs + ["--lookback", "0"])
    assert exc.value.code == 2
