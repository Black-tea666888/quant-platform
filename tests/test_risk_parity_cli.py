import numpy as np
import pandas as pd
import pytest

from quant_platform.risk_parity_cli import main


@pytest.fixture
def three_csvs(tmp_path):
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2019-01-01", periods=700)
    paths = []
    for name, vol, drift in (("A", 0.008, 0.0004), ("B", 0.015, 0.0003), ("C", 0.025, 0.0002)):
        close = 100 * np.exp(np.cumsum(rng.normal(drift, vol, len(dates))))
        path = tmp_path / f"{name}.csv"
        pd.DataFrame({"date": dates, "close": close}).to_csv(path, index=False)
        paths.append(f"{name}={path}")
    return paths


def test_prints_weights_that_sum_to_one_and_equal_risk_shares(three_csvs, capsys):
    assert main(["--csv", three_csvs[0], "--csv", three_csvs[1], "--csv", three_csvs[2]]) == 0
    out = capsys.readouterr().out
    assert "Risk-parity weights" in out
    rows = [line.split() for line in out.splitlines() if line[:1] in "ABC" and "%" in line]
    assert len(rows) == 3
    weights = [float(r[1].rstrip("%")) for r in rows]
    shares = [float(r[2].rstrip("%")) for r in rows]
    assert sum(weights) == pytest.approx(100.0, abs=0.05)
    for s in shares:
        assert s == pytest.approx(100 / 3, abs=0.1)
    # lower-volatility assets should get larger weights
    assert weights[0] > weights[1] > weights[2]


def test_needs_at_least_two_assets(three_csvs, capsys):
    assert main(["--csv", three_csvs[0]]) == 2
    assert "at least two" in capsys.readouterr().err


def test_bad_argument_is_an_error(three_csvs, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--csv", "no-equals-sign", "--csv", three_csvs[1]])
    assert exc.value.code == 2
    assert "SYMBOL=path.csv" in capsys.readouterr().err
