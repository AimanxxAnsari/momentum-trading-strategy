"""Known-answer tests for scripts/revision_momentum_factor.py (synthetic numbers only)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location(
    "revision_momentum_factor", Path(__file__).resolve().parents[1] / "scripts" / "revision_momentum_factor.py"
)
rm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rm)


def test_default_lags_known_values():
    assert rm.default_lags(600) == 5
    assert rm.default_lags(252) == 4


def test_newey_west_with_zero_lags_is_the_plain_standard_error():
    x = np.random.default_rng(1).normal(0.01, 0.05, 200)
    mean, se, k = rm.newey_west_mean(x, lags=0)
    assert k == 0
    assert mean == pytest.approx(x.mean())
    assert se == pytest.approx(x.std(ddof=0) / np.sqrt(x.size))


def test_positive_autocorrelation_widens_the_standard_error():
    rng = np.random.default_rng(2)
    e = rng.normal(0, 1, 400)
    x = np.empty(400)
    x[0] = e[0]
    for i in range(1, 400):
        x[i] = 0.6 * x[i - 1] + e[i]
    assert rm.newey_west_mean(x, lags=5)[1] > rm.newey_west_mean(x, lags=0)[1]


def test_daily_to_monthly_compounds():
    idx = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-02-03"])
    m = rm.daily_to_monthly(pd.Series([0.10, 0.10, -0.05], index=idx))
    assert m.iloc[0] == pytest.approx(1.1 * 1.1 - 1)
    assert m.iloc[1] == pytest.approx(-0.05)


def test_constant_series_fails_loudly():
    with pytest.raises(rm.MomentumFactorInputError):
        rm.newey_west_mean(np.full(50, 0.01))


def test_short_series_fails_loudly():
    with pytest.raises(rm.MomentumFactorInputError):
        rm.newey_west_mean(np.ones(3))


OTHER = Path(__file__).resolve().parents[2] / "cross-sectional-anomalies" / "results" / "revision_costs_us_momentum.csv"
MINE = Path(__file__).resolve().parents[1] / "results" / "revision_momentum_factor.csv"


@pytest.mark.skipif(not (OTHER.exists() and MINE.exists()), reason="needs both repos side by side")
def test_matches_the_other_repos_daily_file_row():
    other = pd.read_csv(OTHER)
    other = other[other["source"] == "Part 1 daily file, compounded to months"].iloc[0]
    mine = pd.read_csv(MINE).iloc[0]
    assert mine["estimate_bps"] == pytest.approx(other["estimate_bps"], abs=1e-9)
    assert mine["t"] == pytest.approx(other["t"], abs=1e-9)
    assert mine["n_months"] == other["n_months"]
