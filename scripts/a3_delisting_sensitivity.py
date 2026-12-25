"""Sensitivity test (not a trial): what if a stock that stops trading is marked down instead of
keeping its last price?

The engine's default carries a stopped holding at its last price, a 0% return. Here the baseline,
the cap-weighted S&P 500 proxy and the cap-weighted top 50 are rerun, 2010-2023, with the holding
marked at -100% and at -30% on the day after its last price. Nothing about the portfolios changes
and the trial count stays 47. Output: results/a3_delisting_sensitivity.csv."""

import pandas as pd

from mts import backtest as bt
from mts import config as C
from mts import data, factors, inference as inf, strategies

MARKS = {"0% (current default)": None, "-30%": -0.30, "-100%": -1.00}


def portfolios(reg) -> dict:
    return {"Baseline": reg.baseline(),
            **reg.benchmarks()}


def run() -> pd.DataFrame:
    reg = strategies.Registry()
    fns = {k: v for k, v in portfolios(reg).items() if k in ("Baseline", "Cap-weight S&P 500", "Cap-weight top 50")}
    rows = []
    for label, mark in MARKS.items():
        for name, fn in fns.items():
            curve, _ = bt.simulate(fn, reg.dates, reg.end, stopped_return=mark)
            r = curve.pct_change().dropna()
            rf = factors.daily_rf(r.index, factors._parse(factors.FACTOR_DIR / factors.FILES["five_factors_monthly"])["RF"])
            years = (curve.index[-1] - curve.index[0]).days / 365.25
            rows.append({"portfolio": name, "stopped holding marked at": label,
                         "CAGR": (curve.iloc[-1] / curve.iloc[0]) ** (1 / years) - 1,
                         "Sharpe, T-bill": inf.sharpe(r, rf),
                         "holdings whose stop falls in a holding window": curve.attrs.get("stopped_held") if mark is not None else
                         bt.simulate(fn, reg.dates, reg.end, stopped_return=0.0)[0].attrs["stopped_held"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = run()
    out.to_csv(C.RESULTS_DIR / "a3_delisting_sensitivity.csv", index=False)
    print(out.round(4).to_string(index=False))
