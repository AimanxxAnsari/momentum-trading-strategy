"""Walk-forward backtest engine and performance statistics (main.ipynb section 7, unchanged logic).

`simulate` takes a function `formation date -> target weights` and returns the value curve and the
weights log. Holdings drift with prices between rebalances; every trade pays `cost_bps` per unit."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import data


def mark_stopped(window: pd.DataFrame, last_valid: pd.Series, stopped_return: float):
    """Sensitivity option: a holding whose price series ends inside `window` (a stock that stops trading
    for good) is marked at (1 + stopped_return) x its last price on the next trading day. Returns the
    window with those marks added, and the tickers affected. Without this the stock keeps its last price,
    a 0% return."""
    window = window.copy()
    hit = []
    for t in window.columns:
        last = last_valid.get(t)
        if pd.notna(last) and window.index[0] <= last < window.index[-1]:
            nxt = window.index[window.index.get_loc(last) + 1]
            window.loc[nxt, t] = window.at[last, t] * (1 + stopped_return)
            hit.append(t)
    return window, hit


def simulate(weight_fn, dates, end, cost_bps: float = C.COST_BPS, band: float = 0.0, adjust: float = 1.0,
             stopped_return: float | None = None):
    """band: skip trades smaller than this weight change. adjust: move only this fraction toward the target.
    stopped_return: None (default) leaves a stock that stops trading at its last price; a number such as
    -1.0 or -0.3 marks it at that return on the day after its last price (a sensitivity test, see
    scripts/a3_delisting_sensitivity.py). The curve's attrs["stopped_held"] then counts the holdings hit.
    The weight function may read `simulate.current` (the drifted weights before trading)."""
    P = data.prices()
    last_valid = P.apply(lambda s: s.last_valid_index()) if stopped_return is not None else None
    stopped_held = 0
    ends = dates[1:] + [P.loc[:end].index[-1]]
    level, held, pieces, traded, log = 1.0, None, [], [], {}
    for f, f_next in zip(dates, ends):
        drifted = held / held.sum() if held is not None else pd.Series(dtype=float)
        simulate.current = drifted
        target = weight_fn(f)
        if held is not None and (band > 0 or adjust < 1):
            names = target.index.union(drifted.index)
            t, d = target.reindex(names, fill_value=0), drifted.reindex(names, fill_value=0)
            new = d + adjust * (t - d)
            if band > 0:
                new = new.where((t - d).abs() > band, d)
            new = new.where(P.loc[f, names].notna(), 0).clip(lower=0)
            target = new[new > 1e-9] / new[new > 1e-9].sum()
        names = target.index.union(drifted.index)
        turnover = (target.reindex(names, fill_value=0) - drifted.reindex(names, fill_value=0)).abs().sum()
        level *= 1 - cost_bps / 1e4 * turnover
        if held is not None:
            traded.append(turnover)
        p = P.loc[f:f_next, target.index]
        if stopped_return is not None:
            p, hit = mark_stopped(p, last_valid, stopped_return)
            stopped_held += len(hit)
        p = p.ffill()
        values = (p / p.iloc[0]).mul(target * level, axis=1)
        curve = values.sum(axis=1)
        pieces.append(curve if not pieces else curve.iloc[1:])
        level, held = curve.iloc[-1], values.iloc[-1]
        log[f] = target
    curve = pd.concat(pieces)
    years = (curve.index[-1] - curve.index[0]).days / 365.25
    curve.attrs["turnover"] = sum(traded) / years
    if stopped_return is not None:
        curve.attrs["stopped_held"] = stopped_held
    return curve, pd.DataFrame(log).fillna(0)


simulate.current = pd.Series(dtype=float)


def performance(curves: dict, benchmark: str = "Cap-weight S&P 500") -> pd.DataFrame:
    """CAGR, volatility, Sharpe, drawdown, turnover, and active statistics against `benchmark`:
    excess return, tracking error, information ratio and its t-statistic (IR x sqrt(years))."""
    bench = curves[benchmark].pct_change().dropna()
    out = {}
    for k, v in curves.items():
        r = v.pct_change().dropna()
        years = (v.index[-1] - v.index[0]).days / 365.25
        vol = r.std() * np.sqrt(C.TRADING_DAYS)
        active = r - bench.reindex(r.index)
        te = active.std() * np.sqrt(C.TRADING_DAYS)
        ir = active.mean() * C.TRADING_DAYS / te if te > 0 else np.nan
        out[k] = {"CAGR": (v.iloc[-1] / v.iloc[0]) ** (1 / years) - 1, "Volatility": vol,
                  "Sharpe": (r.mean() * C.TRADING_DAYS - C.RISK_FREE) / vol,
                  "Max drawdown": (v / v.cummax() - 1).min(),
                  "Turnover / yr": v.attrs.get("turnover", np.nan), "Excess vs S&P": active.mean() * C.TRADING_DAYS,
                  "Tracking error": te, "IR": ir, "t-stat": ir * np.sqrt(years) if te > 0 else np.nan}
    return pd.DataFrame(out).T


def active_stats(curves: dict, benchmark: str) -> pd.DataFrame:
    """Active return, tracking error, IR and t-statistic of every curve against one benchmark curve."""
    p = performance(curves, benchmark)
    return p[["Excess vs S&P", "Tracking error", "IR", "t-stat"]].rename(columns={"Excess vs S&P": "Active return"})


def bias_statistic(curve: pd.Series, bench: pd.Series, forecast_te: dict, dates) -> pd.DataFrame:
    """Forecast vs realised active risk, one row per holding period.

    Each period's realised active return (portfolio minus benchmark, from the value curves) is divided
    by the tracking error forecast on its formation date, scaled to the period length. If forecasts are
    accurate, these standardised returns have a standard deviation (the bias statistic) of about 1;
    with T periods, an accurate model gives 1 +/- 1.96 * sqrt(1 / (2T)) 95% of the time."""
    ends = list(dates[1:]) + [curve.index[-1]]
    rows = {}
    for f, g in zip(dates, ends):
        horizon = (g - f).days / 365.25
        rows[f] = {"realised active return": curve.loc[g] / curve.loc[f] - bench.loc[g] / bench.loc[f],
                   "forecast TE (period)": forecast_te[f] * np.sqrt(horizon)}
    out = pd.DataFrame(rows).T
    out["standardised"] = out["realised active return"] / out["forecast TE (period)"]
    return out
