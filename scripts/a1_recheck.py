"""results/a1_recheck.csv: the re-check figures quoted in docs/next-steps.md, on the corrected universe.

  * mean rank IC (Spearman, across the top-50 universe, signal at the formation date vs the return to the
    next formation date) with its t-statistic (mean / standard error over the quarters), for the ARIMA
    view, the plain historical mean (mean quarterly log return to date) and 12-1 momentum;
  * the baseline's Sharpe ratio when the target weights, decided on the close of the formation date, are
    traded one trading day later;
  * the correlation of the historical-mean signal with book-to-price in the top-50 monthly panel
    (average of the monthly cross-sectional Spearman correlations).

Run with --old to switch the issuer rule off and print (not write) the same figures, which is how the
definitions were checked against the figures first quoted before the share-class correction."""

import argparse

import numpy as np
import pandas as pd

from mts import backtest as bt
from mts import config as C
from mts import data, issuers, strategies
from mts.arima import quarterly_log_returns


def rank_ics(reg) -> dict:
    P = data.prices().ffill()
    nxt = list(reg.dates[1:]) + [P.loc[:reg.end].index[-1]]
    rows = []
    for f, g in zip(reg.dates, nxt):
        c = reg.ctx[f]
        names = list(c["views"].index)
        fwd = P.loc[g, names] / P.loc[f, names] - 1
        sig = pd.DataFrame({
            "ARIMA view": c["views"],
            "historical mean": pd.Series({t: quarterly_log_returns(f, t).mean() for t in names}),
            "12-1 momentum": c["signals"].loc[names, "momentum_12_1"]})
        rows.append({k: sig[k].corr(fwd, method="spearman") for k in sig})
    ic = pd.DataFrame(rows)
    out = {}
    for k in ic:
        out[f"Rank IC, {k}"] = ic[k].mean()
        out[f"Rank IC t-statistic, {k}"] = ic[k].mean() / (ic[k].std() / np.sqrt(ic[k].count()))
    out["Quarters"] = len(ic)
    return out


def lagged_sharpe(reg) -> dict:
    idx = data.prices().index
    base = reg.baseline()
    later = {idx[idx.get_loc(f) + 1]: f for f in reg.dates}
    curve, _ = bt.simulate(lambda g: base(later[g]), list(later), reg.end)
    now, _ = bt.simulate(base, reg.dates, reg.end)
    sharpe = lambda c: bt.performance({"Cap-weight S&P 500": c})["Sharpe"].iloc[0]
    return {"Baseline Sharpe, trade on the formation close": sharpe(now), "Baseline Sharpe, trade one day later": sharpe(curve)}


def hist_mean_vs_value(reg) -> dict:
    panel = reg.panel
    per_date = panel.groupby(level="date").apply(lambda g: g["hist_mean"].corr(g["book_to_price"], method="spearman"))
    return {"Correlation, historical mean vs book-to-price (mean monthly Spearman)": per_date.mean(),
            "Correlation, historical mean vs book-to-price (pooled Pearson)": panel["hist_mean"].corr(panel["book_to_price"])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", action="store_true")
    args = ap.parse_args()
    if args.old:
        issuers.ISSUER_SPELLS = ()
        C.CACHE_DIR = C.CACHE_DIR / "pre_a1"       # old panel
    reg = strategies.Registry()
    out = {**rank_ics(reg), **lagged_sharpe(reg), **hist_mean_vs_value(reg)}
    res = pd.Series(out, name="value").rename_axis("metric").reset_index()
    print(res.round(4).to_string(index=False))
    if not args.old:
        res.to_csv(C.RESULTS_DIR / "a1_recheck.csv", index=False)
