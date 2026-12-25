"""results/a1_baseline_diagnostics.csv: how the baseline behaves after the share-class correction.

ARIMA orders (share of the fitted models the baseline uses), names held, how often three or more names
sit at the 20% cap, and beta and alpha against the cap-weighted S&P 500 proxy (daily returns, alpha
annualised, Newey-West t-statistic with 5 lags)."""

import pickle

import pandas as pd
import statsmodels.api as sm

from mts import backtest as bt
from mts import config as C
from mts import strategies
from mts.arima import CACHE_FILE


def main() -> pd.DataFrame:
    reg = strategies.Registry()
    base_curve, weights = bt.simulate(reg.baseline(), reg.dates, reg.end)
    sp_curve = bt.simulate(reg.benchmarks()["Cap-weight S&P 500"], reg.dates, reg.end)[0]
    held = (weights > 1e-6).sum()
    at_cap = (weights >= C.BASE["max_weight"] - 1e-6).sum()
    cache = pickle.load(open(CACHE_FILE, "rb"))
    orders = pd.Series([cache[(f, t)]["order"] for f in reg.dates for t in reg.ctx[f]["views"].index])
    r = pd.concat([base_curve.pct_change(), sp_curve.pct_change()], axis=1).dropna()
    fit = sm.OLS(r.iloc[:, 0], sm.add_constant(r.iloc[:, 1])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    rows = {
        "ARIMA models used by the baseline (count)": len(orders),
        "ARIMA order (0,0,0), share": float((orders == (0, 0, 0)).mean()),
        "ARIMA order (0,0,1), share": float((orders == (0, 0, 1)).mean()),
        "Names held, median": float(held.median()),
        "Rebalances with 3 or more names at the 20% cap, share": float((at_cap >= 3).mean()),
        "Beta vs S&P 500 proxy": float(fit.params.iloc[1]),
        "Alpha vs S&P 500 proxy (annual)": float(fit.params.iloc[0] * C.TRADING_DAYS),
        "Alpha t-statistic (Newey-West)": float(fit.tvalues.iloc[0]),
    }
    return pd.Series(rows, name="value").rename_axis("metric").reset_index()


if __name__ == "__main__":
    out = main()
    out.to_csv(C.RESULTS_DIR / "a1_baseline_diagnostics.csv", index=False)
    print(out.round(4).to_string(index=False))
