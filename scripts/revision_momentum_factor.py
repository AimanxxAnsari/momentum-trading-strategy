"""Revision round 1 (post-registration): the standard US momentum factor over 2003-2023.

Run: PYTHONPATH=. .venv/bin/python scripts/revision_momentum_factor.py

Why this exists: the cross-sectional-anomalies repo reports the same figure from its own pinned
files, and this repo must be able to trace its own number. The input is only this repo's pinned
daily factor file (factors/F-F_Momentum_Factor_daily_CSV.zip, checked against factors/manifest.json
by mts.factors). Daily returns are compounded to calendar months, the months 2003-01 to 2023-12 are
kept, and the mean is tested with a one-sided Newey-West t statistic using lags = floor(4 (T/100)^(2/9)),
the same rule as the other repo. No month after 2023-12 is used. No Bloomberg data is read.

Output: results/revision_momentum_factor.csv (one row). Annual figures are percent a year,
simple mean x 12. The figure depends on the source file: the other repo's monthly file gives a
different number, cited there and not recomputed here.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "revision_momentum_factor.csv"
FIRST_MONTH = "2003-01"
LAST_MONTH = "2023-12"
LABEL = "post-registration"
SERIES = "US momentum factor (French Mom, long-short, before costs)"
SOURCE = "this repo's pinned daily file, compounded to months"


class MomentumFactorInputError(ValueError):
    """The factor series is too short or has no variation."""


def default_lags(n: int) -> int:
    """Newey-West plug-in lag count floor(4 (n/100)^(2/9))."""
    if n < 1:
        raise MomentumFactorInputError("n must be positive")
    return int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def newey_west_mean(x: np.ndarray, lags: int | None = None) -> tuple[float, float, int]:
    """Mean, Bartlett-weighted Newey-West standard error and lag count of a 1-D series.

    Inputs and outputs are in the units of x (per period). Needs at least 8 observations.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 8 or not np.all(np.isfinite(x)):
        raise MomentumFactorInputError("need at least 8 finite observations")
    k = min(default_lags(n), n - 1) if lags is None else lags
    c = x - x.mean()
    lrv = float((c * c).sum() / n)
    for j in range(1, k + 1):
        lrv += 2.0 * (1.0 - j / (k + 1.0)) * float((c[j:] * c[:-j]).sum() / n)
    if lrv <= 1e-18:
        raise MomentumFactorInputError("zero long-run variance")
    return float(x.mean()), math.sqrt(lrv / n), k


def daily_to_monthly(daily: pd.Series) -> pd.Series:
    """Compound daily decimal returns to calendar months: prod(1 + r) - 1."""
    grp = daily.groupby(pd.DatetimeIndex(daily.index).to_period("M"))
    return grp.apply(lambda s: float(np.prod(1.0 + s.to_numpy()) - 1.0))


def build_row(monthly: pd.Series) -> dict:
    """The output row for a monthly decimal series already cut to the window."""
    mean, se, k = newey_west_mean(monthly.to_numpy())
    t = mean / se
    return {
        "label": LABEL,
        "series": SERIES,
        "source": SOURCE,
        "first_month": str(monthly.index.min()),
        "last_month": str(monthly.index.max()),
        "n_months": len(monthly),
        "nw_lags": k,
        "estimate_bps": mean * 1e4,
        "se_bps": se * 1e4,
        "t": t,
        "p_one_sided": float(stats.norm.sf(t)),
        "mean_pct_a_year": mean * 12 * 100.0,
    }


def main() -> int:
    from mts import factors  # imported here so tests need no factor files

    mom = factors.load()["Mom"]
    mom = mom.loc[mom.index <= pd.Timestamp("2023-12-31")]
    monthly = daily_to_monthly(mom)
    monthly = monthly.loc[(monthly.index >= pd.Period(FIRST_MONTH)) & (monthly.index <= pd.Period(LAST_MONTH))]
    row = build_row(monthly)
    OUT.parent.mkdir(exist_ok=True)
    pd.DataFrame([row]).to_csv(OUT, index=False)
    print(f"wrote {OUT}: {row['mean_pct_a_year']:.2f}% a year, t {row['t']:.2f}, {row['n_months']} months")
    return 0


if __name__ == "__main__":
    sys.exit(main())
