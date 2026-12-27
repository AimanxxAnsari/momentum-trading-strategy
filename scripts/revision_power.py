"""Revision round 1 (post-registration): interval and detectable size for the momentum spread.

Run: PYTHONPATH=. .venv/bin/python scripts/revision_power.py

Reads only results already written by the notebooks (results/phase5_quintiles.csv and
results/phase7_momentum_factor.csv). No Bloomberg data is read and no strategy result changes.
Each file gives an annual mean spread and its t statistic (Newey-West, one lag), so the
standard error is |mean / t|. From it:

  interval          mean +/- 1.96 se (normal, 95%)
  detectable        (z_{0.95} + z_{0.80}) * se, the smallest true annual outperformance a
                    one-sided 5% test finds with 80% power
  two-sided         the same with z_{0.975}, for a reader who prefers a two-sided 5% test
  power at +5%      the power of that test if the true annual spread were 5%

Active return over the S&P 500 proxy (baseline strategy, 2010-2023): results/phase5_backtest_2010_2023.csv
holds the annual active return ("Excess vs S&P"), the information ratio and its t statistic, which
the repo defines as IR x sqrt(years) (mts/backtest.py, performance). So the standard error of the
annual active return is active / t = tracking error / sqrt(years). The t is the plain one from
daily active returns, without a Newey-West correction. The detectable size uses the same formula
as for the spread rows, but the rows carry a "measure" column so the two cannot be mixed up.

Output: results/revision_power.csv. Every row is reported, including the ones that do not
support the headline. Numbers are annual returns as decimals unless a column name says percent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "revision_power.csv"
LEVEL = 0.95
ALPHA = 0.05
POWER = 0.80
REFERENCE_SPREAD = 0.05  # an illustrative true annual spread for the power column
LABEL = "post-registration"
MEASURE_SPREAD = "long-short quintile or factor spread (not the outperformance over the index)"
MEASURE_ACTIVE = "active return of the strategy over the S&P 500 proxy (outperformance over the index)"


def normal_interval(mean: float, se: float, level: float = LEVEL) -> tuple[float, float]:
    """Two-sided normal interval mean +/- z * se (same unit as the inputs)."""
    if se <= 0:
        raise ValueError("se must be positive")
    z = float(stats.norm.ppf(0.5 + level / 2.0))
    return mean - z * se, mean + z * se


def min_detectable(se: float, alpha: float = ALPHA, power: float = POWER) -> float:
    """Smallest true effect a one-sided z test finds with the given power: (z_a + z_p) * se."""
    if se <= 0:
        raise ValueError("se must be positive")
    return float((stats.norm.ppf(1.0 - alpha) + stats.norm.ppf(power)) * se)


def min_detectable_two_sided(se: float, alpha: float = ALPHA, power: float = POWER) -> float:
    """As min_detectable for a two-sided test: (z_{1 - alpha/2} + z_p) * se.

    The far tail is ignored, which is negligible at 80% power.
    """
    return min_detectable(se, alpha / 2.0, power)


def power_at(effect: float, se: float, alpha: float = ALPHA) -> float:
    """Power of a one-sided z test when the true effect is ``effect``: Phi(effect / se - z_a)."""
    if se <= 0:
        raise ValueError("se must be positive")
    return float(stats.norm.cdf(effect / se - stats.norm.ppf(1.0 - alpha)))


def row(source: str, universe: str, signal: str, mean: float, t: float, months: float) -> dict:
    """One output row from an annual mean spread and its t statistic."""
    if t == 0 or not np.isfinite(t):
        raise ValueError(f"cannot recover a standard error from t = {t}")
    se = abs(mean / t)
    lo, hi = normal_interval(mean, se)
    return {
        "label": LABEL,
        "measure": MEASURE_SPREAD,
        "source": source,
        "universe": universe,
        "signal": signal,
        "months": months,
        "mean_annual": mean,
        "t_stat": t,
        "se_annual": se,
        "ci95_low": lo,
        "ci95_high": hi,
        "detectable_annual_80pct_power": min_detectable(se),
        "power_if_true_spread_is_5pct": power_at(REFERENCE_SPREAD, se),
        "mean_annual_pct": mean * 100,
        "ci95_low_pct": lo * 100,
        "ci95_high_pct": hi * 100,
        "detectable_pct": min_detectable(se) * 100,
        "detectable_two_sided_pct": min_detectable_two_sided(se) * 100,
    }


def build() -> pd.DataFrame:
    """All rows: every phase 5 quintile spread, then the phase 7 raw momentum spread."""
    q = pd.read_csv(RESULTS / "phase5_quintiles.csv", index_col=[0, 1])
    rows = [
        row("phase5_quintiles.csv", u, s, float(r["Q5 − Q1"]), float(r["t"]), float("nan"))
        for (u, s), r in q.iterrows()
    ]
    m = pd.read_csv(RESULTS / "phase7_momentum_factor.csv", index_col=[0, 1])
    raw = m.loc[("12-1 momentum", "raw")]
    rows.append(
        row(
            "phase7_momentum_factor.csv",
            "S&P 500",
            "mom_12_1 (phase 7 raw spread)",
            float(raw["return (annual)"]),
            float(raw["t (mean)"]),
            float(raw["months"]),
        )
    )
    return pd.DataFrame(rows)


def active_row(source: str, label: str, active: float, te: float, ir: float, t: float) -> dict:
    """One row for a strategy's annual active return over the index.

    active: annual mean active return (decimal). te: annual tracking error. ir: information
    ratio. t: the repo's t = IR x sqrt(years). se = active / t = te / sqrt(years); the years
    implied by the file are (t / ir)^2 and are checked against te / se.
    """
    r = row(source, "S&P 500 proxy, 2010-2023", label, active, t, float("nan"))
    r["measure"] = MEASURE_ACTIVE
    r["tracking_error_annual"] = te
    r["information_ratio"] = ir
    r["years_implied"] = (t / ir) ** 2
    r["se_from_te_over_sqrt_years"] = te / (t / ir)
    return r


def build_active() -> list[dict]:
    """Baseline active-return rows from the 2010-2023 backtest tables (after and before A1)."""
    rows = []
    for name, src in (
        ("phase5_backtest_2010_2023.csv", "baseline (after the A1 share-class correction)"),
        ("phase5_backtest_2010_2023_pre_a1.csv", "baseline (before A1, for comparison)"),
    ):
        b = pd.read_csv(RESULTS / name, index_col=0).loc["Baseline (momentum + ARIMA views)"]
        rows.append(
            active_row(
                name,
                src,
                float(b["Excess vs S&P"]),
                float(b["Tracking error"]),
                float(b["IR"]),
                float(b["t-stat"]),
            )
        )
    return rows


def main() -> int:
    out = pd.concat([build(), pd.DataFrame(build_active())], ignore_index=True)
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(out)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
