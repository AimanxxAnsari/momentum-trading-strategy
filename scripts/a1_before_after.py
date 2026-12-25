"""results/a1_before_after.csv: headline figures before (results/<name>_pre_a1.csv) and after the
share-class correction (results/<name>.csv). Every number is read from those files; nothing is typed in.

A row selector is a string (exact index label) or a tuple for a two-level index. A tuple element ending
in '*' matches by prefix, for labels that carry the name of the best trial."""

import pandas as pd

from mts import config as C

BT = "phase5_backtest_2010_2023"
TB = "phase8_sharpe_tbill"
BASE = "Baseline (momentum + ARIMA views)"
SPEC = [
    ("Baseline CAGR", BT, BASE, "CAGR"),
    ("Baseline Sharpe, constant 3%", BT, BASE, "Sharpe"),
    ("Baseline Sharpe, T-bill", TB, "Baseline", "Sharpe, T-bill"),
    ("Baseline turnover per year", BT, BASE, "Turnover / yr"),
    ("Baseline excess return vs S&P proxy", BT, BASE, "Excess vs S&P"),
    ("S&P 500 proxy CAGR", BT, "Cap-weight S&P 500", "CAGR"),
    ("S&P 500 proxy Sharpe, T-bill", TB, "Cap-weight S&P 500", "Sharpe, T-bill"),
    ("Cap-weight top 50 CAGR", BT, "Cap-weight top 50", "CAGR"),
    ("Cap-weight top 50 Sharpe, T-bill", TB, "Cap-weight top 50", "Sharpe, T-bill"),
    ("Equal-weight top 50 Sharpe, T-bill", TB, "Equal-weight top 50", "Sharpe, T-bill"),
    ("Momentum factor (12-1, raw) max drawdown", "phase7_momentum_factor", ("12-1 momentum", "raw"), "max drawdown"),
    ("Baseline factor alpha vs S&P proxy (annual)", "phase8_attribution_vs_sp500", "Baseline", "alpha (annual)"),
    ("Baseline factor alpha vs S&P proxy, t-stat", "phase8_attribution_vs_sp500", "Baseline", "alpha t"),
    ("Baseline Mom loading vs S&P proxy", "phase8_attribution_vs_sp500", "Baseline", "Mom"),
    ("Baseline Mom loading vs S&P proxy, t-stat", "phase8_attribution_vs_sp500", "Baseline", "Mom t"),
    ("Baseline factor alpha vs market (annual)", "phase8_attribution_total", "Baseline", "alpha (annual)"),
    ("Baseline Mom loading vs market", "phase8_attribution_total", "Baseline", "Mom"),
    ("Best of 47 trials: IR", "phase8_deflated_sharpe", ("best trial*", "all 47 trials"), "IR (annual)"),
    ("Best of 47 trials: deflated Sharpe, all 47 trials", "phase8_deflated_sharpe", ("best trial*", "all 47 trials"), "deflated Sharpe"),
    ("Best of 47 trials: deflated Sharpe, 4 trials", "phase8_deflated_sharpe", ("best trial*", "4 trials*"), "deflated Sharpe"),
    ("Best of 47 trials: deflated Sharpe, 2.2 effective trials", "phase8_deflated_sharpe", ("best trial*", "2.2 effective*"), "deflated Sharpe"),
    ("PBO, Phases 1-5 vs S&P proxy", "phase8_overfitting_by_group", "Phases 1–5, vs S&P 500 proxy", "PBO"),
    ("PBO, Phases 6-7 vs top 50", "phase8_overfitting_by_group", "Phases 6–7, vs cap-weighted top 50", "PBO"),
    ("PBO, all 47 pooled", "phase8_overfitting_by_group", "All 47 pooled, vs S&P 500 proxy", "PBO"),
    ("In-sample winner OOS IR, Phases 1-5", "phase8_overfitting_by_group", "Phases 1–5, vs S&P 500 proxy", "in-sample winner: IR out of sample"),
    ("In-sample winner OOS IR, Phases 6-7", "phase8_overfitting_by_group", "Phases 6–7, vs cap-weighted top 50", "in-sample winner: IR out of sample"),
    ("In-sample winner OOS IR, all 47 pooled", "phase8_overfitting_by_group", "All 47 pooled, vs S&P 500 proxy", "in-sample winner: IR out of sample"),
]


def _match(label, want) -> bool:
    parts = label if isinstance(label, tuple) else (label,)
    want = want if isinstance(want, tuple) else (want,)
    return len(parts) == len(want) and all(p.startswith(w[:-1]) if w.endswith("*") else p == w
                                           for p, w in zip(parts, want))


def read(name: str, suffix: str = "") -> pd.DataFrame:
    two_level = name in {"phase7_momentum_factor", "phase8_deflated_sharpe", "phase5_quintiles"}
    return pd.read_csv(C.RESULTS_DIR / f"{name}{suffix}.csv", index_col=[0, 1] if two_level else 0)


def lookup(df: pd.DataFrame, row, col) -> float:
    hits = [i for i in df.index if _match(i, row)]
    if len(hits) != 1:
        raise KeyError(f"{row!r}: {len(hits)} matching rows")
    return float(df.loc[hits[0], col])


def ic_specs():
    """IC and its t-statistic for the two signals the write-up leans on, every horizon, both universes;
    plus the Q5 - Q1 quintile spread."""
    ic = pd.read_csv(C.RESULTS_DIR / "phase5_ic.csv")
    for (u, s, h), _ in ic[ic.signal.isin(["mom_12_1", "hist_mean"])].groupby(["universe", "signal", "horizon"]):
        for col in ("IC", "t"):
            yield f"{'IC' if col == 'IC' else 'IC t-stat'}: {u}, {s}, {h}", "phase5_ic", (u, s, h), col
    for u in ("S&P 500", "Top 50"):
        for s in ("mom_12_1", "hist_mean"):
            for col in ("Q5 − Q1", "t"):
                yield f"{'Quintile spread' if col != 't' else 'Quintile spread t-stat'}: {u}, {s}", "phase5_quintiles", (u, s), col


def ic_lookup(name, suffix, row, col) -> float:
    if name == "phase5_ic":
        d = pd.read_csv(C.RESULTS_DIR / f"{name}{suffix}.csv")
        u, s, h = row
        return float(d[(d.universe == u) & (d.signal == s) & (d.horizon == h)][col].iloc[0])
    return lookup(read(name, suffix), row, col)


def ranges(suffix: str) -> dict:
    """Spread statistics over all 47 variants."""
    a = pd.read_csv(C.RESULTS_DIR / f"phase8_attribution_all_trials{suffix}.csv", index_col=0)["alpha t"]
    b = pd.read_csv(C.RESULTS_DIR / f"phase8_sharpe_difference_bootstrap{suffix}.csv", index_col=0)["p"].astype(float)
    return {"Lowest factor-alpha t-stat across 47 variants": ("phase8_attribution_all_trials.csv", a.min()),
            "Highest factor-alpha t-stat across 47 variants": ("phase8_attribution_all_trials.csv", a.max()),
            "Smallest Sharpe-difference bootstrap p-value": ("phase8_sharpe_difference_bootstrap.csv", b.min())}


def build() -> pd.DataFrame:
    rows = []
    for metric, name, row, col in SPEC + list(ic_specs()):
        get = ic_lookup if name in ("phase5_ic", "phase5_quintiles") else lambda n, s, r, c: lookup(read(n, s), r, c)
        before, after = get(name, "_pre_a1", row, col), get(name, "", row, col)
        rows.append({"metric": metric, "source_file": f"{name}.csv", "before": before, "after": after,
                     "change": after - before})
    old, new = ranges("_pre_a1"), ranges("")
    for metric, (src, before) in old.items():
        rows.append({"metric": metric, "source_file": src, "before": before, "after": new[metric][1],
                     "change": new[metric][1] - before})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = build()
    out.to_csv(C.RESULTS_DIR / "a1_before_after.csv", index=False)
    print(f"wrote results/a1_before_after.csv ({len(out)} rows)")
