"""results/a1_class_flips.csv: a side effect of the one-listing-per-issuer rule on the cap-weighted benchmarks.

The kept share class is the more liquid one over the previous 63 trading days, so it can change between two
rebalances. A cap-weighted portfolio then sells one class and buys the other. For the S&P 500 proxy and the
top 50 this counts those flips (same issuer in the universe on consecutive rebalance dates, different kept
ticker) and the turnover they add: two times the issuer's target weight at the later date (one leg sold, one
bought), summed and divided by the years in the backtest, the same convention as the engine's "Turnover / yr"."""

import pandas as pd

from mts import config as C
from mts import data, issuers, strategies


def flips(reg, size: int) -> pd.DataFrame:
    rows, prev = [], None
    for f in reg.dates:
        u = data.universe(f, size)
        w = u / u.sum()
        cur = {issuers.issuer_of(t, f): t for t in u.index}
        if prev is not None:
            for iss, t in cur.items():
                if iss in prev and prev[iss] != t:
                    rows.append({"date": f, "issuer": iss, "from": prev[iss], "to": t, "turnover added": 2 * w[t]})
        prev = cur
    return pd.DataFrame(rows)


if __name__ == "__main__":
    reg = strategies.Registry()
    years = (data.prices().loc[:reg.end].index[-1] - reg.dates[0]).days / 365.25
    after = pd.read_csv(C.RESULTS_DIR / "phase5_backtest_2010_2023.csv", index_col=0)["Turnover / yr"]
    before = pd.read_csv(C.RESULTS_DIR / "phase5_backtest_2010_2023_pre_a1.csv", index_col=0)["Turnover / yr"]
    out = []
    for name, size in (("Cap-weight S&P 500", 10_000), ("Cap-weight top 50", 50)):
        fl = flips(reg, size)
        out.append({"portfolio": name, "rebalances": len(reg.dates), "share-class flips": len(fl),
                    "issuers flipping": fl["issuer"].nunique() if len(fl) else 0,
                    "turnover per year from flips": fl["turnover added"].sum() / years if len(fl) else 0.0,
                    "turnover per year, before correction": before[name], "turnover per year, after correction": after[name]})
    res = pd.DataFrame(out)
    res.to_csv(C.RESULTS_DIR / "a1_class_flips.csv", index=False)
    print(res.round(4).to_string(index=False))
