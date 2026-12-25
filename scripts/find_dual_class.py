"""Find candidate dual-class pairs: listings of one company that the universe would count twice.

Two checks, both on days when the listings are index members with a price:
  1. caps equal to a relative 1e-6 (Bloomberg repeats the company cap on each share class);
  2. the same Name in one snapshot file (tickers/*.xlsx) under two different tickers.
Equal caps alone are not proof (ticker rolls and coincidences show up too), so the output is a
list to check by hand against company names and dates, and mts/issuers.py holds the verdict."""

import glob
import os

import numpy as np
import openpyxl
import pandas as pd

from mts import config as C
from mts import data

REL_TOL = 1e-6


def member_mask(d) -> pd.DataFrame:
    """date x ticker: True when the ticker is in the latest snapshot and has a price."""
    P, S = d["prices"], d["snapshots"]
    snap_dates = pd.DatetimeIndex(sorted(S))
    pos = snap_dates.searchsorted(P.index, side="right") - 1
    cols = {t: i for i, t in enumerate(P.columns)}
    mask = np.zeros(P.shape, dtype=bool)
    for i, k in enumerate(snap_dates):
        idx = [cols[t] for t in S[k] if t in cols]
        mask[np.ix_(np.where(pos == i)[0], idx)] = True
    return pd.DataFrame(mask & P.notna().values, index=P.index, columns=P.columns)


def equal_cap_pairs(d) -> pd.DataFrame:
    M, mem = d["mcap"], member_mask(d)
    found = {}
    for date in M.index:
        caps = M.loc[date][mem.loc[date]].dropna().sort_values()
        v, t = caps.values, caps.index.values
        for i in np.where(np.diff(v) <= REL_TOL * v[1:])[0]:
            key = tuple(sorted((t[i], t[i + 1])))
            first, _, n = found.get(key, (date, date, 0))
            found[key] = (first, date, n + 1)
    return pd.DataFrame([(a, b, f.date(), l.date(), n) for (a, b), (f, l, n) in found.items()],
                        columns=["ticker_a", "ticker_b", "first", "last", "days"]).sort_values("days", ascending=False)


def same_name_pairs() -> pd.DataFrame:
    rows = []
    for path in glob.glob(os.path.join(C.SNAPSHOT_DIR, "*.xlsx")):
        sheet = openpyxl.load_workbook(path, read_only=True, data_only=True).active
        data_rows = list(sheet.iter_rows(values_only=True))
        head = [str(c).strip() for c in data_rows[0]]
        date = data.parse_snapshot_date(os.path.basename(path))
        rows += [(date, r[head.index("Name")], r[head.index("Ticker")].split(" ")[0]) for r in data_rows[1:] if r[0]]
    df = pd.DataFrame(rows, columns=["snapshot", "name", "ticker"])
    g = df.groupby(["snapshot", "name"])["ticker"].nunique()
    df = df.set_index(["snapshot", "name"]).loc[g[g > 1].index].reset_index()
    return (df.groupby("name").agg(tickers=("ticker", lambda s: sorted(set(s))), first=("snapshot", "min"),
                                   last=("snapshot", "max"), snapshots=("snapshot", "nunique")))


if __name__ == "__main__":
    print("Equal caps (index members with a price on the same day):")
    print(equal_cap_pairs(data.load()).to_string(index=False))
    print("\nSame name, different tickers, in one snapshot:")
    print(same_name_pairs().to_string())
