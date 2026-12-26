"""Loading, cleaning and the point-in-time universe (main.ipynb sections 1-3, unchanged logic).

The cleaned tables are loaded once, lazily, and cached in cache/clean_data.pkl:

    from mts import data
    data.prices()            # date x ticker closing prices (split-adjusted, price returns only)
    data.universe(date)      # 50 largest index issuers on `date`, market caps, largest first (one listing per issuer)
"""

from __future__ import annotations

import glob
import os
import pickle
import re
from datetime import datetime
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C
from . import issuers


def parse_snapshot_date(filename: str) -> pd.Timestamp:
    """'SPX as of Sep 30 20201.xlsx' -> 2020-09-30 (some names carry a trailing copy suffix)."""
    match = re.search(r"as of (\w{3} \d{2} \d{4})", filename)
    if not match:
        raise ValueError(f"Unable to parse date from filename: {filename}")
    return pd.Timestamp(datetime.strptime(match.group(1), "%b %d %Y"))


def load_snapshots(folder=C.SNAPSHOT_DIR) -> dict:
    """{date: {'AAPL UW Equity', ...}} from the quarterly S&P 500 constituent files."""
    import openpyxl
    snapshots = {}
    for path in glob.glob(os.path.join(folder, "*.xlsx")):
        sheet = openpyxl.load_workbook(path, read_only=True, data_only=True).active
        rows = list(sheet.iter_rows(values_only=True))
        col = rows[0].index("Ticker")
        snapshots[parse_snapshot_date(os.path.basename(path))] = {r[col] for r in rows[1:] if r[col]}
    return dict(sorted(snapshots.items()))


def _clean() -> dict:
    snapshot_listings = load_snapshots()
    snapshots = {d: {l.split(" ")[0] for l in s} for d, s in snapshot_listings.items()}
    snapshot_dates = np.array(list(snapshots), dtype="datetime64[ns]")

    raw = pd.read_csv(C.DATA_PATH, parse_dates=["date"])
    stats = {"raw rows": len(raw), "raw listings": raw["ticker"].nunique(),
             "dividend-yield coverage": raw["DVD_YLD_IND"].notna().mean()}
    df = raw.dropna(subset=["PX_LAST"]).copy()
    del raw
    df["listing"] = df["ticker"]
    df["ticker"] = df["listing"].str.split(" ").str[0]
    # Keep the listing named in the latest snapshot when a company has two listings on a date
    pos = np.searchsorted(snapshot_dates, df["date"].values, side="right") - 1
    df["snapshot"] = snapshot_dates[np.clip(pos, 0, None)]
    named = pd.DataFrame([(d, l) for d, ls in snapshot_listings.items() for l in ls], columns=["snapshot", "listing"])
    named["in_snapshot"] = True
    df = df.merge(named, on=["snapshot", "listing"], how="left")
    df["in_snapshot"] = df["in_snapshot"].fillna(False).astype(bool)
    df["history"] = df.groupby("listing")["date"].transform("size")
    dup = df[df.duplicated(["ticker", "date"], keep=False)]
    spread = dup.groupby(["ticker", "date"])["PX_LAST"].agg(lambda s: s.max() / s.min() - 1)
    stats.update({"company-dates with two listings": len(spread), "listings disagreeing by >0.5%": int((spread > 0.005).sum())})
    df = (df.sort_values(["ticker", "date", "in_snapshot", "history"], ascending=[True, True, False, False])
            .drop_duplicates(["ticker", "date"]))
    stats.update({"clean rows": len(df), "companies": df["ticker"].nunique(),
                  "first date": df["date"].min(), "last date": df["date"].max()})
    wide = lambda col: df.pivot(index="date", columns="ticker", values=col)
    return {"stats": stats, "prices": wide("PX_LAST"), "mcap": wide("CUR_MKT_CAP"), "book": wide("BOOK_VAL_PER_SH"),
            "volume": wide("PX_VOLUME"), "snapshots": snapshots}


@lru_cache(maxsize=1)
def load() -> dict:
    path = C.CACHE_DIR / "clean_data.pkl"
    if path.exists():
        d = pickle.load(open(path, "rb"))
        if "stats" in d:                       # caches written before the cleaning statistics are rebuilt
            return d
    d = _clean()
    C.CACHE_DIR.mkdir(exist_ok=True)
    pickle.dump(d, open(path, "wb"))
    return d


def prices() -> pd.DataFrame:
    return load()["prices"]


def mcap() -> pd.DataFrame:
    return load()["mcap"]


def book() -> pd.DataFrame:
    return load()["book"]


def snapshots() -> dict:
    return load()["snapshots"]


def cleaning_stats() -> dict:
    """What cleaning did: raw and clean row counts, duplicate listings, dividend coverage, date range."""
    return load()["stats"]


def constituents(date) -> set:
    """Index members in the most recent snapshot on or before `date`."""
    s = snapshots()
    return s[max(d for d in s if d <= date)]


@lru_cache(maxsize=4096)
def universe(date, size: int = C.UNIVERSE_SIZE) -> pd.Series:
    """Largest index members with a price on `date`: market caps, largest first."""
    P, M = prices(), mcap()
    members = sorted(t for t in constituents(date) if t in P.columns)   # sorted: sets have no fixed order
    caps = M.loc[:date, members].iloc[-5:].ffill().iloc[-1]
    caps = caps[P.loc[date, members].notna()].dropna()
    # CUR_MKT_CAP is the whole company's cap on every share class: keep one listing per issuer,
    # so a dual-class company takes one slot and its cap is counted once
    caps = caps[issuers.one_listing_per_issuer(caps.index, date, dollar_volume())]
    # Stable sort, so equal caps keep alphabetical order on every run
    return caps.sort_values(ascending=False, kind="mergesort").head(size)


@lru_cache(maxsize=1)
def dollar_volume() -> pd.DataFrame:
    """PX_LAST x PX_VOLUME, date x ticker, used to pick the more liquid share class of one issuer."""
    d = load()
    return d["prices"] * d["volume"]


def period_ends(start, end, freq: str = "Q") -> list:
    """Last trading day of each period (Q or M), from the period before `start`, before the last day."""
    idx = prices().index
    ends = pd.Series(idx, index=idx).groupby(idx.to_period(freq)).max()
    last_day = prices().loc[:end].index[-1]
    first = pd.Timestamp(start).to_period(freq) - 1
    return [d for q, d in ends.items() if q >= first and d < last_day]


def daily_returns(date, tickers, lookback: int = C.COV_LOOKBACK, min_coverage: float = 0.8) -> pd.DataFrame:
    """Daily returns over the `lookback` days to `date`, for tickers with at least `min_coverage` of them."""
    rets = prices().loc[:date, list(tickers)].iloc[-lookback:].pct_change(fill_method=None).iloc[1:]
    return rets[rets.columns[rets.notna().mean() > min_coverage]]
