"""List the ARIMA view keys (date, ticker) the corrected universe needs that cache/arima_views.pkl lacks.

Read-only: nothing is fitted. Needed keys follow strategies.Registry: every ticker with signals in
the top-50 universe on each formation date (ctx), plus the baseline's picks from the full index
(ctx_full). Run with --old to compute the same set with the issuer rule switched off."""

import argparse
import pickle

import pandas as pd

from mts import baseline as BL
from mts import config as C
from mts import data, issuers


def needed_keys(dates) -> set:
    keys = set()
    for f in dates:
        top = data.universe(f)
        keys |= {(f, t) for t in BL.momentum_signals(f, list(top.index)).index}
        sp = data.universe(f, 10_000)
        sig = BL.momentum_signals(f, list(sp.index))
        keys |= {(f, t) for t in BL.select_stocks(sig, C.BASE["n_select"], C.BASE["rsi_max"]).index}
    return keys


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", action="store_true", help="switch the issuer rule off")
    args = ap.parse_args()
    if args.old:
        issuers.ISSUER_SPELLS = ()
    dates = data.period_ends("2010-01-01", "2023-12-31")
    cache = set(pickle.load(open(C.CACHE_DIR / "arima_views.pkl", "rb")))
    need = needed_keys(dates)
    missing = sorted(need - cache)
    print(f"{'old' if args.old else 'new'} rule: {len(dates)} dates, {len(need):,} keys needed, "
          f"{len(cache):,} cached, {len(missing)} missing, {len(cache - need):,} cached but unused")
    for d, g in pd.DataFrame(missing, columns=["date", "ticker"]).groupby("date"):
        print(f"  {d.date()}: {', '.join(g['ticker'])}")
