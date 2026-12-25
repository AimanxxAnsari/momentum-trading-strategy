"""Count index members that stop trading inside a quarter, 2010-2023 (read-only, prints counts only).

Definition. For each snapshot k from 2010 on that has a next snapshot, take its members that have a
price on the last trading day on or before the snapshot date. A member "stops within the quarter"
when its last valid price in the whole data set falls on a trading day before the last trading day
that precedes the next snapshot (so it did not simply last until the quarter end), and before the
end of the data. Last trading days are read from the price index. Members that never traded after
the snapshot are counted separately. "Held" means the baseline's target weights at the formation
date that opens the holding period containing the last price date are positive for that ticker
(baseline as published, so the issuer rule is switched off for this check)."""

import argparse

import pandas as pd

from mts import config as C
from mts import data, issuers, strategies

MARGIN_DAYS = (0, 5)          # trading days before the quarter end that still count as "within"


def stop_events() -> pd.DataFrame:
    P, S = data.prices(), data.snapshots()
    last_valid = P.apply(lambda s: s.last_valid_index())
    dates = sorted(S)
    rows = []
    for k, nxt in zip(dates, dates[1:]):
        if k < pd.Timestamp("2010-01-01") or k > pd.Timestamp("2023-12-31"):
            continue
        before = P.index[P.index <= k][-1]
        quarter_end = P.index[P.index < nxt][-1]
        for t in S[k]:
            if t not in P.columns or pd.isna(P.at[before, t]):
                continue
            L = last_valid[t]
            if L < quarter_end and L < P.index[-1]:
                rows.append({"snapshot": k, "ticker": t, "last_price": L,
                             "days_before_quarter_end": int((P.index[(P.index > L) & (P.index <= quarter_end)]).size)})
    return pd.DataFrame(rows)


def held_by_baseline(events: pd.DataFrame) -> pd.Series:
    reg = strategies.Registry()
    w = reg.baseline()
    weights = {f: w(f) for f in reg.dates}
    out = []
    for _, e in events.iterrows():
        f = max((d for d in reg.dates if d <= e["last_price"]), default=None)
        out.append(f is not None and weights[f].get(e["ticker"], 0) > 1e-9)
    return pd.Series(out, index=events.index)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--held", action="store_true", help="also check the published baseline's holdings (slow)")
    args = ap.parse_args()
    issuers.ISSUER_SPELLS = ()
    ev = stop_events()
    print(f"members stopping before the last trading day of their quarter: {len(ev)} "
          f"({ev['ticker'].nunique()} distinct tickers)")
    for m in MARGIN_DAYS[1:]:
        print(f"  of which at least {m} trading days before quarter end: {(ev['days_before_quarter_end'] >= m).sum()}")
    print(ev.groupby(ev["snapshot"].dt.year).size().to_string())
    if args.held:
        ev["held"] = held_by_baseline(ev)
        print(f"held by the published baseline when they stopped: {int(ev['held'].sum())} of {len(ev)}")
        print(f"  among those at least 5 days before quarter end: "
              f"{int(ev.loc[ev['days_before_quarter_end'] >= 5, 'held'].sum())} of {(ev['days_before_quarter_end'] >= 5).sum()}")
        far = ev["days_before_quarter_end"] >= 5
        pd.DataFrame({"metric": ["members stopping within a quarter", "of which 5 or more trading days before quarter end",
                                 "held by the published baseline when they stopped"],
                      "value": [len(ev), int(far.sum()), int(ev["held"].sum())]}
                     ).to_csv(C.RESULTS_DIR / "a3_stopped_members.csv", index=False)
