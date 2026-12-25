"""Which listings belong to the same company, and the one-listing-per-issuer rule.

CUR_MKT_CAP is the whole company's market cap and Bloomberg repeats it on every share class.
Ranking listings by cap therefore counts a dual-class company twice (GOOG and GOOGL, say), which
pushes a real top-50 name out of the universe and double-weights the company in cap-weighted
benchmarks. The map below says which tickers are the same issuer on which dates. Tickers are
reused by different companies over time, so every entry has a date range and issuers are never
inferred from equal or near-equal caps (CTVA and IDXX are within 0.1% on some dates by chance).

How the entries were found (scripts/find_dual_class.py): every pair of listings whose caps are equal
(identical in the data; the search tolerance is a relative 1e-6) on days when both are index members and both have a price, cross-checked against
the Name column of the snapshot files. Exactly seven pairs qualify. Each date range starts on the
first day the listing has a price in the data and ends on its last one.

    GOOG / GOOGL    Alphabet, class C and class A.
    FOX / FOXA      Fox Corp, from the 2019 spin-off. In this data the 2013-2019 company (21st
                    Century Fox) sits under the TFCF / TFCFA tickers, so FOX and FOXA have no
                    earlier history to separate out.
    NWS / NWSA      News Corp as re-formed in mid-2013. The old News Corp is the TFCF / TFCFA
                    history (it was renamed Twenty-First Century Fox when the publishing arm was
                    split off), so the two News Corps never share a ticker in this data.
    TFCF / TFCFA    News Corp until June 2013, then Twenty-First Century Fox, until the Disney deal
                    in March 2019. One issuer throughout: only the name changed.
    UA / UAA        Under Armour, class C and class A.
    DISCA / DISCK   Discovery. DISCA before 2008-09-18 was Discovery Holding Co, a different
                    issuer that never overlapped DISCK, so it gets its own id.
    CMCSA / CMCSK   Comcast, class A and class A special.

A ticker with no entry is its own issuer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

VOLUME_WINDOW = 63            # trading days of dollar volume used to pick the more liquid listing


@dataclass(frozen=True)
class IssuerSpell:
    """`ticker` belongs to `issuer_id` from `valid_from` to `valid_to`, both inclusive.
    valid_to None means still valid at the end of the data."""
    ticker: str
    issuer_id: str
    valid_from: str
    valid_to: str | None = None


ISSUER_SPELLS: tuple[IssuerSpell, ...] = (
    IssuerSpell("GOOGL", "ALPHABET", "2004-08-19"),
    IssuerSpell("GOOG", "ALPHABET", "2014-03-27"),
    IssuerSpell("FOX", "FOX_CORP", "2019-03-13"),
    IssuerSpell("FOXA", "FOX_CORP", "2019-03-13"),
    IssuerSpell("NWS", "NEWS_CORP_2013", "2013-06-19"),
    IssuerSpell("NWSA", "NEWS_CORP_2013", "2013-06-19"),
    IssuerSpell("TFCFA", "TWENTY_FIRST_CENTURY_FOX", "2000-01-03", "2019-03-19"),
    IssuerSpell("TFCF", "TWENTY_FIRST_CENTURY_FOX", "2008-12-29", "2019-03-19"),
    IssuerSpell("UAA", "UNDER_ARMOUR", "2006-12-18"),
    IssuerSpell("UA", "UNDER_ARMOUR", "2016-03-23"),
    IssuerSpell("DISCA", "DISCOVERY_HOLDING", "2005-07-21", "2008-09-17"),
    IssuerSpell("DISCA", "DISCOVERY", "2008-09-18", "2022-04-08"),
    IssuerSpell("DISCK", "DISCOVERY", "2008-09-18", "2022-04-08"),
    IssuerSpell("CMCSA", "COMCAST", "2000-01-03"),
    IssuerSpell("CMCSK", "COMCAST", "2000-01-03", "2015-12-11"),
)


def _validate(spells) -> None:
    """A ticker may not have two issuers on the same day."""
    by_ticker: dict[str, list] = {}
    for s in spells:
        lo = pd.Timestamp(s.valid_from)
        hi = pd.Timestamp(s.valid_to) if s.valid_to else pd.Timestamp.max
        if hi < lo:
            raise ValueError(f"{s.ticker}: valid_to before valid_from")
        by_ticker.setdefault(s.ticker, []).append((lo, hi, s.issuer_id))
    for t, rows in by_ticker.items():
        rows.sort()
        for (_, h1, _), (l2, _, _) in zip(rows, rows[1:]):
            if l2 <= h1:
                raise ValueError(f"{t}: overlapping issuer date ranges")


_validate(ISSUER_SPELLS)


def issuer_of(ticker: str, date, spells=None) -> str:
    """Issuer id of `ticker` on `date`; a ticker with no entry covering the date is its own issuer."""
    spells = ISSUER_SPELLS if spells is None else spells     # looked up at call time so tests can swap the map
    date = pd.Timestamp(date)
    for s in spells:
        if s.ticker != ticker:
            continue
        if pd.Timestamp(s.valid_from) <= date and (s.valid_to is None or date <= pd.Timestamp(s.valid_to)):
            return s.issuer_id
    return ticker


def median_dollar_volume(dollar_volume: pd.DataFrame, date, tickers, window: int = VOLUME_WINDOW) -> pd.Series:
    """Median of PX_LAST x PX_VOLUME over the `window` trading rows ending on `date` (inclusive).
    Only rows up to `date` are read, so nothing after the formation date can leak in. Days without a
    value are skipped; a ticker with none gets NaN."""
    recent = dollar_volume.loc[:date, list(tickers)].iloc[-window:]
    return recent.median(axis=0, skipna=True)


def one_listing_per_issuer(tickers, date, dollar_volume: pd.DataFrame, spells=None,
                           window: int = VOLUME_WINDOW) -> list:
    """Keep one listing per issuer on `date`: the one with the higher median dollar volume over the
    previous `window` trading days. Ties, and listings with no volume history, go to the alphabetically
    first ticker, so the choice is the same on every run. Returns the kept tickers in input order."""
    tickers = list(tickers)
    groups: dict[str, list] = {}
    for t in tickers:
        groups.setdefault(issuer_of(t, date, spells), []).append(t)
    contested = [t for g in groups.values() if len(g) > 1 for t in g]
    if not contested:
        return tickers
    dv = median_dollar_volume(dollar_volume, date, contested, window)
    def rank_key(t):
        v = dv.get(t, np.nan)
        return (-v if np.isfinite(v) else np.inf, t)      # highest volume first, no history last, then name

    keep = {min(g, key=rank_key) for g in groups.values()}
    return [t for t in tickers if t in keep]
