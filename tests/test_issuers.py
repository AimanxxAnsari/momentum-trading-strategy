"""One listing per issuer: synthetic data only, no Bloomberg files."""

import numpy as np
import pandas as pd
import pytest

from mts import data, issuers
from mts.issuers import IssuerSpell, issuer_of, one_listing_per_issuer

DATES = pd.bdate_range("2020-01-01", periods=120)
SPELLS = (
    IssuerSpell("AAA", "ALPHA", "2020-01-01"),
    IssuerSpell("AAB", "ALPHA", "2020-01-01"),
    # FOO is reused: one company until 2020-03-31, a different one afterwards
    IssuerSpell("FOO", "OLD_FOO", "2020-01-01", "2020-03-31"),
    IssuerSpell("FOOA", "OLD_FOO", "2020-01-01", "2020-03-31"),
    IssuerSpell("FOO", "NEW_FOO", "2020-04-01"),
    IssuerSpell("FOOA", "NEW_FOO_A", "2020-04-01"),
)


def dollar_volume(**series):
    return pd.DataFrame({t: np.broadcast_to(np.asarray(v, dtype=float), len(DATES)) for t, v in series.items()},
                        index=DATES)


def test_two_listings_of_one_issuer_collapse_to_one():
    dv = dollar_volume(AAA=10, AAB=20, ZZZ=5)
    kept = one_listing_per_issuer(["AAA", "AAB", "ZZZ"], DATES[-1], dv, SPELLS)
    assert kept == ["AAB", "ZZZ"]


def test_higher_median_dollar_volume_wins_whatever_the_ticker_order():
    dv = dollar_volume(AAA=10, AAB=20)
    assert one_listing_per_issuer(["AAA", "AAB"], DATES[-1], dv, SPELLS) == ["AAB"]
    dv = dollar_volume(AAA=30, AAB=20)
    assert one_listing_per_issuer(["AAB", "AAA"], DATES[-1], dv, SPELLS) == ["AAA"]


def test_tie_goes_to_the_alphabetically_first_ticker_and_is_repeatable():
    dv = dollar_volume(AAA=10, AAB=10)
    runs = {tuple(one_listing_per_issuer(order, DATES[-1], dv, SPELLS)) for order in (["AAA", "AAB"], ["AAB", "AAA"])}
    assert runs == {("AAA",)}


def test_listing_without_volume_history_loses_to_one_with_history():
    dv = dollar_volume(AAA=np.nan, AAB=1)
    assert one_listing_per_issuer(["AAA", "AAB"], DATES[-1], dv, SPELLS) == ["AAB"]


def test_a_reused_ticker_maps_to_different_issuers_in_different_periods():
    assert issuer_of("FOO", "2020-03-31", SPELLS) == "OLD_FOO"
    assert issuer_of("FOO", "2020-04-01", SPELLS) == "NEW_FOO"
    assert issuer_of("FOOA", "2020-03-31", SPELLS) == "OLD_FOO"
    assert issuer_of("FOOA", "2020-04-01", SPELLS) == "NEW_FOO_A"
    assert issuer_of("NOT_MAPPED", "2020-04-01", SPELLS) == "NOT_MAPPED"


def test_date_ranges_decide_whether_two_tickers_collapse():
    dv = dollar_volume(FOO=5, FOOA=9)
    before = one_listing_per_issuer(["FOO", "FOOA"], pd.Timestamp("2020-03-31"), dv, SPELLS)
    after = one_listing_per_issuer(["FOO", "FOOA"], pd.Timestamp("2020-04-01"), dv, SPELLS)
    assert before == ["FOOA"]                  # one company then
    assert after == ["FOO", "FOOA"]            # two different companies now, nothing collapses


def test_overlapping_ranges_for_one_ticker_are_rejected():
    bad = (IssuerSpell("X", "ONE", "2020-01-01", "2020-06-30"), IssuerSpell("X", "TWO", "2020-06-30"))
    with pytest.raises(ValueError):
        issuers._validate(bad)


def test_the_volume_window_never_reads_data_after_the_date():
    vol = np.r_[np.full(60, 1.0), np.full(60, 1.0)]
    a, b = vol.copy(), vol.copy()
    a[:60] = 2.0                               # AAA is the more liquid listing up to day 59 ...
    a[60:] = 0.0                               # ... and dries up completely afterwards
    dv = pd.DataFrame({"AAA": a, "AAB": b}, index=DATES)
    on = DATES[59]
    assert one_listing_per_issuer(["AAA", "AAB"], on, dv, SPELLS) == ["AAA"]
    future_changed = dv.copy()
    future_changed.iloc[60:] = future_changed.iloc[60:] * 1000 + 5
    assert one_listing_per_issuer(["AAA", "AAB"], on, future_changed, SPELLS) == ["AAA"]
    # and the same call on a later date does see the change
    assert one_listing_per_issuer(["AAA", "AAB"], DATES[-1], dv, SPELLS) == ["AAB"]


def test_window_is_the_last_63_rows_up_to_the_date():
    v = np.arange(1, len(DATES) + 1, dtype=float)
    dv = pd.DataFrame({"AAA": v, "AAB": v}, index=DATES)
    med = issuers.median_dollar_volume(dv, DATES[99], ["AAA"], window=63)
    assert med["AAA"] == pytest.approx(np.median(v[37:100]))


def test_the_real_issuer_map_is_consistent():
    issuers._validate(issuers.ISSUER_SPELLS)
    assert issuer_of("GOOG", "2020-06-30") == issuer_of("GOOGL", "2020-06-30")
    assert issuer_of("CMCSA", "2015-09-30") == issuer_of("CMCSK", "2015-09-30")
    # the 2013 News Corp and the 21st Century Fox lineage are different companies
    assert issuer_of("NWS", "2016-01-04") != issuer_of("TFCF", "2016-01-04")
    # coincidentally similar caps are not evidence of one issuer
    assert issuer_of("CTVA", "2020-06-30") != issuer_of("IDXX", "2020-06-30")


# -- the data layer: universe() on a synthetic market -----------------------------------

@pytest.fixture
def synthetic_market(monkeypatch):
    dates = pd.bdate_range("2019-01-01", periods=100)
    cols = ["BIG", "AAA", "AAB", "MID", "SMALL"]
    prices = pd.DataFrame(10.0, index=dates, columns=cols)
    caps = pd.DataFrame({"BIG": 900.0, "AAA": 800.0, "AAB": 800.0, "MID": 500.0, "SMALL": 100.0}, index=dates)
    volume = pd.DataFrame({"BIG": 1e6, "AAA": 1e5, "AAB": 3e5, "MID": 1e6, "SMALL": 1e6}, index=dates)
    snap = {dates[0]: set(cols)}
    book = prices * 0
    fake = {"prices": prices, "mcap": caps, "volume": volume, "book": book, "snapshots": snap, "stats": {}}
    data.load.cache_clear(); data.universe.cache_clear(); data.dollar_volume.cache_clear()
    monkeypatch.setattr(data, "load", lambda: fake)
    monkeypatch.setattr(issuers, "ISSUER_SPELLS", (IssuerSpell("AAA", "ALPHA", "2019-01-01"), IssuerSpell("AAB", "ALPHA", "2019-01-01")))
    yield dates
    data.universe.cache_clear(); data.dollar_volume.cache_clear()


def test_universe_counts_a_dual_class_company_once(synthetic_market):
    u = data.universe(synthetic_market[-1], 10)
    assert list(u.index) == ["BIG", "AAB", "MID", "SMALL"]     # AAB: the more liquid class of ALPHA
    assert u.sum() == pytest.approx(900 + 800 + 500 + 100)     # ALPHA's 800 is counted once
    top3 = data.universe(synthetic_market[-1], 3)
    assert list(top3.index) == ["BIG", "AAB", "MID"]           # the freed slot goes to the next company
