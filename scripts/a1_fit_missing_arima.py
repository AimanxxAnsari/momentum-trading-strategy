"""Fit only the ARIMA keys the corrected universe needs and the cache lacks, then check that every
existing entry is untouched and nothing but the missing keys was added."""

import copy
import pickle

from mts import config as C
from mts import arima, data
from scripts.arima_missing_keys import needed_keys

if __name__ == "__main__":
    path = C.CACHE_DIR / "arima_views.pkl"
    before = pickle.load(open(path, "rb"))
    snapshot = copy.deepcopy(before)
    missing = sorted(needed_keys(data.period_ends("2010-01-01", "2023-12-31")) - set(before))
    print(f"fitting {len(missing)} missing keys")
    arima.arima_views(missing)
    after = pickle.load(open(path, "rb"))
    assert all(after[k] == snapshot[k] for k in snapshot), "an existing key changed"
    assert set(after) - set(snapshot) == set(missing) and len(after) == len(snapshot) + len(missing)
    print(f"ok: {len(snapshot):,} old keys identical, {len(missing)} added, {len(after):,} total")
