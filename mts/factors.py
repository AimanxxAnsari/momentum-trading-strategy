"""Fama-French factors and the risk-free rate (Phase 8), from Kenneth French's data library.

    python -m mts.factors          # download (or check) the files against factors/manifest.json
    python -m mts.factors --update-manifest   # accept a newer vintage and rewrite the manifest
    from mts import factors
    factors.load()                 # daily Mkt-RF, SMB, HML, RMW, CMA, Mom, RF as decimals

The zip files are not committed (see .gitignore); factors/manifest.json records each file's source
URL, size, SHA-256, download time and the CRSP vintage stated in the file, so the exact version used
can be checked or fetched again.
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from datetime import datetime, timezone

import pandas as pd

from . import config as C

BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "five_factors": "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "momentum": "F-F_Momentum_Factor_daily_CSV.zip",
    "five_factors_monthly": "F-F_Research_Data_5_Factors_2x3_CSV.zip",   # monthly RF: finer precision
}
FACTOR_DIR = C.ROOT / "factors"
MANIFEST = FACTOR_DIR / "manifest.json"


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _vintage(text: str) -> str:
    first = text.splitlines()[0]
    return first.split("using the ")[-1].split(" CRSP")[0] if "CRSP" in first else ""


class FactorDataMismatchError(ValueError):
    """A factor file does not match the SHA-256 recorded in factors/manifest.json."""


def _fetch(name: str) -> bytes:
    req = urllib.request.Request(BASE_URL + name, headers={"User-Agent": "research-script"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def _describe(key: str, name: str, data: bytes) -> dict:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        inner = z.namelist()[0]
        text = z.read(inner).decode("latin-1")
    return {"url": BASE_URL + name, "file": name, "csv_in_zip": inner, "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "crsp_vintage": _vintage(text)}


def download(force: bool = False, update_manifest: bool = False, fetch=_fetch,
             factor_dir=None, manifest_path=None) -> dict:
    """Make sure the factor files are present and match factors/manifest.json.

    A file that is missing (or all of them, with force) is downloaded with `fetch(name) -> bytes`. When the
    manifest holds a SHA-256 for a file, the bytes must match it or FactorDataMismatchError is raised naming
    the expected and actual hash and CRSP vintage, and nothing is written. Ken French revises these files every
    month, so a newer vintage will not match: pass update_manifest=True (`--update-manifest`) knowingly to accept
    it. The manifest is rewritten only then. Returns the manifest entries for the files as found."""
    factor_dir = factor_dir or FACTOR_DIR
    manifest_path = manifest_path or MANIFEST
    factor_dir.mkdir(exist_ok=True)
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    found = {}
    for key, name in FILES.items():
        path = factor_dir / name
        fresh = force or not path.exists()
        data = fetch(name) if fresh else path.read_bytes()
        entry = _describe(key, name, data)
        expected = manifest.get(key, {}).get("sha256")
        if expected and expected != entry["sha256"] and not update_manifest:
            raise FactorDataMismatchError(
                f"{name}: expected sha256 {expected} (CRSP vintage {manifest[key].get('crsp_vintage')}), "
                f"got {entry['sha256']} (CRSP vintage {entry['crsp_vintage']}). The file differs from the one the "
                "Phase 8 results were built on; rerun with --update-manifest only if a newer vintage is intended.")
        if fresh:
            path.write_bytes(data)
            entry["downloaded_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        else:
            entry["downloaded_at"] = manifest.get(key, {}).get("downloaded_at")
        found[key] = {k: v for k, v in entry.items() if v is not None}
    if update_manifest:
        manifest_path.write_text(json.dumps(found, indent=2) + "\n")
    return found


def _parse(path) -> pd.DataFrame:
    """The daily table inside a Ken French zip: header row starts with ',', ends at the first blank line."""
    with zipfile.ZipFile(path) as z:
        lines = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith(","))
    end = next((i for i in range(start + 1, len(lines)) if not lines[i].strip()), len(lines))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:end])), index_col=0)
    fmt = "%Y%m" if len(str(df.index[0]).strip()) == 6 else "%Y%m%d"
    df.index = pd.to_datetime(df.index.astype(str).str.strip(), format=fmt)
    df.columns = [c.strip() for c in df.columns]
    return df / 100.0                                  # the files are in percent


def daily_rf(index: pd.DatetimeIndex, monthly_rf: pd.Series) -> pd.Series:
    """Spread each month's T-bill return evenly over that month's trading days in `index`
    (compounding to the monthly rate)."""
    month = index.to_period("M")
    days = pd.Series(1, index=index).groupby(month).transform("size")
    m = monthly_rf.copy()
    m.index = m.index.to_period("M")
    rate = m.reindex(month).values
    return pd.Series((1 + rate) ** (1 / days.values) - 1, index=index)


def tbill_annual(date) -> float:
    """The annualised 1-month T-bill rate known on `date`: the return of the bill bought at the end of
    `date`'s month and held through the next month, compounded to a year. Used as the risk-free
    rate in Black-Litterman views, so it must not use returns after `date`."""
    monthly = _parse(FACTOR_DIR / FILES["five_factors_monthly"])["RF"]
    monthly.index = monthly.index.to_period("M")
    nxt = pd.Timestamp(date).to_period("M") + 1
    return float((1 + monthly.loc[nxt]) ** 12 - 1)


def load() -> pd.DataFrame:
    """Daily factor returns and the risk-free rate, as decimals: Mkt-RF, SMB, HML, RMW, CMA, Mom, RF.

    RF is the monthly 1-month T-bill return spread over each month's trading days: the daily file
    rounds it to 0.01% a day, too coarse when the rate is a few thousandths of a percent a day."""
    if not all((FACTOR_DIR / n).exists() for n in FILES.values()):
        download()
    ff5 = _parse(FACTOR_DIR / FILES["five_factors"])
    mom = _parse(FACTOR_DIR / FILES["momentum"])
    mom.columns = ["Mom"]
    out = ff5.join(mom, how="inner")[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]]
    out["RF"] = daily_rf(out.index, _parse(FACTOR_DIR / FILES["five_factors_monthly"])["RF"])
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="download every file again")
    ap.add_argument("--update-manifest", action="store_true", help="accept files that differ and rewrite the manifest")
    args = ap.parse_args()
    print(json.dumps(download(force=args.force, update_manifest=args.update_manifest), indent=2))
