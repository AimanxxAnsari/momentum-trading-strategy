# Status

**Phase:** corrections (Workstream A), frozen. No new signals, strategies or parameters.

## Done (branch `part1-corrections`, not pushed)

* A1: dual share classes counted once, via an explicit issuer map with date ranges
  (`mts/issuers.py`), keeping the listing with the higher 63-day median dollar volume. Every cache,
  notebook, result, chart and the note rebuilt. Before/after table: `results/a1_before_after.csv`.
  Recorded as a correction, not a new trial (still 47 variants).
* A2: all three PBO figures reported, with the grouping explained.
* A3: stopped stocks limitation stated; sensitivity at -30% and -100% in
  `results/a3_delisting_sensitivity.csv`. 138 index members stopped within a quarter in 2010-2023
  (not the 147 first quoted).
* A4: wording of the 168 dated constituent files fixed; MIT licence; CI on Python 3.11 (the pinned
  numpy 1.24.3 does not install on 3.12).
* Every number in README, docs and the note traces to `results/*.csv`.

## Next

1. Second review (running), then fix or list its findings.
2. Push the branch, open a GitHub issue for the share-class bug and a PR that closes it (approved).
3. Propose a version tag after the PR is reviewed; do not tag without approval.

## Resume

```bash
cd ~/Documents/codes/momentum-trading-strategy
git checkout part1-corrections
.venv/bin/python -m pytest tests/
```
