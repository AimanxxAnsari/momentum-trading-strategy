# Status

**Phase:** revision round 1 (post-registration) on branch `revision-1`. Not merged. The v1.1.0 results are
unchanged: nothing in this round alters a strategy result, a notebook, the `mts/` code or an earlier results file.

## Done

* Corrections (Workstream A) are finished and merged: issue #1 (dual share classes counted twice) was fixed by
  PR #2, which is merged. The corrected and frozen state is tagged `v1.1.0`.
* Revision round 1 so far, all added after v1.1.0:
  * `scripts/revision_power.py` and `results/revision_power.csv`: the 95% interval and the smallest detectable size
    for the 12-1 quintile spread, and the smallest detectable outperformance over the index (6.7% a year one-sided,
    7.6% two-sided, at 80% power, against a measured active return of 1.7% a year).
  * `scripts/revision_momentum_factor.py` and `results/revision_momentum_factor.csv`: the standard US momentum
    factor over 2003 to 2023 from this repo's pinned daily file (0.13% a year, t 0.04).
  * Wording: "no momentum premium" is now "no premium detected", with the interval beside it. "Factor exposure, not skill" is now
    "no significant alpha detected", because the test has too little power to rule skill out.
* Every number in the README, docs and the note traces to `results/*.csv`, apart from the monthly-file momentum
  figure (-0.28% a year, t -0.08), which is cited from the companion cross-sectional-anomalies repo.

## Next

1. The owner's review of the `revision-1` pull request. An AI review agent has checked the claims, and its
   findings are fixed or listed in the pull request.
2. Merge only after that. Not merged, not tagged.

## Resume

```bash
cd ~/Documents/codes/momentum-trading-strategy
git checkout revision-1
.venv/bin/python -m pytest tests/
PYTHONPATH=. .venv/bin/python scripts/revision_power.py
PYTHONPATH=. .venv/bin/python scripts/revision_momentum_factor.py
PYTHONPATH=. .venv/bin/python scripts/check_doc_numbers.py README.md docs/results.md
python note/build_note.py          # rebuilds note/research-note.tex and .pdf (needs pdflatex)
```
