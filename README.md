# Momentum Trading Strategy

**Does a forecast-driven Black–Litterman overlay add value to large-cap momentum?**
A quantitative research project on the point-in-time S&P 500, 2003–2023: a momentum strategy with ARIMA views
and Black–Litterman weights, taken from a first backtest to a full research pipeline with signal research,
risk modelling, benchmark-relative portfolio construction, factor attribution and multiple-testing corrections.

![Python 3.11](https://img.shields.io/badge/python-3.11-2a78d6)
![Unit tests: 66](https://img.shields.io/badge/unit%20tests-66%20passing-1baf7a)
[![Research note (PDF)](https://img.shields.io/badge/research%20note-PDF-eb6834)](note/research-note.pdf)

> **Research note:** [`note/research-note.pdf`](note/research-note.pdf), 4 pages: question, method, results and limitations.

---

## The answer

The strategy holds the 25 strongest 12-1 month momentum stocks among the 50 largest S&P 500 members, turns ARIMA
return forecasts into Black–Litterman views and rebalances a max-Sharpe portfolio every quarter after costs.
Over 2010–2023 it returned **12.2% a year against 10.9%** for an S&P 500 proxy, both as price returns
without dividends.

**That gap is not statistically distinguishable from zero.** With the actual T-bill rate its Sharpe ratio is **0.625 against the
index's 0.634**. Relative to the index it is a momentum-and-growth factor tilt with no significant alpha detected. The test
could only have found an edge of about 6.7% a year or more, so skill is neither shown nor ruled out. Across
all **47 variants** tested, the best one fails the deflated Sharpe ratio test for having been picked among many,
and the variants that looked best in one period did not stay best in the next.

![Growth of $1, 2010–2023](images/equity_curve.png)

## Key findings

| Finding | Evidence |
|---|---|
| **No premium detected** for momentum in the S&P 500, 2003–2023 | 12-1 momentum's 3-month rank IC is −0.001 (t −0.06); its top-minus-bottom quintile earned −1.9% a year, with a 95% interval of −10.5% to +6.8%. An interval this wide cannot rule out a normal-sized premium (see the next section) |
| **The one predictive signal worked in one sub-period** | Each stock's historical mean return predicts the top 50 only in 2017–2023: IC 0.001, 0.034 and 0.130 in 2003–09, 2010–16 and 2017–23 |
| **Max-Sharpe overreacts to weak signals** | The baseline trades 456% a year; a benchmark-relative optimiser with risk and cost penalties trades 33% for a Sharpe ratio of 0.54 (baseline 0.52) |
| **Volatility management reduced momentum's crashes in this sample** | Momentum factor: maximum drawdown −71.8% → −29.5%, worst month −33.6% → −11.3% |
| **No significant alpha detected beyond factor exposure** | Relative to the index: momentum loading +0.21 (t 10.0); factor alpha +0.84% a year (t 0.37), too noisy to show or rule out skill |
| **Nothing survives multiple testing** | Best of 47 variants: deflated Sharpe ratio 0.71–0.90 (the usual bar is 0.95); in-sample winners fall to an IR of 0.06–0.17 out of sample |
| **Probability of backtest overfitting (PBO)** | 0.43 for Phases 1–5 (against the S&P proxy), 0.63 for Phases 6–7 (against the top 50) and 0.57 with all 47 pooled. The variants are grouped because they are judged against different benchmarks; the pooled figure lies between the two group figures |

![No signal has a reliable premium in the S&P 500](images/phase5_ic.png)

![Do the variants that did best in 2010–2016 also do best in 2017–2023?](images/phase8_overfitting.png)

## Added in revision round 1 (post-registration)

These checks came after the v1.1.0 tag and change no earlier result. The code is
[`scripts/revision_power.py`](scripts/revision_power.py) and
[`scripts/revision_momentum_factor.py`](scripts/revision_momentum_factor.py); the numbers are in
[`results/revision_power.csv`](results/revision_power.csv) and
[`results/revision_momentum_factor.csv`](results/revision_momentum_factor.csv).

* **The backtest could not have detected a realistic edge.** The strategy's measured active return over the S&P 500
  proxy (the mean of daily return differences, so not the 1.3-point gap in yearly growth rates above) is 1.7% a year, with a 95% interval of −3.6% to +7.0%. The smallest outperformance the test could reliably
  find (80% power) is 6.7% a year with a one-sided 5% test and 7.6% with a two-sided one. The t statistic is the
  plain one from daily active returns, without an autocorrelation correction.
* **No premium detected, which is not the same as no premium.** The 12-1 quintile spread averaged −1.9% a year,
  with a 95% interval of −10.5% to +6.8%. An interval this wide cannot rule out a normal-sized premium. These are
  quintile-spread figures, a different quantity from the outperformance over the index above.
* **The standard US momentum factor over 2003 to 2023 is also close to zero.** From this repo's pinned daily factor
  file, compounded to months, it earned 0.13% a year (t 0.04). The monthly file in the companion
  cross-sectional-anomalies repo gives −0.28% a year (t −0.08). Both are close to zero, and the figure depends on the
  source file.

## What the project covers

| Area | Methods |
|---|---|
| **Data integrity** | Point-in-time universe from 168 dated constituent files covering 97 quarters (no survivorship bias); duplicate listings resolved; look-ahead checks (book value lagged 3 months); walk-forward backtest with drifting holdings and transaction costs |
| **Signal research** | Rank information coefficients with Newey–West t-statistics, sub-periods, quintile portfolios, Fama–MacBeth regressions; 12-1, 6-1, 52-week-high, residual and volatility-managed momentum |
| **Expected returns** | Black–Litterman with He–Litterman uncertainty; ARIMA views; Grinold alphas (IC × volatility × score) with point-in-time IC estimates |
| **Risk** | Ledoit–Wolf shrinkage; statistical factor risk model; forecast-vs-realised risk tests (bias statistic); alpha-aligned risk model |
| **Portfolio construction** | Max-Sharpe vs benchmark-relative mean-variance with tracking-error and turnover penalties; transfer coefficient |
| **Evaluation** | Fama–French five factors plus momentum; real T-bill rates; block-bootstrap Sharpe-ratio tests; deflated Sharpe ratio; probability of backtest overfitting |

## Built to be checked

* **A tested package.** All logic lives in [`mts/`](mts/), with 66 unit tests on synthetic data (Black–Litterman
  identities, optimiser constraints, risk model, inference) that run without the proprietary data.
* **Every number is traceable.** The tables behind the README, the docs and the research note are in
  [`results/`](results/); the note is generated from them by [`note/build_note.py`](note/build_note.py).
* **Each step reproduces the last.** New work starts by reproducing earlier results exactly, and corrections
  are recorded where they were found (for example, Phase 7 overturned Phase 6's diagnosis of the risk forecasts).
* **External data is pinned.** The Fama–French factors are recorded with their URLs, checksums and CRSP vintage
  in [`factors/manifest.json`](factors/manifest.json).

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests/          # 66 unit tests, no data needed
```

The backtests need Bloomberg price data that is not redistributable; the expected files and the full run order
are in [project structure and setup](docs/project-structure.md).

## Documentation

| | |
|---|---|
| [Research note (PDF)](note/research-note.pdf) | The 4-page summary |
| [Results in full](docs/results.md) | Every result and chart, phase by phase |
| [Methodology](docs/methodology.md) | How the baseline pipeline works, step by step |
| [Project phases](docs/phases.md) | What each phase did and found, task by task, including corrections |
| [Project structure and setup](docs/project-structure.md) | Files, data, and how to run everything |
| [Next steps](docs/next-steps.md) | Ideas, and which have been done |

## Licence

The code is released under the MIT licence ([LICENSE](LICENSE)). The Bloomberg data is not included and is not redistributable. The Fama-French data remains under its providers' terms.
