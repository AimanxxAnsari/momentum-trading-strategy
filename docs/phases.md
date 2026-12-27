# Project phases

[← Back to the README](../README.md)

What each phase set out to do and what it found, task by task. Corrections are recorded where they were made.

### Phase 1: Baseline

The first working version of the pipeline (now in `archive/`).

- Extracted the S&P 500 constituent snapshots from Excel
- Cleaned the data: merged ticker suffixes and removed duplicate dates
- Split into train (2000–2022) and test (2023)
- Ran ARIMA forecasts with SMA/EMA overlays for the top 50 stocks by market cap
- Computed RSI, MACD and ROC indicators
- Built a Black-Litterman portfolio allocation
- Built quarterly rebalancing over 2023

**Phase 1 output:** a Sharpe ratio of 12.91. A review found this came from the bugs fixed in Phase 2, so it has no meaning.

### Phase 2: Correctness fixes

#### Critical: these changed the results

| # | Task | Problem | Fix |
|---|------|---------|-----|
| 2.1 | Fix the Black-Litterman views | `P @ tau * cov_matrix @ P.T` ran `P @ tau` first, which raised an error. The code caught it and silently fell back to the implied returns, so the views were never applied. | Correct formula: `P @ (tau * Sigma) @ P.T`. Also fixed the posterior covariance, which used `tau * inv(Sigma)` instead of `inv(tau * Sigma)`. |
| 2.2 | Fix the weight labels | The covariance matrix was in alphabetical order, but the weights were labelled in ranking order, so each printed weight belonged to a different stock. | Every vector is built from one ordered ticker list and stays labelled by ticker. |
| 2.3 | Fix the return and Sharpe calculations | A 3% annual risk-free rate was added to *daily* returns, the Sharpe ratio never subtracted the risk-free rate, and the market risk premium was used as the risk-aversion coefficient. | Everything is annualised and in excess returns, with δ = MRP / market variance. Sharpe = (return − risk-free) / volatility. |
| 2.4 | Remove look-ahead from stock selection | Stocks were chosen by comparing forecasts with the actual 2023 returns, then tested on 2023. | Selection uses only data up to each rebalance date. |
| 2.5 | Make the backtest walk forward | Weights were fitted and scored on the same quarter, the quarterly return was the mean daily return, Q1 was never scored, and the portfolio value was never reported. | Form on quarter-end *t*, hold buy-and-hold to *t+1*, and chain the values. All four 2023 quarters are scored and plotted. |
| 2.6 | Add a benchmark | There was nothing to compare against. | Equal-weight top 50, cap-weight top 50 and a cap-weight S&P 500 proxy, reporting CAGR, volatility, Sharpe and maximum drawdown. Also added a 2010–2023 backtest (56 rebalances). |

#### Method improvements

| # | Task | Problem | Fix |
|---|------|---------|-----|
| 2.7 | Use a real momentum signal | The ARIMA-accuracy screen favoured flat, defensive stocks, and RSI/MACD were not used in any decision. | Stocks are selected by 12-1 momentum with an RSI < 70 filter. ARIMA now supplies the Black-Litterman views. |
| 2.8 | Improve the ARIMA setup | Fitted to raw prices with a fake quarterly seasonality. TSLA's forecast fell to $4.25. | Fitted to quarterly log returns with no seasonal term. The chosen order is refitted with an intercept so a (0,0,0) model forecasts the stock's mean return, not 0. |
| 2.9 | Remove survivorship bias | The universe was each stock's latest market cap over the whole period, and delisted tickers crashed the loop. | Point-in-time universe from the constituent snapshots. Delisted stocks hold their last price. |

#### Housekeeping

| # | Task | Problem | Fix |
|---|------|---------|-----|
| 2.10 | Make the notebook run from a fresh kernel | Wrong data path and a missing `import re`. | Fixed. Verified with a full top-to-bottom run. |
| 2.11 | Speed up the data cleaning | Loops that grew a DataFrame with `pd.concat` on 6.8M rows, and helper functions that did nothing. | One `dropna` + `drop_duplicates`. Loading and cleaning now take about 10 seconds. |
| 2.12 | Fix wrong labels | Printouts said "2023–2024" when the data ends on 2023-12-29. | All labels match the data. |
| 2.13 | Consolidate the notebooks | Three overlapping notebooks. | Old notebooks moved to `archive/`. `main.ipynb` is the single source. |
| 2.14 | Pin the dependencies | No `requirements.txt`. | Added. |

The notebook also went from 18MB to under 1MB: it now has 5 summary charts instead of 81 per-stock plots.

### Phase 3: Robustness (1 task blocked by data)

| # | Task | Outcome |
|---|------|---------|
| 3.1 | Include dividends (total return) | The dataset's dividend field (`DVD_YLD_IND`) is empty in every row, so total returns cannot be computed. Needs a total-return series (for example Bloomberg `TOT_RETURN_INDEX_GROSS_DVDS`) or dividend history. All results are labelled as price returns. |
| 3.2 | Model transaction costs | Holdings now drift between rebalances, turnover is measured against the drifted weights, and every portfolio pays 10 bps per unit traded. The strategy trades 456% a year against 10% for the S&P proxy; its advantage disappears at about 49 bps. |
| 3.3 | Test parameter sensitivity | Varied the weight cap, number of stocks, RSI filter, τ, covariance method and costs one at a time, and split the period in half. Sharpe ranges from 0.43 to 0.62 (S&P: 0.51); none is significant. Also added information ratios and t-statistics against the S&P proxy. |
| 3.4 | Compare against simpler alternatives | Layer-by-layer comparison: momentum adds +0.01 Sharpe, the optimiser -0.01, ARIMA views +0.04 (with about double the turnover). |
| 3.5 | Shrink the covariance estimate (Ledoit-Wolf) | Now the default. It makes no measurable difference here, because the 20% weight cap already limits how far the optimiser can chase noise. Also found that τ has no effect on the posterior mean, since the He-Litterman Ω is proportional to τ. |
| 3.6 | Fix ticker reuse | Investigated: Bloomberg already gives delisted companies unique codes, so no two companies share a symbol (the only name change in the snapshots is a rename, Boston Properties → BXP). The real issue was duplicate listings disagreeing on price (740 of 421k overlapping dates differ by more than 0.5%). Cleaning now keeps the listing named in each date's snapshot. |

### Phase 4: Extensions

| # | Task | Outcome |
|---|------|---------|
| 4.1 | Run momentum on the full S&P 500 | All ~500 members, point-in-time. Results got worse: strategy Sharpe 0.29, classic top-decile momentum 0.33, against 0.47 for equal-weight S&P 500. Added an equal-weight S&P 500 benchmark. |
| 4.2 | Reduce turnover | Added no-trade bands and partial rebalancing to the backtest engine. Partial rebalancing (50%) halves turnover and lifts the Sharpe to 0.58 (t-statistic 1.23). Bands barely help, because trades are whole-position swaps. |
| 4.3 | Visual report | 12 charts, built on one colour-blind-checked palette with a fixed colour per portfolio, exported to `images/` and shown in the [results](results.md). |
| 3.1 | Dividends (carried over) | Still blocked. The free alternative (Yahoo Finance) has no data for most delisted companies, so it would cover the survivors only and reintroduce survivorship bias. Needs a point-in-time total-return source (CRSP, or Bloomberg `TOT_RETURN_INDEX_GROSS_DVDS`). |

### Phase 5: Signal research

| # | Task | Outcome |
|---|------|---------|
| 5.1 | Test each signal on its own | Eight signals, monthly 2003–2023, full S&P 500 and top 50: rank IC at 1/3/6/12 months with Newey-West t-statistics, three sub-periods, quintile portfolios, Fama-MacBeth regressions. No momentum premium detected (the 12-1 spread's 95% interval is −10.5% to +6.8% a year, too wide to rule one out); the historical-mean IC comes from 2017–2023 and is not significant after controls |
| 5.2 | Grinold alphas into Black-Litterman | alpha = IC × volatility × z-score with point-in-time IC estimates; prior over all 50 stocks; transfer coefficient measured (about 0.71). Backtested 2010–2023 and 2005–2023 |
| 5.3 | Check the data before using it | Prices are split-adjusted; `EPS` is empty; book value has about one quarter of look-ahead, so it is lagged |
| 5.4 | Correct the ARIMA views from median to expected returns | Found in review: e^(4m) − 1 understates the expected return by about σ²/2. Tested as a variant (Sharpe 0.52 → 0.60); `main.ipynb` itself is unchanged |

### Phase 6: Portfolio construction

| # | Task | Outcome |
|---|------|---------|
| 6.1 | Statistical risk model | 5 principal components of 3 years of daily returns plus specific risk, refitted each quarter; explains 63% of variance on average. Gives specific volatility for the alphas and splits active risk into factor and specific parts |
| 6.2 | Benchmark-relative optimiser | Alpha minus risk and trading penalties, tracking-error cap, long-only, 20% cap; starts from the drifted holdings so each trade's cost counts. Turnover 456% → 29–43%, tracking error 0.8–1.6% |
| 6.3 | Check the risk model's forecasts | Bias statistic 1.17–1.57: realised tracking error is higher than forecast |
| 6.4 | Package and tests | `research.py` replaced by the `mts/` package; 20 unit tests on synthetic data; every Phase 5 and 6 table exported to `results/`. The Phase 5 notebook gives the same numbers on the package |

### Phase 7: Momentum variants and risk forecasts

| # | Task | Outcome |
|---|------|---------|
| 7.1 | Residual momentum | 36-month market-model residuals, 12-1 window, scaled by residual volatility. Steadier than 12-1 momentum in the top 50, no premium detected in the S&P 500 |
| 7.2 | Volatility-managed momentum | Momentum factor: drawdown −71.8% → −29.5%, Sharpe −0.06 → 0.30 (t 1.47). No effect in the long-only portfolio |
| 7.3 | Exponentially weighted risk model | Half-lives of 126, 63 and 42 days make the forecasts slightly worse; it was the wrong diagnosis in Phase 6 |
| 7.4 | Diagnose the risk forecasts | Accurate for random portfolios (0.98) and specific risk (0.98); the alpha-aligned model fixes the historical-mean portfolio (1.14 → 1.07); momentum's error (1.23) comes from two extreme quarters |
| 7.5 | Code | `risk.add_alpha_factor`, exponential weights, `signals.residual_momentum`, `signals.vol_scale`, `backtest.bias_statistic`; 29 unit tests in all |

### Phase 8: Attribution and robust inference

| # | Task | Outcome |
|---|------|---------|
| 8.1 | Fama-French data and the real risk-free rate | Daily five factors and momentum, monthly T-bill (CRSP vintage 202609), with a manifest of URLs and checksums. T-bill averaged 0.84% a year; the baseline's Sharpe ratio is 0.625 vs 0.634 for the S&P 500 proxy. With the T-bill also inside the views (a correction check, not a trial): 0.625 |
| 8.2 | Every variant in one place | `mts.strategies` rebuilds all 47 variants from Phases 1–7 and reproduces their reported results |
| 8.3 | Factor attribution | Relative to the S&P 500 proxy: momentum-and-growth tilts for the baseline, mega-cap tilts for the optimised portfolios; factor alpha t-statistics from −1.76 to +1.23 |
| 8.4 | Sharpe-ratio tests | Block bootstrap: no difference significant (lowest p-value 0.36) |
| 8.5 | Multiple-testing corrections | Deflated Sharpe ratio of the best variant 0.71–0.90. Probability of backtest overfitting: 0.43 (Phases 1–5, against the S&P proxy), 0.63 (Phases 6–7, against the top 50) and 0.57 with all 47 pooled. The variants were grouped because they are judged against different benchmarks; the pooled figure lies between the two group figures |
| 8.6 | Code | `mts.factors`, `mts.inference`, `mts.strategies`, `mts.arima`; `main.ipynb` now runs on the package with identical results; universe ordering made deterministic; 37 unit tests in all (50 after the share-class correction and the factor-data check below) |

### Correction: share classes counted twice

This is a correction to the data layer, not a new trial: the trial count stays 47.

**The bug.** `CUR_MKT_CAP` is the whole company's market cap, repeated on every share class. The universe ranked listings by it, so a company with two classes took two of the 50 slots (GOOG and GOOGL, for example) and was counted twice in the cap-weighted benchmarks. Seven pairs were affected: GOOG/GOOGL, FOX/FOXA, NWS/NWSA, TFCF/TFCFA, UA/UAA, DISCA/DISCK and CMCSA/CMCSK. Caps were never used to infer issuers (CTVA and IDXX are within 0.1% on some dates by chance); the pairs were found from exactly equal caps on days both were index members and checked by hand against company names and dates.

**The fix.** `mts/issuers.py` holds an explicit issuer map with a date range per ticker (tickers are reused by different companies over time). On each date `data.universe()` keeps one listing per issuer, the one with the higher median dollar volume (PX_LAST x PX_VOLUME) over the previous 63 trading days, using only data up to that date, with an alphabetical tie-break. The company cap is counted once. The change is in the data layer, so the panel, the benchmarks, the S&P 500 proxy and every strategy inherit it. It changes the top-50 universe on 114 of the 252 monthly dates from 2003 to 2023 (those from mid-2014 on, mostly GOOG/GOOGL). Existing ARIMA forecasts were not refitted (the forecast depends only on a stock's own price history); the 45 (date, ticker) keys the new universe needed were fitted, and the 4,049 older keys were checked to be unchanged. Old results are kept as `results/<name>_pre_a1.csv`; the figures are compared in `results/a1_before_after.csv`.

**Before and after** (2010-2023, from `results/a1_before_after.csv`):

| Figure | Before | After | Change |
|---|---|---|---|
| Baseline CAGR | 12.2% | 12.2% | +0.0 pts |
| Baseline Sharpe (constant 3%) | 0.520 | 0.520 | +0.000 |
| Baseline Sharpe (T-bill) | 0.625 | 0.625 | -0.000 |
| Baseline turnover per year | 453% | 456% | +3 pts |
| S&P 500 proxy CAGR | 11.1% | 10.9% | -0.2 pts |
| S&P 500 proxy Sharpe (T-bill) | 0.640 | 0.634 | -0.006 |
| Cap-weight top 50 CAGR | 11.5% | 11.3% | -0.3 pts |
| Cap-weight top 50 Sharpe (T-bill) | 0.655 | 0.647 | -0.008 |
| 12-1 momentum IC, S&P 500, 3 months | -0.001 | -0.001 | +0.000 |
| Historical-mean IC, top 50, 3 months | 0.056 | 0.054 | -0.002 |
| Momentum factor max drawdown | -71.8% | -71.8% | -0.0 pts |
| Baseline factor alpha vs S&P proxy (a year) | 0.7% | 0.8% | +0.2 pts |
| Baseline momentum loading vs S&P proxy | 0.22 | 0.21 | -0.01 |
| Best of 47: information ratio | 0.338 | 0.395 | +0.057 |
| Best of 47: deflated Sharpe, 47 trials | 0.65 | 0.71 | +0.06 |
| Best of 47: deflated Sharpe, 2.2 effective trials | 0.85 | 0.90 | +0.04 |
| PBO, Phases 1-5 | 0.49 | 0.43 | -0.07 |
| PBO, Phases 6-7 | 0.65 | 0.63 | -0.02 |
| PBO, all 47 pooled | 0.70 | 0.57 | -0.14 |
| In-sample winner, out-of-sample IR (pooled) | 0.07 | 0.11 | +0.04 |

The baseline itself barely moves (the share-class fix mostly removes duplicates from the benchmarks and from names it never picked). The benchmarks move more, so the baseline's gap to the S&P 500 proxy changes: its T-bill Sharpe ratio is now 0.625 against 0.634, and its excess return over the proxy is 1.7% a year (1.6% before). The best of the 47 variants by information ratio is now the max-weight-10% variant, not the corrected-views variant. Turnover of the cap-weighted benchmarks rises (S&P 500 proxy 8% to 10%, top 50 22% to 26% a year). This is a known side effect of the one-listing rule: the kept class is the more liquid one over the previous 63 days, so it can change between rebalances and the portfolio then sells one class and buys the other. `results/a1_class_flips.csv` counts it: 4 flips in 56 rebalances, all Alphabet (GOOG and GOOGL). Flips account for about 2.2 points a year of the S&P 500 proxy's turnover and 4.0 points of the top 50's. This is an additive estimate (two times the issuer's weight at each flip, over the years in the backtest): the observed rises are 1.8 and 4.1 points, the proxy's smaller than its flip figure because other changes to the universe offset part of it. The rule was not changed. The multiple-testing figures move most: the deflated Sharpe ratio of the best variant rises to 0.71-0.90 and the PBO falls to 0.43, 0.63 and 0.57. The qualitative conclusions hold (no deflated Sharpe ratio reaches 0.95; no Sharpe difference is significant; the baseline's alpha against the factors is not significant), but the earlier figures should not be quoted.

### Sensitivity: stocks that stop trading

This is a sensitivity test, not a trial. The backtest keeps a stock that stops trading at its last price, a 0% return. Many such stocks are acquisitions, often at a premium, and some are failures, so the true return is unknown. `scripts/a3_delisting_sensitivity.py` reruns the baseline and two benchmarks, 2010-2023, with the holding marked at -30% and at -100% on the day after its last price (option `stopped_return` of `backtest.simulate`, off by default). Results are in `results/a3_delisting_sensitivity.csv`.

| Portfolio | Stopped holding marked at | CAGR | Sharpe (T-bill) | Holdings whose stop falls in a holding window |
|---|---|---|---|---|
| Baseline | 0% (current default) | 12.2% | 0.625 | 1 |
| Baseline | -30% | 11.8% | 0.604 | 1 |
| Baseline | -100% | 10.6% | 0.543 | 1 |
| Cap-weight S&P 500 | 0% (current default) | 10.9% | 0.634 | 144 |
| Cap-weight S&P 500 | -30% | 10.6% | 0.615 | 144 |
| Cap-weight S&P 500 | -100% | 9.8% | 0.572 | 144 |
| Cap-weight top 50 | 0% (current default) | 11.3% | 0.647 | 1 |
| Cap-weight top 50 | -30% | 11.3% | 0.646 | 1 |
| Cap-weight top 50 | -100% | 11.2% | 0.644 | 1 |

Count of such stocks: 138 index members stopped trading within a quarter in 2010-2023 (`scripts/index_members_stop_trading.py`): index members at a snapshot date that had a price at the snapshot and whose last price in the data is before the last trading day of that quarter. The baseline, rerun on the corrected universe, held 1 of them (RAI, 2017). The last column of the table counts holdings whose stop falls inside a holding window (formation date to the next one), so for the S&P 500 proxy (144) it need not equal the 138 above: the windows run from the quarter-end formation date, not the snapshot date, and a stock can be counted once per portfolio holding period it is held.
