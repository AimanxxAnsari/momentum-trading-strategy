# Results in full

[← Back to the README](../README.md)

Every result of the project, phase by phase, with all charts. 2010–2023 unless stated, walk-forward, after 10 bps costs, price returns. The numbers come from the notebooks and `results/`.

## Phases 1–4: the baseline strategy

2010–2023, walk-forward, after 10 bps costs, price returns. Sharpe ratios in Phases 1–7 subtract a constant 3% risk-free rate; with the actual T-bill rate (Phase 8) every Sharpe ratio is 0.10–0.13 higher and the strategy trails the S&P 500 proxy (0.625 vs 0.634):

| | CAGR | Volatility | Sharpe | Max drawdown | Turnover / yr | t-stat vs S&P | 2023 |
|---|---|---|---|---|---|---|---|
| **Strategy** | **12.2%** | 20.5% | **0.52** | −33.2% | 456% | 0.64 | 13.2% |
| Equal-weight top 50 | 10.0% | 16.8% | 0.48 | −30.8% | 69% | −1.38 | 21.2% |
| Cap-weight top 50 | 11.3% | 17.7% | 0.53 | −29.8% | 26% | 0.41 | 35.2% |
| Cap-weight S&P 500 (index proxy) | 10.9% | 17.5% | 0.51 | −33.6% | 10% | n/a | 24.6% |

The S&P 500 proxy is a cap-weighted portfolio of the point-in-time index members that pays the same costs as the strategy.

### Year by year

The strategy beat the S&P 500 proxy in 8 of 14 years, but its bad years (2010, 2016, 2023) were large.

![Strategy minus S&P 500 by year](../images/yearly_excess.png)

### Risk over time

Drawdowns are similar to the index's, but the strategy's rolling 3-year Sharpe has fallen behind since 2022.

![Drawdowns and rolling Sharpe](../images/drawdown_rolling_sharpe.png)

### Where the return comes from

Each layer was added one at a time. Momentum (+0.01), the optimiser (−0.01) and the ARIMA views (+0.04) each move the Sharpe ratio by 0.04 or less, while turnover rises nearly sevenfold.

![Sharpe and turnover by layer](../images/layers.png)

### How sensitive the result is

Across 13 variants of the settings and costs, the Sharpe ranges from 0.43 to 0.62 (S&P proxy: 0.51). None is statistically significant (best t-statistic 1.48).

![Sharpe across settings](../images/sensitivity.png)

### Transaction costs

The strategy trades a lot, so costs matter: its edge over the S&P 500 proxy disappears at about **49 bps** per trade.

![Excess return by transaction cost](../images/cost_breakeven.png)

### Full S&P 500 universe

Running the same momentum selection on all ~500 members made results **worse**. The strategy's Sharpe fell to 0.29, and classic top-decile momentum got 0.33, against 0.47 for equal-weight S&P 500. Large-cap US momentum was a weak factor in 2010–2023.

![Top-50 vs full S&P 500](../images/universe_comparison.png)

### Reducing turnover

Moving only 50% of the way to the target each quarter halves turnover (456% → 226%) and raises the Sharpe to 0.58 (t-statistic 1.23). No-trade bands barely help, because most trades are whole-position swaps. This was found after testing several variants, so it needs confirming on fresh data.

![Turnover vs Sharpe](../images/turnover_tradeoff.png)

### 2023 test year

Momentum at the end of 2022 pointed towards energy and defensive stocks, while 2023 was led by mega-cap tech: 13.2% for the strategy against 24.6% for the S&P proxy.

![2023 backtest](../images/backtest_2023.png)

---

## Signal research (Phase 5)

[`signal-research.ipynb`](../signal-research.ipynb) tests each signal on its own before building portfolios, then
turns signals into expected returns the standard way and measures how much of the signal reaches the portfolio.
Monthly, 2003–2023, point-in-time S&P 500 (about 500 stocks) and its 50 largest members.

![Rank IC by signal](../images/phase5_ic.png)

* **No premium detected.** In the full S&P 500 no signal has a significant information coefficient (IC) at
  1, 3, 6 or 12 months. 12-1 momentum's top-minus-bottom quintile earned −1.9% a year (t −0.42), with a 95%
  interval of −10.5% to +6.8% (added in revision round 1, post-registration; see the section below); it crashed
  in the 2009 rebound and never recovered. An interval this wide cannot rule out a normal-sized premium.
* **The historical-mean signal is the 2017–2023 growth rally.** It is the only significant signal in the top 50
  (3-month IC 0.054, t 2.5), but its IC is 0.001 in 2003–2009, 0.034 in 2010–2016 and 0.130 in 2017–2023, and
  it falls to t 1.18 once momentum, size, volatility, value and reversal are controlled for (Fama-MacBeth). It
  is correlated −0.34 with book−to−price (mean monthly rank correlation): it picks growth stocks.

![Quintile spreads](../images/phase5_quintile_spreads.png)

* **Grinold alphas** (alpha = IC × volatility × z-score, IC estimated only from past data) make the portfolio
  follow its signal: the transfer coefficient rises from about 0.16 to 0.71, and it holds 12–23 names instead
  of 7. With no alpha, the optimiser returns the market portfolio, as it should.
* **But the signals are weak and max-Sharpe overtrades them.** A momentum alpha with a standard deviation of
  0.8% a year still produces 340% turnover and a Sharpe of 0.41. The historical-mean alpha reaches 0.54 but
  with a −50.3% drawdown in 2021-22, holding Tesla and Mastercard at the 20% cap.
* **Since 2005, nothing beats cap-weighting** (Sharpe 0.32 for both benchmarks, including 2008-09).
* **A bug in the ARIMA views:** they were median, not expected, returns, which penalised volatile stocks.
  Correcting them raises the baseline's Sharpe from 0.52 to 0.60 (t 1.34, not significant).

![Alpha portfolios: Sharpe vs turnover](../images/phase5_alpha_backtest.png)

---

## Portfolio construction (Phase 6)

[`portfolio-construction.ipynb`](../portfolio-construction.ipynb) replaces max-Sharpe with the standard
active-management setup: a **statistical risk model** (5 principal components of daily returns plus each
stock's specific risk) and a **benchmark-relative optimiser** that maximises alpha minus a penalty on
tracking error against the cap-weighted top 50 and the cost of each trade:

$$\max_w \; h\,\alpha^\top(w-b) - h\,\lambda\,(w-b)^\top\Sigma(w-b) - \kappa\,c\,\lVert w - w_{\text{current}}\rVert_1$$

long-only, at most 20% per stock, tracking error at most 4%. Alphas are Phase 5's Grinold alphas, now
scaled by specific volatility. Main settings: $\lambda = 10$ (from Grinold's TE ≈ IC√N/λ, about 2% here)
and $\kappa = 1$ (trades charged at their real cost).

2010–2023, after 10 bps costs; active statistics against the cap-weighted top 50:

| | Sharpe | Turnover / yr | Active return | Tracking error | IR (t) | Max drawdown |
|---|---|---|---|---|---|---|
| Active: historical mean | 0.54 | 33% | +0.3% | 1.6% | 0.21 (0.78) | −31.2% |
| Active: momentum 12-1 | 0.53 | 29% | +0.1% | 0.8% | 0.13 (0.50) | −29.4% |
| Active: composite | 0.53 | 43% | +0.3% | 1.4% | 0.21 (0.78) | −30.1% |
| Phase 5 max-Sharpe: historical mean | 0.54 | 145% | +2.7% | 9.5% | 0.29 (1.08) | −50.3% |
| Phase 5 max-Sharpe: momentum 12-1 | 0.41 | 340% | −1.1% | 7.5% | −0.15 (−0.56) | −32.2% |
| Cap-weight top 50 | 0.53 | 26% | n/a | n/a | n/a | −29.8% |

![Value relative to the cap-weighted top 50](../images/phase6_relative_value.png)

* **The construction problem is solved.** About the same Sharpe ratio as the benchmark for under a third of the max-Sharpe portfolios' turnover
  (29–43% against 145–340%; the benchmark itself turns over 26% from index changes), tracking error of 0.8–1.6% instead of
  7.5–9.5%, and drawdowns within 1.4 points of the benchmark's (−29.8%). The portfolios hold 44–48 names, and 85–89% of their active risk is stock-specific.
* **Which exposes how little the alphas are worth:** +0.1% to +0.3% a year, none significant, and +0.1%,
  −0.1% and +0.2% over 2005–2023.
* **The optimised portfolios were riskier than forecast.** Realised tracking error divided by the forecast (the bias
  statistic) is 1.14 for the historical mean, inside the range expected from an accurate model
  (0.81–1.19), and 1.28 and 1.21 for the other two, slightly above it. Phase 7 finds why: not the risk model itself, which is
  accurate for random portfolios, but misalignment between the alpha and the risk model.
* **Sensitivity** (every setting reported): more active risk adds a little return for the historical mean
  (+1.4% at 4.0% tracking error, t 1.31) and none for momentum; a higher trading penalty cuts turnover to
  15–18% at no cost in return.

![Sensitivity to risk aversion and trading penalty](../images/phase6_sensitivity.png)

---

## Momentum variants and risk forecasts (Phase 7)

[`momentum-variants-and-risk.ipynb`](../momentum-variants-and-risk.ipynb) tests the two standard improvements to
momentum and diagnoses Phase 6's low risk forecasts.

**Volatility-managed momentum** (Barroso & Santa-Clara 2015, their settings: 12% target, 6-month window, at
most 2×) on the S&P 500 top-minus-bottom momentum quintile, 245 months, before costs:

| | Return / yr | Sharpe (t) | Max drawdown | Worst month | Skewness |
|---|---|---|---|---|---|
| 12-1 momentum, raw | −1.1% | −0.06 (−0.25) | −71.8% | −33.6% | −0.89 |
| 12-1 momentum, volatility-managed | +3.9% | 0.30 (1.47) | −29.5% | −11.3% | +0.43 |
| Residual momentum, raw | +1.1% | 0.09 (0.42) | −33.2% | −13.7% | −0.23 |
| Residual momentum, volatility-managed | +2.4% | 0.18 (0.87) | −35.4% | −12.8% | +0.16 |

![Volatility-managed momentum](../images/phase7_vol_managed_momentum.png)

* **Volatility management removes the momentum crash** (−71.8% → −29.5% drawdown, worst month −33.6% → −11.3%),
  reproducing the paper; the higher return is not significant (t 1.47).
* **Residual momentum** (Blitz, Huij & Martens 2011; market factor only) is steadier than 12-1 momentum in the
  top 50 (3-month IC positive in all three sub-periods; quintile spread +4.7% a year, t 1.67) but has no premium
  detected in the full S&P 500 and adds nothing once 12-1 momentum is controlled for.
* **Neither helps the long-only top-50 portfolio:** through the Phase 6 optimiser they earn +0.0% and +0.1% a year
  against the cap-weighted top 50. There is no momentum information there to scale.
* **The risk model was accurate all along.** Exponential weighting, Phase 6's suggested fix, makes the
  forecasts slightly worse. The model's bias statistic is 0.98 for 11,200 random active portfolios and 0.98
  for specific risk; only optimised portfolios were under-forecast, because the optimiser bets along the alpha,
  which the model had no factor for. Adding the alpha as a factor (Lee & Stefek 2008) brings the
  historical-mean portfolio from 1.14 to 1.07, within the range of an accurate model. Momentum stays at 1.23,
  driven by two extreme quarters (Q3 2020, +4.2 standard deviations; Q3 2015, −2.8); without the two largest it is 1.04.

![Bias statistics](../images/phase7_bias.png)

---

## Attribution and robust inference (Phase 8)

[`attribution-and-inference.ipynb`](../attribution-and-inference.ipynb) rebuilds all 47 variants tested in Phases
1–7 (`mts.strategies`) over 2010–2023 and applies four checks. Factor returns and the 1-month T-bill come
from [Kenneth French's data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
(CRSP vintage 202609; URLs and checksums in `factors/manifest.json`).

| | Sharpe (T-bill) | vs S&P 500 proxy (bootstrap p) | Factor alpha vs S&P 500 proxy (t) | Momentum loading | CMA loading |
|---|---|---|---|---|---|
| Baseline | 0.625 | −0.008 (0.95) | +0.84% (0.37) | +0.21 | −0.27 |
| Best variant by Sharpe and by IR (max weight 10%) | 0.735 | +0.101 (0.36) | +2.11% (1.23) | +0.20 | −0.16 |
| ARIMA views corrected | 0.705 | +0.072 (0.61) | +2.61% (1.11) | +0.23 | −0.35 |
| Phase 6 active, historical mean | 0.655 | +0.022 (0.71) | +0.32% (0.40) | +0.04 | −0.13 |
| Cap-weight S&P 500 proxy | 0.634 | n/a | n/a | n/a | n/a |

![Factor tilts relative to the S&P 500 proxy](../images/phase8_factor_tilts.png)

* **Real risk-free rate.** The T-bill averaged 0.84% a year, not 3%. Every Sharpe ratio rises by 0.10–0.13,
  and the baseline now trails the S&P 500 proxy (0.625 vs 0.634). Using the T-bill inside the baseline's
  Black-Litterman views too barely changes it (Sharpe 0.625).
* **Attribution.** Relative to the S&P 500 proxy, the baseline is long momentum (+0.21, t 10.0) and tilted
  against conservative-investment and value stocks (CMA −0.27, HML −0.12): what is left is +0.84% a year
  (t 0.37). The Phase 6 portfolio has the cap-weighted top 50's mega-cap tilts. Across all 47 variants, factor
  alpha t-statistics range from −1.76 to +1.23.
* **Sharpe differences** (block bootstrap): none has a p-value below 0.36.
* **Multiple testing.** The best of 47 information ratios (0.395, now the max-weight-10% variant) beats what luck alone would give (0.249 for
  47 independent tries) but its deflated Sharpe ratio is 0.71, or 0.85–0.90 allowing for how correlated the
  variants are (2.2–4 effective trials); 0.95 is the usual bar.
* **Overfitting.** The probability of backtest overfitting (PBO) is reported three ways: 0.43 for Phases 1–5
  (judged against the S&P 500 proxy), 0.63 for Phases 6–7 (judged against the cap-weighted top 50) and 0.57
  with all 47 variants pooled against the S&P proxy. The variants were grouped because they are judged against different
  benchmarks, so a PBO across both groups mixes two different questions; the pooled figure lies between the two
  group figures here, and the highest is the Phases 6–7 group. The in-sample winner's IR falls from 0.50–0.53 to 0.06–0.17 out of sample.

![Do the trials that did best in 2010–2016 also do best in 2017–2023?](../images/phase8_overfitting.png)

---

## Revision round 1 (post-registration)

Added after the v1.1.0 tag. No earlier result changes. Code: `scripts/revision_power.py` and
`scripts/revision_momentum_factor.py`; tables: `results/revision_power.csv` and `results/revision_momentum_factor.csv`.

* **Power against the index.** The baseline's active return over the S&P 500 proxy is 1.7% a year with a 95%
  interval of −3.6% to +7.0%. At 80% power the smallest outperformance the test could detect is 6.7% a year with a
  one-sided 5% test and 7.6% with a two-sided one. So the backtest could not have detected a realistic edge. The t
  statistic is the plain one from daily active returns, without an autocorrelation correction.
* **Power for the quintile spread (a different quantity).** The 12-1 spread in the S&P 500 averaged −1.9% a year
  with a 95% interval of −10.5% to +6.8%; the smallest detectable spread is 11.0% a year one-sided and 12.3%
  two-sided. This is "no premium detected", not "no premium": an interval this wide cannot rule out a
  normal-sized premium.
* **Outside comparison.** The standard US momentum factor over 2003 to 2023 earned 0.13% a year (t 0.04) from this
  repo's pinned daily factor file compounded to months (`results/revision_momentum_factor.csv`, equal to the
  companion repo's row for the same file). The companion cross-sectional-anomalies repo's monthly file gives
  −0.28% a year (t −0.08) (`results/revision_costs_us_momentum.csv` there). Both are close to zero, and the figure
  depends on the source file.

## Correction: share classes counted twice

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

---

## Sensitivity: stocks that stop trading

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

## Limitations that matter for these results

* **Stopped stocks keep their last price.** A holding whose price series ends stays at its last price, a 0% return. Across 2010-2023, 138 index members stopped trading within a quarter (definition above); the baseline held 1 of them (RAI, 2017). Many are acquisitions, often at a premium, and some are failures, so 0% is neither a floor nor a ceiling. The sensitivity table above shows that writing stopped holdings off completely (-100%) costs the cap-weighted S&P 500 proxy 1.2 percentage points of CAGR (144 stopped holdings) and the baseline 1.6 (one stopped holding, held at a large weight), and the cap-weighted top 50 0.1. The baseline's Sharpe ratio falls to 0.543 and the proxy's to 0.572, so the baseline stays behind the proxy in both cases.
* **Price returns only**, no dividends; no sector data; linear transaction costs.
