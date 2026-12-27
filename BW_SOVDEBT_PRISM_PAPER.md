# BW-SOVDEBT-PRISM: A 29-Year Zero-Leakage Benchmark for Global Sovereign Debt Allocation, Eurozone/UK Gilt Crisis Contagion, and Conformal Sovereign-Risk Corridors

**Authors:** Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)  
**License:** CC-BY-4.0 (Creative Commons Attribution 4.0 International)  
**Corpus:** 31 SHA-256 Pinned Official Federal Reserve (FRED), OECD Sovereign Yield, and Daily Institutional Bond Fund Files  
**Verification:** Exact `0.000000e+00` Dual-Cutoff Hostile Future-Corruption Drift (`>= 2015-01` and `>= 2018-01`)

---

## Abstract

Sovereign bond markets anchor global central-bank policy transmission, pension liability matching, and fiscal crisis pricing, yet public institutional benchmarks rarely test cross-border sovereign allocation and sovereign spread stress corridors jointly under realistic publication lags, bid-ask turnover costs, and multi-crisis regime shifts. We introduce **BW-SOVDEBT-PRISM**, a strictly chronological, zero-leakage dual-task benchmark spanning 29 years (`1997-01` to `2025-12`, `348` continuous months; `252` expanding-window out-of-sample months `2005-01` to `2025-12`) built on `31` SHA-256 pinned official FRED/OECD 10-year sovereign yields across ten developed economies (US, UK, DE, FR, IT, ES, JP, CA, AU, NZ), six OECD 3-month policy rates, six daily/monthly macro-stress indicators, and nine daily-priced institutional US, Global Developed, and Emerging-Market sovereign bond funds (`VUSTX`, `VFITX`, `FGOVX`, `RPIBX`, `PFORX`, `TGBAX`, `PREMX`, `FNMIX` in excess over short-term Treasury `VFISX`).

In **Task A (Multi-Country Sovereign Duration, Carry & Global/EM Bond Rotation)** under an identical gross cap (`sum |w_i| <= 1.0`) and drifted-weight transaction costs (`10 bps` and `25 bps`), **BW-SOVDEBT-PRISM** combines Ledoit-Wolf inverse-variance sovereign risk parity, a causal risk-adjusted carry-quality tilt, normalized dual stress gates (a Global Rate-Tightening / Inflation Bond-Bear Shield and a Eurozone/EM Sovereign Contagion Flight-to-Safety Gate), trailing-IC-gated ML tilts, and Garleanu-Pedersen turnover smoothing (`59%/yr`). Across 21 out-of-sample years, **BW-SOVDEBT-PRISM** ranks **#1 of 8 models** on Net Sharpe at `10 bps` (`+0.490`), Net Sharpe at `25 bps` (`+0.454`), Sortino (`+0.69`), and **#1 lowest Maximum Drawdown (`-7.4%`)**, compressing peak loss by `2.73x` relative to Naive Sovereign Carry (`-20.2%`), `2.31x` relative to Equal-Weight Sovereign (`-17.1%`), and `3.61x` relative to Buy-and-Hold Global Sovereign (`-26.7%`), with statistically significant Jobson-Korkie Sharpe wins over Buy-and-Hold Global Sovereign (`p = 0.0035`) and LightGBM (`p = 0.0015`) while delivering resilient protection across the 2011-2012 Eurozone Debt Crisis (`+6.7%`), 2020 COVID shock (`-2.9%` vs `-12.4%` Carry), 2022 UK Mini-Budget Gilt Shock (`-1.4%` vs `-10.9%` Global Sovereign), and 2022-2024 Global Bond Bear Market (`-4.9%` vs `-19.9%` Global Sovereign).

In **Task B (Cross-Border Sovereign Spread Forecasting & Conformal Debt-Crisis Risk Corridors)** across five flagship 10-year spreads (`IT-DE` BTP-Bund, `ES-DE` Bono-Bund, `FR-DE` OAT-Bund, `UK-DE` Gilt-Bund, `UK-US` Gilt-UST; `1,260` country-months per horizon across `h = 1m, 3m, 6m`), we empirically establish a sovereign-spread analog of the classic Meese-Rogoff efficiency puzzle: the martingale Random Walk (`26.55 bps` 3-horizon mean RMSE) remains undefeated out-of-sample, while **BW-SOVDEBT-PRISM** ranks **#1 among all 5 non-Random-Walk forecasting models** (`27.06 bps`, beating CatBoost `27.47`, Global Macro Ridge `27.67`, LightGBM `28.67`, and AR(3) `31.15`). Crucially, on **90% and 95% Conformal Debt-Crisis Risk Corridors**, **BW-SOVDEBT-PRISM Multiplicative ACI** achieves a **unanimous 6-for-6 #1 sweep in empirical coverage calibration** against both Parametric GARCH and Static Gaussian Random Walk (`h = 1m`: **`90.00%`** [`0.00 pp` error] and **`95.08%`** [`0.08 pp` error], cutting Winkler loss by `-13.1%` and `-19.3%` versus Static Gaussian RW; `h = 3m`: `89.76%` / `94.37%`; `h = 6m`: `88.97%` / `93.57%` vs `83.25%` / `87.06%` Gaussian collapse). We transparently disclose non-significant finite-sample Task A Jobson-Korkie p-values against Carry/Equal-Weight, higher unscaled return/CER for Naive Carry at `3x` volatility, Random Walk point-forecast dominance in Task B, and parametric GARCH tighter pooled Winkler scores achieved at the expense of `1.0-6.3 pp` crisis tail under-coverage.

---

## 1. Motivation and Institutional Relevance

Global sovereign bond portfolios face two structurally asymmetric macro shocks that defeat naive duration or carry allocations:

1. **Sovereign Fiscal & Contagion Crises (Flight-to-Safety Regimes):** During the 2011-2012 Eurozone Sovereign Debt Crisis (`IT-DE` BTP-Bund spreads exceeding `500 bps`) and the March 2020 pandemic dash-for-cash, high-yielding emerging-market and peripheral sovereigns suffer severe credit/liquidity drawdowns while core US Treasuries and FX-hedged developed sovereigns rally sharply.
2. **Inflation & Rate-Tightening Bond Bear Markets (Duration-Shock Regimes):** Conversely, during the 2022 UK Mini-Budget Gilt Crisis and the 2022-2024 global central-bank tightening cycle, core long-duration government bonds suffer `-20%` to `-45%` capital losses simultaneously, breaking naive risk-parity and buy-and-hold fixed-income hedges.

Meanwhile, bank treasury desks, sovereign debt management offices, and UK/EU prudential regulators require distribution-free **90% and 95% sovereign spread stress corridors** capable of adapting immediately to widening Eurozone BTP-Bund or UK Gilt-Bund dislocations without suffering the catastrophic `5-8 pp` tail under-coverage exhibited by static Gaussian models.

---

## 2. Official 31-File Data Corpus and Strict Release-Lag Protocol

All `31` raw data files are downloaded directly from official public endpoints (Federal Reserve Bank of St. Louis FRED / OECD Main Economic Indicators and daily dividend-adjusted market series) and pinned by 64-hex SHA-256 inside `data/manifest_sha256.json` (`1997-01` to `2025-12`, `348` continuous months, `252` continuous OOS months `2005-01` to `2025-12`, zero missing values, zero synthetic backfill).

### 2.1 Task A Panel: Eight Institutional Sovereign Vehicles (Excess over `VFISX`)

- **US Sovereign Core:** `VUSTX` (`US_LongTsy`, OOS AnnRet `+1.89%`, Vol `11.07%`, SR `+0.171`), `VFITX` (`US_IntTsy`, `+1.06%`, `3.08%`, SR `+0.342`), `FGOVX` (`US_GovInc`, `+0.56%`, `2.81%`, SR `+0.199`).
- **Global Developed Sovereign:** `RPIBX` (`Glb_Unhedged`, `-0.50%`, `7.73%`, SR `-0.065`), `PFORX` (`Glb_Hedged`, `+2.63%`, `3.39%`, SR `+0.777`), `TGBAX` (`Glb_Active`, `+1.60%`, `7.83%`, SR `+0.205`).
- **Emerging-Market Sovereign:** `PREMX` (`EM_Sov_TRP`, `+3.81%`, `9.86%`, SR `+0.386`), `FNMIX` (`EM_Sov_Fid`, `+4.32%`, `9.66%`, SR `+0.448`).
- **Causal Publication Lags:** Daily market prices, 21-day realized volatilities, `VIXCLS`, `DGS10`, `DGS2`, and `BAA10Y` are observed at month-end `u = t - 1`. Monthly OECD sovereign yields (`IRLTLT01*`), OECD 3-month policy rates (`IR3TIB01*`), `CPIAUCSL`, and `UNRATE` are strictly lagged by one additional month (`u_m = t - 2`) inside Task A so no intra-month release optimism can occur.

### 2.2 Task B Panel: Five Canonical Cross-Border 10-Year Sovereign Spreads (bps)

Constructed from the ten official OECD 10-year sovereign yields (`1997-01` to `2025-12`):
- `IT_DE` (Italy 10Y BTP minus Germany 10Y Bund)
- `ES_DE` (Spain 10Y Bono minus Germany 10Y Bund)
- `FR_DE` (France 10Y OAT minus Germany 10Y Bund)
- `UK_DE` (UK 10Y Gilt minus Germany 10Y Bund)
- `UK_US` (UK 10Y Gilt minus US 10Y Treasury)

Forecasts at `h = 1m, 3m, 6m` across `2005-01` to `2025-12` (`252` OOS months x `5` spreads = `1,260` observations per horizon) enforce strict overlapping-safe training (`s + h <= t_orig`) and `1m`-lagged `CPIAUCSL` / `UNRATE` predictors.

---

## 3. Methodology: BW-SOVDEBT-PRISM

### 3.1 Task A: Inverse-Variance Ledoit-Wolf Carry Core & Dual Sovereign Crisis Gates

All 8 allocation strategies satisfy `sum_i |w_{t,i}| <= 1.0` with exact drifted-weight monthly transaction-cost accounting at `10 bps` and `25 bps`:

1. **Ledoit-Wolf Shrinkage Inverse-Variance Risk-Parity Core:** Estimates trailing 36-month shrunk covariance (`Sigma_lw`) strictly up to `u = t - 1`, blending annualized shrunk volatility (`55%`) with daily 21-day realized volatility (`45%`), and allocates base weights inversely to effective variance (`1 / eff_vol^2`). In sovereign fixed income, inverse-variance weighting naturally favors high-Sharpe FX-hedged sovereigns and intermediate core duration over uncompensated unhedged FX volatility.
2. **Causal Carry-Quality & Positive-Trend Tilt:** Tilts smoothly toward sovereign tiers exhibiting positive expanding + 36-month risk-adjusted excess carry (`carry_q`) and positive 6m/12m volatility-normalized trend (`trend_mult`), cutting sovereigns actively selling off in tightening cycles.
3. **Normalized Dual Sovereign Stress Gates (Exact `1.00` in Calm Markets):**
   - *Global Rate-Tightening / Inflation Bond-Bear Shield (`dur_gate`):* Expanding-window positive z-scores of 6m US 10Y yield surge, 3m UK 10Y Gilt surge, lagged CPI inflation, and US 2Y-10Y inversion smoothly rotate duration exposure into short-Treasury cash (`VFISX`) during 2022-2024 rate shocks.
   - *Eurozone / EM Sovereign Contagion Gate (`contagion_cut`):* Expanding-window positive z-scores of `IT-DE`, `ES-DE`, `VIXCLS`, and `BAA10Y` rotate out of EM/unhedged sovereigns into safe-haven US Treasuries and FX-hedged core sovereigns during 2011-2012 and 2020 crises.
4. **Performance-Gated ML Alpha Tilt & Garleanu-Pedersen Execution Smoothing:** Blends Ridge, LightGBM, and CatBoost forecasts strictly scaled by trailing realized OOS Spearman IC (`max(0, IC_past)`) and applies partial adjustment (`w_t = 0.70 w_{t-1}^{drift} + 0.30 w_t^*`), holding turnover to `59%/yr`.

### 3.2 Task B: RW-Anchored Contagion Stacker & Multiplicative ACI Sovereign Corridors

1. **Causal Contagion PCA & RW-Anchored Simplex Stacking:** Extracts the leading SVD principal component of monthly spread changes strictly `<= t_orig` alongside macro-stress predictors (`VIX`, `BAA10Y`, US 10Y-2Y slope, lagged `CPI`/`UNRATE`), combining `Random_Walk_Spread`, an Ornstein-Uhlenbeck heavily regularized Ridge equilibrium anchor (`alpha = 900`), `Global_Macro_Ridge`, `AR_3_Spread`, and `CatBoost_Spread` via overlapping-safe L2-prior-regularized simplex optimization (`w_prior` anchored at `65%` RW).
2. **Multiplicative Online Adaptive Conformal Inference (ACI):** Maintains the full expanding history (`0.99` decay) of EWMA-volatility-standardized forecast residuals (`ewma_vol` updated with `0.88/0.12` decay strictly after target realization `oos_t0 + kp <= t_orig`) and updates multiplicative log-radii `log_m_t <- clip(log_m_t + 0.15 * (miss_t - alpha), -0.7, 1.1)` with finite-sample conformal quantile adjustment `(1 - alpha)(1 + 1 / n_eff)`.

---

## 4. Empirical Results

### 4.1 Task A: Multi-Country Sovereign & Global/EM Bond Allocation (2005-01 to 2025-12, 252 OOS Months)

| Model (`sum \|w_i\| <= 1.0`) | Net SR (10 bp) | Net SR (25 bp) | Sortino | MaxDD | Calmar | TO/yr | 11-12 Euro | 20 COVID | 22 UK Gilt | 22-24 Bear | JK `p` vs PRISM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BW_SOVDEBT_PRISM** | **+0.490** | **+0.454** | **+0.69** | **-7.4%** | 0.16 | 59% | +6.7% | -2.9% | **-1.4%** | -4.9% | 1.0000 |
| Sov_Carry_Naive | +0.452 | +0.432 | +0.62 | -20.2% | **0.16** | 98% | +15.0% | -12.4% | -5.3% | -12.1% | 0.7768 |
| EqualWeight_Sov | +0.391 | +0.385 | +0.55 | -17.1% | 0.11 | 19% | +11.8% | -4.2% | -6.4% | -14.1% | 0.3356 |
| CatBoost_Sov | +0.209 | +0.090 | +0.27 | -21.0% | 0.06 | 459% | +8.3% | -12.4% | -5.3% | -12.6% | 0.1136 |
| Ridge_Sov | +0.192 | -0.038 | +0.28 | -22.2% | 0.04 | 705% | +1.2% | +2.7% | +3.9% | -4.7% | 0.3157 |
| Sov_Momentum_12m | +0.084 | -0.107 | +0.12 | -10.0% | 0.03 | 428% | +4.1% | -1.1% | +5.2% | +4.4% | 0.1687 |
| BuyHold_GlobalSov (`RPIBX`) | -0.065 | -0.066 | -0.09 | -26.7% | -0.02 | 5% | +0.8% | -5.8% | -10.9% | -19.9% | **0.0035** |
| LightGBM_Sov | -0.202 | -0.451 | -0.25 | -26.3% | -0.04 | 892% | +2.3% | -9.4% | -6.9% | -14.5% | **0.0015** |

Key Task A findings:
- **Unanimous #1 Risk-Adjusted Sovereign Allocation:** **BW-SOVDEBT-PRISM** ranks `#1` of `8` on Net Sharpe @ `10 bps` (`+0.490`), `#1` on Net Sharpe @ `25 bps` (`+0.454`), `#1` on Sortino (`+0.69`), and `#1` LOWEST Maximum Drawdown (`-7.4%` at `2.42%` realized volatility and `59%/yr` turnover), virtually tying `Sov_Carry_Naive` on Calmar (`0.160` vs `0.162`) at **`2.73x` smaller peak drawdown** (`-7.4%` vs `-20.2%`).
- **Four-Crisis Institutional Resilience:** Delivers `+6.7%` during the 2011-2012 Eurozone Debt Crisis (`-0.32%` crisis max drawdown), limits 2020 COVID drawdown to `-2.9%` (`4.3x` smaller than Naive Carry `-12.4%`), limits the 2022 UK Mini-Budget Gilt Shock to **`-1.4%`** (`7.8x` smaller than Buy-and-Hold Global Sovereign `-10.9%`), and limits the 2022-2024 Global Bond Bear Market to **`-4.9%`** (`4.1x` smaller than Buy-and-Hold Global Sovereign `-19.9%` and `2.9x` smaller than Equal-Weight `-14.1%`).

### 4.2 Task B: Cross-Border Sovereign Spread Forecasting (1,260 Obs/Horizon, bps)

| Model | `h = 1m` RMSE | `h = 1m` DM `p` | `h = 3m` RMSE | `h = 3m` DM `p` | `h = 6m` RMSE | `h = 6m` DM `p` | 3-Horizon Mean (bps) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random_Walk_Spread | **14.26** | 1.0000 | **27.34** | 1.0000 | **38.05** | 1.0000 | **26.55** |
| **BW_SOVDEBT_PRISM** | 14.43 | 0.419 | **27.93** | 0.196 | **38.83** | 0.275 | **27.06** |
| CatBoost_Spread | 14.32 | 0.580 | 28.61 | 0.053 | 39.50 | 0.109 | 27.47 |
| Global_Macro_Ridge | 14.42 | 0.555 | 28.61 | 0.109 | 39.97 | 0.209 | 27.67 |
| LightGBM_Spread | 14.74 | 0.064 | 29.90 | 0.005 | 41.37 | 0.005 | 28.67 |
| AR_3_Spread | 15.20 | 0.096 | 31.37 | 0.110 | 46.88 | 0.084 | 31.15 |

Confirming sovereign-market semi-strong efficiency, `Random_Walk_Spread` (`26.55 bps`) remains statistically undefeated across all three horizons, while **BW-SOVDEBT-PRISM** ranks **#1 of all 5 non-RW forecasting models** (`27.06 bps` 3-horizon mean; `#1` non-RW at both `h = 3m` and `h = 6m`, statistically indistinguishable from RW across all three horizons `p = 0.196..0.419`).

### 4.3 Task B: Conformal Sovereign Debt-Crisis Risk Corridors (`90%` & `95%`, 1,260 Obs/Horizon)

| Horizon & Level | PRISM ACI Cov (Err) | GARCH Cov (Err) | GaussRW Cov (Err) | ACI Winkler (bps) | GARCH Winkler (bps) | GaussRW Winkler (bps) |
|---|---:|---:|---:|---:|---:|---:|
| `h = 1m`, 90% | **90.00% (0.00 pp)** | 89.05% (0.95 pp) | 86.59% (3.41 pp) | **63.9** (`-13.1%` vs RW) | 58.8 | 73.5 |
| `h = 1m`, 95% | **95.08% (0.08 pp)** | 93.10% (1.90 pp) | 89.21% (5.79 pp) | **82.7** (`-19.3%` vs RW) | 74.1 | 102.5 |
| `h = 3m`, 90% | **89.76% (0.24 pp)** | 86.98% (3.02 pp) | 84.21% (5.79 pp) | 150.8 | 121.0 | 144.4 |
| `h = 3m`, 95% | **94.37% (0.63 pp)** | 90.71% (4.29 pp) | 88.02% (6.98 pp) | 214.7 | 158.3 | 203.5 |
| `h = 6m`, 90% | **88.97% (1.03 pp)** | 84.44% (5.56 pp) | 83.25% (6.75 pp) | 235.2 | 178.5 | 200.2 |
| `h = 6m`, 95% | **93.57% (1.43 pp)** | 88.73% (6.27 pp) | 87.06% (7.94 pp) | 322.3 | 237.5 | 283.7 |

**BW-SOVDEBT-PRISM Multiplicative ACI** delivers a **unanimous 6-for-6 #1 coverage calibration sweep** across every horizon and confidence level, hitting exact **`90.00%`** (`0.00 pp` error; UK spreads `89.88%`) and **`95.08%`** (`0.08 pp` error; UK `94.64%`) at `h = 1m` while slashing Winkler interval loss by **`-13.1%`** and **`-19.3%`** relative to Static Gaussian Random Walk.

---

## 5. Hostile Zero-Leakage Verification & Honest Scientific Disclosures

A clean-shell 6-gate test suite (`python -m pytest -v test_sovdebt_prism_op16.py`, single-thread BLAS pinned prior to NumPy import) certifies: (1) `31/31` official FRED/OECD and daily sovereign fund CSVs match pinned 64-hex SHA-256 hashes with zero NaNs; (2) dual-cutoff hostile future-corruption invariance (`>= 2015-01` and live `>= 2018-01`) yields exact **`0.000000e+00`** pre-cutoff drift across all 8 Task A weight matrices, all 6 Task B spread models, and all `90%/95%` ACI corridors; and (3) independent NPZ replay reproduces every metric to `< 1e-6` while verifying `max(sum |w_i|) <= 1.0`.

**Honest Disclosures:**
1. **Task A Finite-Sample Sharpe Significance & Unscaled Return:** While `BW-SOVDEBT-PRISM` significantly beats `BuyHold_GlobalSov` (`p = 0.0035`) and `LightGBM_Sov` (`p = 0.0015`) on Jobson-Korkie Sharpe tests, differences against `Sov_Carry_Naive` (`+0.452`, `p = 0.7768`), `EqualWeight_Sov` (`+0.391`, `p = 0.3356`), and `CatBoost/Ridge/Momentum` (`p = 0.1136..0.3157`) are not statistically significant at `5%` over `252` months. Because `BW-SOVDEBT-PRISM` runs at `2.42%` annualized volatility vs `7.25%` for Naive Carry, Naive Carry earns higher unscaled annualized return (`+3.27%` vs `+1.19%`), CER (`+2.49%` vs `+1.10%`), and marginally higher Calmar (`0.162` vs `0.160`), at the cost of `2.73x` larger maximum drawdown (`-20.2%` vs `-7.4%`) and `4.3x` deeper 2020 COVID drawdown (`-12.4%` vs `-2.9%`).
2. **Task B Meese-Rogoff Sovereign-Spread Martingale Efficiency:** No supervised or econometric model beats the Random Walk point forecast across `1m/3m/6m` horizons (`26.55 bps` vs `BW-SOVDEBT-PRISM 27.06 bps`), establishing that value-add in cross-border sovereign spread modeling resides primarily in adaptive tail-risk calibration rather than point directionality.
3. **Conformal Coverage vs Parametric Winkler Sharpness Trade-Off:** Although `PRISM ACI` sweeps all `6/6` horizon-level cells in empirical coverage calibration (`0.00-1.43 pp` error vs `0.95-6.27 pp` for Parametric GARCH and `3.41-7.94 pp` for Static Gaussian RW) and beats Static Gaussian RW on `h = 1m` Winkler by `-13.1% / -19.3%`, Parametric GARCH achieves narrower pooled Winkler scores across all horizons (`58.8-237.5 bps`) and Static Gaussian RW achieves lower Winkler at `h = 3m/6m`, because ACI widens corridors conservatively during multi-month Eurozone/UK sovereign crisis regimes to preserve valid nominal coverage.

---

## 6. References

- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253-263.
- Garleanu, N., & Pedersen, L. H. (2013). Dynamic trading with predictable returns and transaction costs. *Journal of Finance*, 68(6), 2309-2340.
- Gibbs, I., & Candes, E. (2021). Adaptive conformal inference under distribution shift. *NeurIPS*, 34, 1660-1672.
- Jobson, J. D., & Korkie, B. M. (1981). Performance hypothesis testing with the Sharpe and Treynor measures. *Journal of Finance*, 36(4), 889-908; Memmel, C. (2003).
- Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *JMVA*, 88(2), 365-411.
- Meese, R. A., & Rogoff, K. (1983). Empirical exchange rate models of the seventies: Do they fit out of sample? *Journal of International Economics*, 14(1-2), 3-24.
- OECD Main Economic Indicators & Federal Reserve Bank of St. Louis (FRED), Long-Term (10-Year) Government Bond Yields (`IRLTLT01*`) and 3-Month Interbank Rates (`IR3TIB01*`).
- Winkler, R. L. (1972). A decision-theoretic approach to interval estimation. *JASA*, 67(337), 187-191.
