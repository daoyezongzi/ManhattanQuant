# Task T5: Full Kronos run + pre-registered evaluation

Prereqs: T1b panel (csi800 union), T2 `data/clean/factors_weekly.parquet` (rebuild it with `scripts/build_factors.py --universe csi800` on the full panel and the PIT universe first), T3 runner `scripts/run_kronos.py` (CUDA working), T4 library `src/kreval`.

## Step A — inference
Run Kronos-small for every eligible (date, code) in csi800, weekly rebalance dates 2023-01-06 .. last date with a complete fwd_ret_5 (≈2026-08). Resumable; log throughput. If T3's estimate for this exceeds ~10 GPU-hours, reduce sample_count from 20 to 10 and record the deviation. Kronos-base only if time remains (robustness).

## Step B — merge
Join Kronos outputs to factors_weekly on (date, code). Signal = `kronos_ret5`. Keep only `eligible` rows. Report coverage (share of eligible rows with a signal) per month.

## Step C — PRIMARY test (locked; report exactly this first)
Sample: OOS = rebalance dates 2024-07-05 .. end. Universe csi800 eligible. Target `fwd_ret_5`.
Controls: size, ep, ep_neg, bp, mom_12_1, rev_1m, vol_20, turn_20, amihud_20, beta_252 (no industry in primary). Rows with any missing control: impute cross-sectional median per date + keep a missing-indicator for ep/bp (document).
1. Raw RankIC series → NW(4) mean test.
2. Residualize signal on controls per date → residual RankIC → NW(4) mean test. PRIMARY hypothesis H2: mean > 0, report t; pass if t > 2, strong if t > 3.
3. Fama–MacBeth of fwd_ret_5 on standardized signal + controls, NW(4).
4. Decile portfolios on residual signal; long-short spread.
5. Backtest: long-only top 10% and long-short on (a) raw signal, (b) residual signal; costs buy 0.125% / sell 0.175%; band ∈ {0, 0.05, 0.10}, ema_halflife ∈ {None, 2}. Net annualized return, Sharpe (52 periods/yr), turnover.
6. Spanning alpha of the long-short residual strategy on long-short returns of each control factor (build the factor LS series with kreval.quantile_portfolios on each control).
7. min detectable IC given observed IC std and effective N (use n/(1+2Σρ_k) with first 4 autocorrelations).

## Step D — robustness (descriptive, label clearly as non-confirmatory)
- Pre-cutoff window 2023-01-06 .. 2024-06-28: same stats. Report Δ(raw IC) and Δ(residual IC) pre vs post with a two-sample NW-style test (difference of means with HAC SE on stacked dummy regression). Interpretation: large pre>post gap = memorization evidence.
- fwd_ret_5_close target; industry dummies added; csi300-only subset; Kronos-base if available.
- Holm-adjusted p-values across all robustness specs.

## Step E — H5 calibration (if sample paths stored)
PIT histogram of realized 5-day close return within each (date, code) sample distribution (20 samples → rank 0..20), chi-square uniformity test, coverage of 80% central interval; CRPS vs a baseline Gaussian with vol_20·√5. OOS window only.

## Code / outputs
Write `scripts/run_main.py`, `src/kmain/`, `tests/kmain/` (at least: merge correctness, median imputation, that primary pipeline runs end-to-end on a small synthetic panel). Write tables to `outputs/main/*.csv` and figures (cumulative IC, decile bars, cumulative net LS) to `outputs/main/*.png`.

## Deliverable
`REPORT_T5.md`: primary result first (one table), then robustness, then H5, then every deviation from this spec and every known limitation (survivorship handled? industry look-ahead; Kronos pretraining cutoff only "likely 2024-06"; days_listed uses calendar days). Do not interpret beyond the numbers; no claims of trading profitability beyond what net results show.
