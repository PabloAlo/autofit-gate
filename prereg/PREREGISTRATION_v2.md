# Pre-registration v2 (committed before the sessions it describes)

Written on 2026-12-06, after the first study (`PREREGISTRATION.md`) had ended and after its
lockbox had been seen. That is the main caveat of everything below: the new metric and the
steering notes were chosen by people who had seen the 2025-26 lockbox. The lockbox dates do not
change, so P1 and P2 reuse a year that has already been looked at; P3 adds three years that no
session has scored.

## What the first study left open (exploratory, computed on 2026-12-06)

From `runs/nyc_pm25/references_preds.csv`, after the fact, not pre-registered:

- The +5.1% lockbox RMSE gain of design D1's final model comes from four days: they hold 153% of
  its squared-error gain (2025-06-08, 06-09, 08-01 and 08-08), and the model improves 38.9% of
  the days. The lockbox is decided by a few days, as the cross-validation was.
- Scored in US AQI points (EPA 2024 breakpoints, `autofit_gate/metrics.py`), the scale on which
  the forecast is read, the three final models are worse than plain TabPFN: −7.0%, −6.6% and
  −9.2% in MAE, with 90% weekly-block intervals of (−10.5, −2.2), (−10.5, −2.0) and (−12.2, −5.4).

## P1 · A metric of the job (error in AQI points)

- **Question.** With the session scored in AQI points, does its cross-validation rank the
  experiments the way the lockbox does, and does the final model hold up against plain TabPFN?
- **Design.** One Autofit session, identical to the D1 session `46f911` (same CSV, same split,
  `examples/nyc_pm25/context.md`, the same Autofit commit, 15 experiments, claude-opus-5-5,
  `--max-cost 6`, no steering), except `--metric-file examples/nyc_pm25/aqi_mae_metric.py`
  (MAE in AQI points; predicts the median) instead of `--metric rmse`. Output in
  `runs/nyc_pm25_aqi/`. The audit and the gate use the same metric (`--gate-metric aqi_mae`).
- **Hypotheses.**
  - **P1a**: Spearman's ρ between the experiments' CV gain and their lockbox gain (both in AQI
    points) is at least +0.3. The RMSE session `46f911` is the comparison (descriptive).
  - **P1b**: the final model's lockbox AQI-MAE is at most 2% worse than plain TabPFN's
    (relative gain ≥ −0.02), with plain TabPFN refit on the same rows and predicting the median.
- **Gate.** The rule of `PREREGISTRATION.md` unchanged, measured in AQI points: deploy if the
  lockbox gain is positive and either the CV gain is not concentrated (top-1% share at most
  50%) or the 90% interval is above zero.
- **Decision.** P1a and P1b hold: AQI-MAE becomes the metric of the example, the gate and P3.
  Only P1a: it is adopted anyway ("CV and lockbox agree, and both say plain TabPFN"). P1a fails:
  the null result is reported and RMSE stays, with AQI-MAE as a second column.
- **Budget.** At most 0.6M TabPFN credits and 6 USD of agent use.

## P2 · A smoke forecast table and steering notes kept in the repo

- **Question.** Does a table of NASA GEOS-CF surface PM2.5 forecasts, joined by Autofit itself,
  plus three steering notes sent by the gate, change what Autofit builds and help on the lockbox?
- **Data.** `tables/geoscf_nyc.csv`, long format: the forecast day D, the grid cell (the city's and
  four to the north and north-west), the hour, and the surface PM2.5 forecast (`pm25_rh35_gcc`)
  of the run issued at 12z on D-1 (known on the evening before D). GEOS-CF v1 forecasts start on
  2019-01-01; the rows of earlier days stay empty after the join. Built by
  `examples/nyc_pm25/geoscf.py` from NASA's OPeNDAP server (one request per second, cached).
- **Notes** (`examples/nyc_pm25/steer.toml`, sent with `autofit steer` once the baseline is scored):
  1. The smoke seen at the upstate monitors often passes over the city or misses it. The table
     `geoscf` holds NASA GEOS-CF's forecast of surface PM2.5 for the city's grid cell and four
     cells to the north, issued the evening before.
  2. GEOS-CF overestimates smoke: use it as a signal (differences, ratios to yesterday, ranks),
     not as the answer.
  3. Every day to forecast comes after the training days: the date itself is not a feature.
- **Design.** One D1 session with the metric P1 adopts, `--table geoscf=tables/geoscf_nyc.csv`
  and `--steer-file examples/nyc_pm25/steer.toml`; everything else as P1. Control: plain TabPFN
  with the city cell's daily mean and maximum forecast as two extra columns (two API calls).
- **Hypotheses.**
  - **P2a**: at least 3 of the 15 experiments use the table (from their code).
  - **P2b**: the final model beats plain TabPFN without the table on the lockbox days that v1
    covers (2025-06-01 to 2025-12-31), lower end of the 90% interval above zero.
  - **P2c**: the final model also beats the control.
- **Decision.** P2b holds: the table goes into P3's steered arm and the README's headline. Only
  P2a: "steering changed what Autofit built, not the result". P2b without P2c: the value is in
  the data, and the nightly job uses the two columns.
- **Budget.** At most 0.6M credits and 6 USD.

## P3 · The gate on four held-out years (needs the owner's budget approval)

- **Design.** Origins 2021-06-01, 2023-06-01 and 2024-06-01, each with the next 12 months held out
  and only earlier rows given to Autofit (D1 design), plus 2025-06-01 from P1 and P2. Two arms per
  origin: default (P1's metric, no table, no notes) and framed (P1's metric, plus P2's table and
  notes if P2b holds; otherwise the notes alone). `context.md` is rewritten for each origin with
  nothing after it (no mention of the June 2023 smoke for the 2021 and 2023 origins).
- **Hypotheses.**
  - **P3a**: summed over the four origins, the gate's regret (the loss of the option it picked
    minus the better of the two options) is at most that of "always deploy Autofit", and it is
    at most that in at least 3 of the 4 origins.
  - **P3b** (descriptive): the sign of the final model's gain in each origin, with its interval.
- **Also reported.** A Diebold-Mariano test (HAC variance) of the final models against plain
  TabPFN over the four years. All four rows are published whatever they show.
- **Budget.** At most 3M credits and 36 USD.

## Issue for Autofit · TabPFN's ceiling on unseen extremes (mini pilot)

- **Question.** TabPFN's predictions stay inside the range of the training target: trained on
  2015-2022 (maximum 58.7), it forecast 34.2 µg/m³ for 2023-06-07 (measured 202.6, the day before
  91.9). Does a target relative to yesterday, log((y + 1) / (pm_lag1 + 1)), move the forecast
  toward the measurement, and at what cost on the other days?
- **Design.** Plain TabPFN trained on 2015-02-01 to 2022-12-31 and scored on 2023, once with the
  target as it is and once with the relative target, transformed back. Two API calls.
- **Reported.** The forecasts for 2023-06-06 to 06-09, the year's RMSE and AQI-MAE for both. No
  decision depends on it: it goes into the issue with the code to reproduce it.
- **Budget.** At most 60,000 credits.

## Order

P1, then P2 (it uses P1's metric), then P3 once its budget is approved. The issue's pilot can run
at any time.
