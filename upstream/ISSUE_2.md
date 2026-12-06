# Issue draft for PriorLabs/autofit (second issue)

**Title:** Regression on a series with unseen extremes: let a session set a target relative to a column (repro with public data)

### What I did

Plain TabPFN-4 through the API (server defaults, median of the predictive distribution) on the
public daily PM2.5 series of one New York City monitor, trained on 2015-02-01 to 2022-12-31 and
scored on 2023, the year of the Canadian wildfire smoke. The training target never goes above
58.7 µg/m³.

### What happens

The forecasts stay inside the training range. For 2023-06-07 (measured 202.6, the day before
91.9) TabPFN forecast 24.3; for 2023-06-08 (measured 106.0, the day before 202.6) it forecast
25.9. Its highest forecast of the year was 43.3.

The same model with the target taken relative to yesterday, z = log((y + 1) / (pm_lag1 + 1)), and
turned back afterwards, forecast 35.3 and 79.5 for those two days. Over 2023 the RMSE fell from
11.72 to 10.67 and the mean absolute error in AQI points from 8.68 to 8.33; without 6 to 9 June
the RMSE also fell, from 3.91 to 3.79. It overshoots once the smoke is gone: 50.0 for 2023-06-09
(measured 14.3).

### Why the agent cannot try it

The harness tells the agent that the pipeline's last step is the model `get_model()` returns, with
"no class of your own around it (a residual, stacking or target-transforming wrapper)", and
`evaluate()` refuses one. `REGRESSION_Y_PREPROCESS_TRANSFORMS` transforms the target on its own,
so it cannot use another column such as yesterday's value.

### A suggestion

A session option, fixed like the metric, such as `target_relative_to: <column>` with a small set of
maps (difference, log ratio): `evaluate()` and the final model would fit on the relative target and
return predictions in the target's units, so scores stay comparable across experiments. Series
with a persistence column (pollution, demand, prices) would get a way past the ceiling without
custom wrappers.

### Repro

https://github.com/PabloAlo/autofit-gate: `python -m examples.nyc_pm25.ceiling` (two TabPFN API
calls, 12,000 credits each). Results in `runs/ceiling/ceiling.json` and the forecasts for 2023 in
`runs/ceiling/forecasts_2023.csv`. Three daily means of the training years are negative
(instrument noise), so the script reads negative values as 0 inside the relative transform.
