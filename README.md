# autofit-gate: a private leaderboard for Autofit

Advent of TabPFN-4, door 3, Track B (in the wild).

Kagglers do not trust the public leaderboard: they wait for the private one. Autofit picks its
experiments and its ensemble on cross-validation, which plays the public leaderboard's part.
`autofit-gate` adds the private one. It holds back the latest year before Autofit sees the data,
lets Autofit work on the rest, scores every experiment and the final model on the held-out year,
and decides whether Autofit's model or plain TabPFN goes to production. The exit code carries
the decision, so a cron job or a CI step can act on it without anyone opening Claude Code.

I ran it on a real forecasting job: tomorrow's PM2.5 at the Queens College monitor in New York
City, from 2015 to 2026, a series with one extreme episode (the wildfire smoke of June 2023).
Given NASA's GEOS-CF smoke forecast as a lookup table and three steering notes kept in the
repository, Autofit's model beat plain TabPFN in each of four held-out years, by 2.1% to 19.7%
RMSE, and the gate deployed it each time. Over the eleven sessions of the study, the gate picked
the option with the lower held-out error ten times.

Autofit interface used: the command line (`autofit start / status / wait / score / predict
--json`, `autofit steer`), plus Autofit's Python package to reload each experiment's saved
pipeline and refit it for the held-out year.

## What happened

- Four held-out years, pre-registered as P3. For each year from June to May, Autofit saw only the
  earlier days, once with the forecast table and the notes and once without. With them, its final
  model gained 2.1%, 10.1%, 6.7% and 19.7% RMSE over plain TabPFN in 2021-22, 2023-24, 2024-25 and
  2025-26, and the gate deployed it every year. Without them the gains were -0.2%, +2.4%, -1.3% and
  +5.1%: the gate kept plain TabPFN in the two years Autofit's model lost, deployed it in 2023-24,
  and kept TabPFN in 2025-26, where the gain rested on four smoke days.
- The forecast carries most of the gain. On the June to December 2025 days it covers, two of its
  columns lowered plain TabPFN's RMSE by 19.3%, and Autofit's model was 7.9% better than that
  control (P2).
- The first round shows why the private leaderboard is there. Three sessions under three
  validation designs saw June-July 2023, 1.6% to 8.1% of their validation days, carry 62% to 87%
  of plain TabPFN's validation squared error, and every CV gain came through the top 1% of days.
  The gate kept plain TabPFN in all three. On the held-out year plain TabPFN was ahead of two of
  the three final models in RMSE, and of all three in US AQI points.
- Plain TabPFN beat persistence, climatology, XGBoost and Random Forest on that year (RMSE 3.59
  against 4.35 to 7.13).
- Two contributions to Autofit came out of it: `--fold-order time`, folds that train only on
  earlier folds (a pull request with tests; the full suite of 1,189 passes), and an issue with a
  two-call repro for a target taken relative to yesterday, which lifted TabPFN's forecast for
  7 June 2023 from 24.3 to 35.3 µg/m³ and lowered that year's RMSE from 11.72 to 10.67.

![The series and the three designs](figures/series_and_designs.png)

*(a) Daily mean PM2.5 at Queens College, 2015-02-01 to 2026-05-31; hatched, the year held back from Autofit.
(b) Which days each design validates on (filled; alternate shades mark the folds), which only train (open), and the
held-out year (hatched).*

## The task

| | |
|---|---|
| Rows | 4,124 days, 2015-02-01 to 2026-05-31 (`data/nyc_pm25.csv`) |
| Target | daily mean PM2.5 at Queens College, EPA AQS site 36-081-0124 (µg/m³) |
| Features | PM2.5 of the 7 days before, 7- and 28-day summaries, upstate New York PM2.5, ERA5 weather of the day and the day before (Open-Meteo), day of week, season, date |
| Held out ("private leaderboard") | 2025-06-01 to 2026-05-31, 365 days, never shown to Autofit |
| Given to Autofit | 2015-02-01 to 2025-05-31, 3,759 days |

The three designs (one Autofit session each, same data, same context text, same settings:
`--metric rmse --max-iterations 15 --model claude-opus-5-5`, no steering):

| Design | `fold` column | Each fold trains on |
|---|---|---|
| D1 holdout | the latest 20% (752 days, 2023-05-09 to 2025-05-31) = 0, the rest = -1 | the earlier rows (Autofit's recommended setup for rows in time order) |
| D2 years | one fold per calendar year, 2015 to 2025 | every other year, later ones included |
| D3 forward | 2015-2017 = -1, then one fold per year, 2018 to 2025 | earlier years only (`--fold-order time`) |

![Study area](figures/study_area.png)

*New York State PM2.5 monitors in the EPA AQS 2025 daily file: Queens College, the monitor forecast
(star); the other city monitors (circles); the upstate monitors averaged into `upstate_lag1` and
`upstate_lag2` (triangles); metro-area monitors left out (squares). Land, lakes and state borders: Natural
Earth 1:50m.*

The design, the hypotheses and the gate's rule were committed before the first session
([prereg/PREREGISTRATION.md](prereg/PREREGISTRATION.md), commit `f36698e`).

## First round: three validation designs

| | D1 holdout | D2 years | D3 forward |
|---|---|---|---|
| Autofit session | `46f911` | `ff6d34` | `e65bab` |
| Plain TabPFN, CV RMSE | 8.093 | 4.365 | 4.896 |
| Share of that error in June-July 2023 | 87% | 62% | 67% |
| Autofit's final model | `013_drop_time_index` | `012_fireworks_flag` | `013` + `014` (2:1) |
| Its CV gain over the baseline | +10.0% | +10.6% | +9.9% |
| Share of that gain from the top 1% of validation days | 108% | 106% | 120% |
| Held-out RMSE, plain TabPFN → Autofit (`autofit score`) | 3.585 → 3.403 | 3.585 → 3.824 | 3.585 → 3.715 |
| Held-out gain (90% block-bootstrap interval) | +5.1% (-3.5%, +12.2%) | -6.7% (-17.4%, +5.5%) | -3.6% (-10.4%, +3.6%) |
| Gate decision | keep plain TabPFN | keep plain TabPFN | keep plain TabPFN |

A share above 100% means the other 99% of the days got worse in sum: the whole CV improvement is
a handful of smoke days.

![Two months of smoke decide the validation error](figures/where_the_error_lives.png)

*For each design, the share of its validation days that fall in June-July 2023 (hatched) and the share of plain
TabPFN's validation squared error that comes from those days (filled).*

![Shake-up](figures/shakeup.png)

*Each marker is one experiment of the session, refit on all 3,759 days given to Autofit and scored on the held-out
year: its CV gain over the session's plain TabPFN baseline (x) against its gain on the held-out year (y). Circled:
the experiment Autofit kept as its final model.*

In D2 the experiments that looked best in CV lost on the held-out year
(ρ = -0.62): the later experiments stacked a year trend, a fireworks flag and a
holiday flag on top of each other; each scored 13-14% better than the baseline on the 2023 fold
and lost 4-7% on the held-out year.

### What Autofit did

Some of what Autofit's agent tried, in its own words from the session records (the 42 scripts are in `runs/nyc_pm25/published/*/experiments/`):

- turned off its outlier clipping because "smoke-day lags (pm_lag1 up to 203, upstate up to 129)
  are far beyond the train range and real signal";
- built smoke-transport features: upstate PM2.5 times the northerly wind component, the gap
  between upstate and the city, the upstate trend;
- added fireworks flags (July 4 and 5, January 1) and a US federal holiday flag;
- dropped the date in D1 because "every forecast day lies beyond the training dates, so a time
  index only extrapolates", and turned it into a fractional year in D2, where it won on CV;
- in D3, kept a log-like target transform because it "gained on the smoke fold".

On this series the CV folds reward an experiment for what it does on the smoke fold, which is
two months out of ten years.

### The hypotheses

| | Pre-registered | Result |
|---|---|---|
| H1 | in D1 and D2, June-July 2023 holds more than half of the baseline's validation squared error | yes: 87% (D1), 62% (D2), and 67% in D3 |
| H2 | the held-out gain is lowest in D1, highest in D3 (descriptive: one session per design) | no: D1 +5.1%, D3 -3.6%, D2 -6.7% |
| H3 | experiments with concentrated CV gains do worse on the held-out year | not testable: all 35 experiments with a CV gain were concentrated (median held-out gain -2.9%) |

Not pre-registered, from the out-of-fold files (no extra API calls): scoring the experiments on
MAE, or on RMSE without the top 1% of days, did not rescue CV either. Pooled over the 40
experiments, the best of these correlates with the held-out gain at ρ = +0.26
(`runs/nyc_pm25/exploratory_metrics.csv`).

## Against simple references

Every reference below sees the same 3,759 days as Autofit and is scored on the same held-out year
(`python -m examples.nyc_pm25.references`). XGBoost picks its number of trees on the latest 20% of
those days, then refits on all of them; Random Forest uses fixed settings.

| Model | RMSE | MAE | RMSE gain over plain TabPFN (90% interval) |
|---|---|---|---|
| persistence (the day before) | 4.98 | 3.48 | -38.9% (-70.5%, -17.2%) |
| mean of the 7 days before | 5.22 | 3.82 | -45.6% (-74.3%, -25.7%) |
| climatology (same day of year, ±7 days) | 5.01 | 3.55 | -39.7% (-65.4%, -21.1%) |
| XGBoost | 7.13 | 3.18 | -98.9% (-166.8%, -17.3%) |
| Random Forest | 4.35 | 2.66 | -21.2% (-36.7%, -6.3%) |
| plain TabPFN | 3.59 | 2.13 |  |
| Autofit, design holdout | 3.40 | 2.19 | +5.1% (-3.5%, +12.2%) |
| Autofit, design years | 3.82 | 2.26 | -6.7% (-17.4%, +5.5%) |
| Autofit, design forward | 3.72 | 2.28 | -3.6% (-10.4%, +3.6%) |

Plain TabPFN beats every simple reference on the held-out year: all five intervals lie below zero.
XGBoost's RMSE comes from a few days. From 4 to 9 August 2025 the mean of the upstate monitors
was 25.0 to 46.6 µg/m³ the day before, while Queens College measured 6 to 22 on the four days XGBoost
forecast 51 to 76. Of the 3,759 days the models saw, 12 had an upstate mean of 25 or more, 9 of them
in June-July 2023 and 3 in July 2021. Without its three worst days XGBoost's RMSE would be 4.47.

![References](figures/heldout_references.png)

*(a) RMSE and MAE on the held-out year (365 days): hatched, the references; black, plain TabPFN;
coloured, Autofit's final model of each design. (b) 27 July to 16 August 2025: measured daily mean at
Queens College, the forecasts of plain TabPFN, XGBoost and Random Forest, and the upstate mean of the
day before.*

## Second round: a smoke forecast, four held-out years, AQI points and TabPFN's ceiling

Written down before it ran ([prereg/PREREGISTRATION_v2.md](prereg/PREREGISTRATION_v2.md), commit
`730654d`), after the first study's held-out year had been seen. Outcomes in `runs/prereg_v2.json`
(`python -m examples.nyc_pm25.prereg_v2`) and `runs/p3/p3.json` (`python -m examples.nyc_pm25.p3 report`).

### P2: a smoke forecast table and three steering notes

NASA's GEOS-CF system forecasts surface PM2.5 five days ahead on a 0.25° grid (Keller et al.
2021). `examples/nyc_pm25/geoscf.py` takes, for each day D, the run issued at 12z on D-1, which is
out by the evening before, and keeps five cells: the city's, and four to the north and north-west.
`tables/geoscf_nyc.csv` holds the hourly forecast for 2,069 days, 2020-04-25 to 2025-12-31.
Eight runs whose time axis is corrupt on NASA's server are left out
(`tables/geoscf_check.json`). Over the selection days the city cell's daily mean forecast averaged
33.9 µg/m³ against 8.2 measured, and its Spearman correlation with the monitor was 0.53 on the
same day and 0.26 and 0.25 one day off.

Autofit got the table with `--table geoscf=tables/geoscf_nyc.csv`. Once the baseline was scored, the
gate sent the three notes in `examples/nyc_pm25/steer.toml` with `autofit steer`: the smoke seen
upstate often passes over the city or misses it; GEOS-CF overestimates smoke, so use it as a signal;
the date is not a feature. The session (`9f7ede`) was scored in RMSE, the metric P1's rule kept
(below), and set up as D1 otherwise.

| | Pre-registered | Result |
|---|---|---|
| P2a | at least 3 of the 15 experiments use the table | yes: 10 |
| P2b | the final model beats plain TabPFN on the held-out days the forecasts cover (2025-06-01 to 2025-12-31), lower end of the 90% interval above zero | yes: +28.8% RMSE (+16.4% to +40.4%) |
| P2c | it also beats the control: plain TabPFN with the city cell's daily mean and maximum forecast (and no date column) | yes: +7.9% (+4.0% to +14.1%) |
| Gate | the whole held-out year | deployed Autofit's model (exit code 0): +19.7% (+8.6% to +29.1%) |

The agent's descriptions of its experiments cite the notes. Experiment 005 dropped the date,
and 006 added the forecast as relative signals: day-to-day ratios, anomalies against the
trailing 28 days, yesterday's measurement scaled by the forecast's change. In 007 the agent
turned off TabPFN's outlier clipping, because smoke days lie far above most training rows, and
in 015 it added a power transform of the target; 015 became the final model on its own. Each
feature uses only the forecast for day D and earlier ones. Most of the gain is in the data: on
those days the two columns alone lowered the RMSE of plain TabPFN without the date column by
19.3% (+10.9% to +26.5%), and the final model was 7.9% better than that control. In AQI points
the final model gained 15.3% (+8.0% to +22.7%). On the 9 held-out days that followed a reading
of 25 µg/m³ or more at the upstate monitor, its RMSE was 6.13, against 13.16 for plain TabPFN
and 7.01 for the control.

After the audit, not pre-registered: the four days with the largest gain hold 67% of the held-out
squared-error gain (153% for the first round's D1 model), the final model beats plain TabPFN on
46% of the days, and its MAE is 12.0% lower. On three of those days, 2025-06-08, 08-01 and 08-08,
the upstate monitor had read 29.8 to 36.5 µg/m³ the day before. Plain TabPFN forecast 26.3 to 28.4
µg/m³ for the city, the city's monitor read 5.7 to 11.0, and the final model said 14.1 to 14.8.
From January to May 2026 the table has no rows, and the two models are level (-0.9%, interval
-4.1% to +3.1%). The CV gain still came from the top 1% of days (104%); this time the held-out
year confirmed it, and the gate deployed.

![P2](figures/p2_geoscf.png)

*(a) P2: each experiment refit on the 3,759 days and scored on the held-out year; filled, its code feeds the GEOS-CF
table to the pipeline. (b) RMSE gains with 90% weekly block-bootstrap intervals on the held-out days the forecasts
cover, and the gate's comparison on the whole year. (c) The held-out summer: measured PM2.5, plain TabPFN-4, the
final model, and GEOS-CF's forecast for the city cell (daily mean, right axis).*

### P3: four held-out years

Origins 2021-06-01, 2023-06-01 and 2024-06-01, each with the next 12 months held out and only the
earlier days given to Autofit; 2025-06-01 comes from the first round's D1 session and from P2. Two
arms per year, both scored in RMSE: default (no table, no notes) and framed (the GEOS-CF table up to
the end of the held-out year, and the three notes). For the 2021 and 2023 origins the context text
leaves out the June 2023 smoke. Six new sessions took 3.0 to 5.1 minutes and 0.63 to 0.87 USD of
agent each, and 2,424,000 TabPFN credits in all with their audits (`examples/nyc_pm25/p3.py`).

| Held-out year | Days for Autofit | Plain TabPFN, RMSE | Framed: gain (90% interval) | Gate | Default: gain (90% interval) | Gate |
|---|---|---|---|---|---|---|
| 2021-06 to 2022-05 | 2,300 | 4.27 | +2.1% (+1.2%, +2.8%) | deploys Autofit | -0.2% (-1.4%, +0.6%) | keeps TabPFN |
| 2023-06 to 2024-05 | 3,030 | 11.23 | +10.1% (-2.8%, +19.1%) | deploys Autofit | +2.4% (-11.0%, +8.1%) | deploys Autofit |
| 2024-06 to 2025-05 | 3,396 | 3.08 | +6.7% (+2.1%, +12.4%) | deploys Autofit | -1.3% (-2.4%, -0.3%) | keeps TabPFN |
| 2025-06 to 2026-05 | 3,759 | 3.59 | +19.7% (+8.6%, +29.1%) | deploys Autofit | +5.1% (-3.5%, +12.2%) | keeps TabPFN |

| | Pre-registered | Result |
|---|---|---|
| P3a | summed over the four years, the gate's regret is at most that of always deploying Autofit, and at most that in at least 3 of the 4 years | framed: yes, 0 in every year; default: 3 of 4 years, and 0.18 against 0.05 µg/m³ on the sum |
| P3b | the sign of the final model's gain in each year (descriptive) | framed: positive in all four, interval above zero in three; default: two positive, two negative |
| Also reported | Diebold-Mariano test of the final models against plain TabPFN over the 1,459 days (HAC, lag 7) | framed: 1.41 (p = 0.16); default: 0.87 (p = 0.38) |

Regret is the RMSE of the option the gate took minus that of the better of the two. Summed over
the four years, never deploying Autofit would have cost 2.13 µg/m³ with the table and the notes
and 0.45 without them. In 2021-22 the agent loaded the table but fed it to none of its pipelines
(0 of 14 experiments); that year's +2.1% came from what the notes point at, no date column and
smoke-transport features built from the wind and the upstate monitors. From 2023-24 on, the final
model uses the table (10 and 9 of the 14 experiments feed it). In all six sessions every feature
looks only backwards.

![P3](figures/p3_gate.png)

*(a) Each held-out year: RMSE gain of Autofit's final model over plain TabPFN with its 90% weekly block-bootstrap
interval, with the GEOS-CF table and the notes (squares) and without them (circles). Filled: the gate deployed
Autofit's model. (b) Regret summed over the four years: the gate, always deploying Autofit and never deploying it.*

### P1: the session scored in AQI points

The daily forecast is read as an AQI category, so a 10 µg/m³ miss on a smoky day matters less than
the same miss on a clean one. `examples/nyc_pm25/aqi_mae_metric.py` is an Autofit metric file:
mean absolute error in AQI points (EPA breakpoints of February 2024), predicting the median. One
session (`39c727`), identical to D1's otherwise; the gate audited and decided in the same metric
(`--gate-metric aqi_mae`).

| | Pre-registered | Result |
|---|---|---|
| P1a | CV gain and held-out gain agree (Spearman ρ ≥ +0.3) | no: ρ = -0.45 (the RMSE session: +0.25) |
| P1b | the final model is at most 2% worse than plain TabPFN on the held-out year | no: -5.1% (90% interval -8.7% to -1.6%) |
| Gate | | kept plain TabPFN (exit code 3), which was ahead on the held-out year |

By the pre-registered rule, RMSE stays the metric of the example, with AQI points as a second
column. Only 32% of the final model's CV gain came from the top 1% of days, so the new metric did
spread the gain; the reversal came from elsewhere. Experiment 006 is experiment 002 plus one
column, `t_years`, the years since 2015-01-01. That column moved the CV gain from +0.4% to +6.0%
and the held-out gain from -1.7% to -7.1%, and three of the four members of the final ensemble
carry it. The validation fold comes after the training rows, as the held-out year does; the same
column helped on the first and hurt on the second. In the RMSE session for D1 the agent had
dropped its time index because "every forecast day lies beyond the training dates". The final
model was also worse in RMSE (-9.6%).

### TabPFN's ceiling

Trained on 2015 to 2022 (highest day 58.7 µg/m³) and scored on 2023, plain TabPFN-4 forecast 24.3
for 7 June 2023 (measured 202.6, the day before 91.9) and 25.9 for 8 June (measured 106.0, the day
before 202.6). Its highest forecast of the year was 43.3. With the target taken relative to the
day before, log((y + 1) / (y_yesterday + 1)), the same two forecasts were 35.3 and 79.5. The
year's RMSE fell from 11.72 to 10.67, and from 3.91 to 3.79 without 6 to 9 June, though the
relative target overshot on 9 June (50.0 against 14.3). Autofit's agent cannot try this: its
harness refuses a target-transforming wrapper, and `REGRESSION_Y_PREPROCESS_TRANSFORMS` cannot
use another column. `upstream/ISSUE_2.md` proposes a session option for it, with the repro
(`python -m examples.nyc_pm25.ceiling`, two API calls).

![Second round](figures/second_round.png)

*(a) P1: each experiment of the session scored in AQI points, refit on the 3,759 days and scored on the held-out
year. Filled: its code builds `t_years`. The arrow is the one change from experiment 002 to 006. (b) Daily mean
PM2.5 at Queens College in June 2023 and plain TabPFN-4's forecasts, trained on 2015 to 2022 (dotted line: the
highest day of those years).*

## The gate

`autofit_gate/decide.py`, fixed before the sessions: deploy Autofit's final model only if its
held-out gain is positive and either its CV gain is spread over many days (top 1% of days give at
most half of it) or the 90% interval of its held-out gain is above zero. Otherwise keep plain
TabPFN. Exit code 0 deploys, 3 keeps the baseline.

Over the eleven sessions of the two rounds it picked the option with the lower held-out error ten
times (`runs/p3/p3.json`, `gate_record`). It deployed Autofit's model five times, and each of
those models beat plain TabPFN on its held-out year. It kept plain TabPFN six times, and five of
those times plain TabPFN was ahead. The sixth is the first round's D1 model: a +5.1% gain whose
interval includes zero and which came from four days (2025-06-08, 06-09, 08-01 and 08-08), with a
held-out MAE 3.1% worse than plain TabPFN's. The rule asks the held-out year to confirm a CV gain
that rests on a few days.

## In production

```bash
autofit-gate retrain examples/nyc_pm25/gate.toml     # weekly: split, Autofit, audit, decide
python -m examples.nyc_pm25.nightly --gate runs/nyc_pm25 --design forward --site site
```

The nightly job takes AirNow's daily files for the last 28 days and the Open-Meteo forecast. It
builds the day's row and predicts it with whatever model the gate deployed. It writes
`site/forecast.json` and `site/index.html`, and raises an alert from the US EPA's "unhealthy for
sensitive groups" level (35.5 µg/m³) up. Its first run, for 2026-12-05:

```json
{"for": "2026-12-05", "pm25_forecast": 10.7, "category": "Moderate", "alert": false,
 "model": "tabpfn", "session": "e65bab", "design": "forward",
 "gate_reason": "Autofit's model is not better than plain TabPFN on the lockbox"}
```

`deploy/systemd/` has the timers (retrain at 03:00 on Sundays and forecast at 01:30 every day,
New York time).
`.github/workflows/nightly.yml` runs the forecast on GitHub Actions with only a TabPFN token
(add it as the `TABPFN_TOKEN` secret and uncomment the two schedule lines).
The retrain needs Autofit's agent, so it runs where Claude Code is logged in. The systemd unit
treats exit code 3 as success, because keeping the baseline is one of the gate's two normal
outcomes.

The nightly job still serves plain TabPFN, not the model the gate deployed in P2. That model needs
the GEOS-CF forecast for the next day, and the v1 forecasts it was trained on stop with the run of
2026-01-02 on NASA's OPeNDAP server. NASA publishes v2 forecasts from August 2025
(portal.nccs.nasa.gov/datashare/gmao/geos-cf/v2/, checked on 2026-12-06), so v1 and v2 overlap
for five months. Serving it needs v2 mapped onto v1's scale over that overlap, or a session rebuilt
on v2. Neither is done here.

## Upstream

Autofit trains every fold of a `fold` column on all the other folds, later ones included, and
recommends a single latest-period holdout for rows in time order. The fork in
[PabloAlo/autofit](https://github.com/PabloAlo/autofit/tree/time-ordered-folds) adds
`--fold-order time` (`fold_order: "time"` in the MCP tool). Each fold then trains only on the
earlier folds and the negative rows. The change runs through the CLI, MCP, host checks, the
status JSON, the report and the skill text, with tests: the full suite of 1,189 passed on
2026-12-06 (`upstream/fork_tests_2026-12-06.txt`). D3 ran on it. Issue and pull request: see
`upstream/`. A second issue (`upstream/ISSUE_2.md`) asks for a target relative to a column, with
the ceiling repro above.

## Notes on the design

- One session per design and per arm. Autofit's agent is not deterministic, so each row is one
  draw; P3's four years give the spread.
- 365 held-out days give wide intervals. With the table and the notes, three of the four yearly
  intervals lie above zero.
- The historical rows use ERA5 weather of the day itself (perfect prognosis). The nightly job uses
  the forecast, so live errors will be larger than the held-out ones.
- The nightly job uses AirNow's preliminary values; the model was trained on the EPA's final ones.
- RMSE is the session metric because it is Autofit's default for regression. A metric of the job,
  AQI points (P1), spread the CV gain over more days.
- The second round's metric and notes were written by someone who had seen the 2025-26 held-out
  year; P3's other three years were scored after they were fixed. The AQI rescoring of the first
  round's models was computed after the fact.
- No arm had the table without the notes. P2's control shows that most of the 2025 gain comes from
  the forecast itself; in 2021-22 the agent did not use the table, so that year's gain came from the
  other columns.
- P2a was first coded as a search for the word `geoscf`, which every experiment's template contains.
  The count used reads the code; the change was committed before the audit (`39f04b9`), and
  `runs/prereg_v2.json` keeps both counts.
- Eight days have no forecast because their runs are corrupt on NASA's server, and the held-out days
  from January 2026 have none.
- The agent's spend (Autofit's own figure at API prices): 0.82, 0.72 and 0.86 USD
  in the first round, 0.92 for P1, 1.01 for P2 and 4.47 for P3's six sessions. Sessions took 3.0
  to 5.5 minutes.

## Reproduce

```bash
uv venv && uv pip install -e ".[autofit]"         # or install into your Autofit environment
python -m examples.nyc_pm25.prepare                # EPA + Open-Meteo -> data/nyc_pm25.csv
for d in holdout years forward; do
  autofit-gate split data/nyc_pm25.csv --out runs/nyc_pm25 --time-column date \
      --lockbox-start 2025-06-01 --design $d --first-year 2018
  autofit-gate start runs/nyc_pm25 --design $d --target pm25 --context-file examples/nyc_pm25/context.md \
      --metric rmse --max-iterations 15 --model claude-opus-5-5 --max-cost 6 --wait
  autofit-gate audit runs/nyc_pm25 --design $d --target pm25
  autofit-gate decide runs/nyc_pm25 --design $d
done
python -m autofit_gate.report runs/nyc_pm25        # figures and runs/nyc_pm25/summary.json
python -m examples.nyc_pm25.references runs/nyc_pm25   # persistence, climatology, XGBoost, Random Forest
python -m examples.nyc_pm25.study_area             # the map
```

D3 needs the fork's `--fold-order time`: set `AUTOFIT_BIN` to its `autofit`. Needs a TabPFN token
(`TABPFN_TOKEN`) and a Claude Code login.

The second round, P2 (P1 is the same session in `runs/nyc_pm25_aqi` with
`--metric-file examples/nyc_pm25/aqi_mae_metric.py`, and `--gate-metric aqi_mae` for audit and decide):

```bash
python -m examples.nyc_pm25.geoscf download        # optional, about 2,000 requests: tables/geoscf_nyc.csv is in git
python -m examples.nyc_pm25.geoscf table && python -m examples.nyc_pm25.geoscf check
autofit-gate split data/nyc_pm25.csv --out runs/nyc_pm25_geoscf --time-column date \
    --lockbox-start 2025-06-01 --design holdout --first-year 2018
autofit-gate start runs/nyc_pm25_geoscf --design holdout --target pm25 --context-file examples/nyc_pm25/context.md \
    --metric rmse --table geoscf=tables/geoscf_nyc.csv --steer-file examples/nyc_pm25/steer.toml \
    --max-iterations 15 --model claude-opus-5-5 --max-cost 6 --wait
autofit-gate audit runs/nyc_pm25_geoscf --design holdout --target pm25
autofit-gate decide runs/nyc_pm25_geoscf --design holdout   # exit 0: deploys Autofit's model
python -m examples.nyc_pm25.p2_control                     # the control: three TabPFN calls
python -m examples.nyc_pm25.prereg_v2 && python -m examples.nyc_pm25.p2_figure
```

P3, the four held-out years (about 2.4M credits and 4.5 USD of agent):

```bash
python -m examples.nyc_pm25.p3 prepare            # per year: data, splits, context text and table
python -m examples.nyc_pm25.p3 run                # prints the six sessions and their estimate
python -m examples.nyc_pm25.p3 run --approved     # runs them one at a time, with audits and decisions
python -m examples.nyc_pm25.p3 report && python -m examples.nyc_pm25.p3_figure
```

## Files

| Path | What |
|---|---|
| `autofit_gate/` | the gate: `split`, `autofit_cli` (the CLI wrapper), `audit`, `decide`, `report`, `export`, `cli` |
| `examples/nyc_pm25/` | the task: data sources, table builder, Autofit context, nightly job, retrain config, the simple references (`references.py`), the map (`study_area.py`, Natural Earth outlines in `static/`) |
| `prereg/PREREGISTRATION.md`, `prereg/PREREGISTRATION_v2.md` | the plan, committed before the sessions; the second round |
| `autofit_gate/metrics.py`, `examples/nyc_pm25/aqi_mae_metric.py` | the gate's metrics (RMSE, MAE, AQI points); the Autofit metric file |
| `examples/nyc_pm25/prereg_v2.py`, `examples/nyc_pm25/ceiling.py` | the second round's outcomes; the ceiling repro |
| `examples/nyc_pm25/geoscf.py`, `tables/geoscf_nyc.csv`, `tables/geoscf_check.json` | the GEOS-CF forecast table of P2 and its checks |
| `examples/nyc_pm25/steer.toml`, `examples/nyc_pm25/p2_control.py`, `examples/nyc_pm25/p2_figure.py` | P2's steering notes, its control and its figure |
| `runs/nyc_pm25/` | splits, audits (`audit_*/experiments.csv`, `decision.json`), Autofit's session reports and the agent's scripts (`published/`), `summary.json` |
| `runs/nyc_pm25_aqi/`, `runs/nyc_pm25_geoscf/` | P1 and P2, laid out the same way; P2 adds the steering replies and its control (`control/`) |
| `examples/nyc_pm25/p3.py`, `examples/nyc_pm25/p3_figure.py`, `runs/p3/` | P3: the runner, its figure, and the six sessions laid out the same way, with `p3.json` |
| `figures/` | the figures above |
| `deploy/`, `.github/workflows/` | systemd timers and the GitHub Actions workflow |

## Licence and data

Code: Apache-2.0 (`LICENSE`). EPA AQS and AirNow data: US government, public domain. Weather:
Open-Meteo (CC BY 4.0), ERA5 (Copernicus Climate Change Service, Hersbach et al. 2020,
https://doi.org/10.1002/qj.3803). Smoke
forecasts: NASA GMAO's GEOS-CF v1, open data (Keller et al. 2021,
https://doi.org/10.1029/2020MS002413). Map outlines: Natural Earth (public domain).
