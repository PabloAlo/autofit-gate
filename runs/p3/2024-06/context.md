Each row is one day D at the Queens College air-quality monitor in New York City (EPA AQS site 36-081-0124). The target `pm25` is that day's mean PM2.5 in µg/m³. The model will run every evening to forecast the next day, so every feature is known on the evening before D:

- `pm_lag1` ... `pm_lag7`: the monitor's daily means 1 to 7 days before D; `pm_mean7`, `pm_max7` and `pm_mean28` summarise the days before D.
- `upstate_lag1`, `upstate_lag2`: the mean PM2.5 of the New York State monitors outside the New York City metro area, 1 and 2 days before D.
- Weather of day D (ERA5 at Central Park; in production, the forecast issued the evening before): `tmax`, `tmin`, `tmean` (°C), `precip` (mm), `wind_max` (km/h), `wind_dir_sin` and `wind_dir_cos` (dominant wind direction), `swrad` (MJ/m²), `rh` (%), `pmsl` (hPa), `cloud` (%). `tmax_lag1`, `precip_lag1` and `wind_max_lag1` are those of D-1.
- `dow`: day of the week (0 = Monday); `doy_sin`, `doy_cos`: the season; `date`: day D.

The rows are in time order and the model will predict days that come after all of them. In June 2023, smoke from Canadian wildfires reached the city: daily means up to about 200 µg/m³, far above any other day in these years. Smoke arrives from the north, and the upstate monitors often see it first.
