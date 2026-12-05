"""Build the example table: tomorrow's PM2.5 at Queens College, New York City.

    python -m examples.nyc_pm25.prepare            # writes data/nyc_pm25.csv

Downloads the yearly EPA AQS files (2015-2026, ~80 MB in all, kept in data/raw/aqs/), keeps the
New York State monitors (data/raw/aqs_ny_site_daily_pm25.csv), adds the ERA5 daily weather at
Central Park from Open-Meteo (data/raw/weather_central_park.csv) and writes one row per day.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .sources import download_aqs, model_table, ny_sites_from_aqs, target_and_upstate, weather_archive

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
YEARS = list(range(2015, 2027))


def main() -> None:
    sites_csv = RAW / "aqs_ny_site_daily_pm25.csv"
    if not sites_csv.exists():
        zips = download_aqs(YEARS, RAW / "aqs")
        sites = pd.concat([ny_sites_from_aqs(z) for z in zips], ignore_index=True)
        sites.to_csv(sites_csv, index=False)
    sites = pd.read_csv(sites_csv, dtype={"county": str, "site": str})
    daily = target_and_upstate(sites)
    weather_csv = RAW / "weather_central_park.csv"
    if not weather_csv.exists():
        start, end = daily.index.min().date().isoformat(), daily.index.max().date().isoformat()
        weather_archive(start, end).to_csv(weather_csv)
    weather = pd.read_csv(weather_csv, parse_dates=["date"]).set_index("date")
    table = model_table(daily, weather)
    table = table[table["date"] >= "2015-02-01"]          # 28 days of history for the lags
    table = table.dropna(subset=["pm25", "pm_lag1"])       # a target and yesterday's value
    table["date"] = table["date"].dt.strftime("%Y-%m-%d")
    out = ROOT / "data" / "nyc_pm25.csv"
    table.to_csv(out, index=False, float_format="%.4g")
    print(f"{out}: {len(table):,} days, {table['date'].min()} to {table['date'].max()}, "
          f"{table.shape[1]} columns")


if __name__ == "__main__":
    main()
