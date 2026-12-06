"""Tomorrow's PM2.5 in New York City: the data behind the example task.

History
    EPA AQS pre-generated daily files, parameter 88101 (PM2.5 FRM/FEM), US public domain:
    https://aqs.epa.gov/aqsweb/airdata/download_files.html
Live (the nightly job)
    AirNow daily files, preliminary data, public: https://files.airnowtech.org/airnow/
Weather
    Open-Meteo, CC BY 4.0: the ERA5 archive for the history, the forecast API for tomorrow.

One row per target day D. The features are what is known on the evening of D-1: PM2.5 in the
city and upstate up to D-1, and the weather of D. For the history the weather of D is the ERA5
reanalysis ("perfect prognosis"); the nightly job uses the forecast issued on D-1.
"""
from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

AQS_URL = "https://aqs.epa.gov/aqsweb/airdata/daily_88101_{year}.zip"
AIRNOW_URL = "https://files.airnowtech.org/airnow/{y}/{ymd}/daily_data_v2.dat"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

NY_STATE = "36"
NYC_COUNTIES = {"005", "047", "061", "081", "085"}      # Bronx, Brooklyn, Manhattan, Queens, Staten Island
METRO_COUNTIES = {"059", "087", "103", "119"}           # Nassau, Rockland, Suffolk, Westchester
CENTRAL_PARK = (40.7789, -73.9692)

DAILY_WEATHER = [
    "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean", "precipitation_sum",
    "wind_speed_10m_max", "wind_direction_10m_dominant", "shortwave_radiation_sum",
    "relative_humidity_2m_mean", "pressure_msl_mean", "cloud_cover_mean",
]
SHORT = {
    "temperature_2m_max": "tmax", "temperature_2m_min": "tmin", "temperature_2m_mean": "tmean",
    "precipitation_sum": "precip", "wind_speed_10m_max": "wind_max",
    "wind_direction_10m_dominant": "wind_dir", "shortwave_radiation_sum": "swrad",
    "relative_humidity_2m_mean": "rh", "pressure_msl_mean": "pmsl", "cloud_cover_mean": "cloud",
}


def _get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "autofit-gate (research demo)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def download_aqs(years: list[int], raw_dir: Path) -> list[Path]:
    """The yearly AQS files, kept as downloaded (about 5-10 MB each)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for y in years:
        p = raw_dir / f"daily_88101_{y}.zip"
        if not p.exists():
            p.write_bytes(_get(AQS_URL.format(year=y)))
        out.append(p)
    return out


def ny_sites_from_aqs(zip_path: Path) -> pd.DataFrame:
    """Site-day PM2.5 means for New York State from one yearly AQS file.

    Rows flagged as an excluded exceptional event are dropped (their 'Included' twin stays,
    so wildfire smoke counts); POCs and sample durations of one site and day are averaged.
    """
    cols = ["State Code", "County Code", "Site Num", "POC", "Sample Duration",
            "Date Local", "Event Type", "Arithmetic Mean"]
    parts = []
    with zipfile.ZipFile(zip_path) as z, z.open(z.namelist()[0]) as f:
        for chunk in pd.read_csv(f, usecols=cols, dtype=str, chunksize=500_000):
            chunk = chunk[(chunk["State Code"] == NY_STATE) & (chunk["Event Type"] != "Excluded")]
            if len(chunk):
                parts.append(chunk)
    df = pd.concat(parts, ignore_index=True)
    df["pm25"] = pd.to_numeric(df["Arithmetic Mean"], errors="coerce")
    df = df.drop_duplicates(["County Code", "Site Num", "POC", "Sample Duration", "Date Local"])
    df = (df.groupby(["County Code", "Site Num", "Date Local"], as_index=False)["pm25"].mean()
            .rename(columns={"County Code": "county", "Site Num": "site", "Date Local": "date"}))
    return df


def ny_site_locations(zip_path: Path) -> pd.DataFrame:
    """Coordinates and names of the New York State PM2.5 monitors in one yearly AQS file."""
    cols = ["State Code", "County Code", "Site Num", "Latitude", "Longitude", "Local Site Name", "County Name"]
    parts = []
    with zipfile.ZipFile(zip_path) as z, z.open(z.namelist()[0]) as f:
        for chunk in pd.read_csv(f, usecols=cols, dtype=str, chunksize=500_000):
            chunk = chunk[chunk["State Code"] == NY_STATE]
            if len(chunk):
                parts.append(chunk)
    df = pd.concat(parts, ignore_index=True)
    df = df.groupby(["County Code", "Site Num"], as_index=False).agg(
        lat=("Latitude", "first"), lon=("Longitude", "first"), name=("Local Site Name", "first"),
        county_name=("County Name", "first"), days=("Latitude", "size"))
    df = df.rename(columns={"County Code": "county", "Site Num": "site"})
    df["group"] = np.where((df["county"] == TARGET_SITE[0]) & (df["site"] == TARGET_SITE[1]), "target",
                  np.where(df["county"].isin(NYC_COUNTIES), "city",
                  np.where(df["county"].isin(METRO_COUNTIES), "metro (not used)", "upstate")))
    return df


# The target monitor: Queens College 2 (AQS 36-081-0124), New York City's NCore site, the one
# city monitor with a daily PM2.5 value on every day since 2015 (the borough-wide mean changes
# with the set of monitors that report each day).
TARGET_SITE = ("081", "0124")


def target_and_upstate(sites: pd.DataFrame, target: tuple[str, str] = TARGET_SITE) -> pd.DataFrame:
    """The target monitor's daily PM2.5, and the mean over New York State outside the metro area."""
    s = sites.copy()
    s["date"] = pd.to_datetime(s["date"])
    tgt = s[(s["county"] == target[0]) & (s["site"] == target[1])].groupby("date")["pm25"].mean()
    up = s[~s["county"].isin(NYC_COUNTIES | METRO_COUNTIES)].groupby("date")["pm25"].agg(["mean", "count"])
    out = pd.DataFrame({"pm25": tgt, "upstate": up["mean"], "n_sites_upstate": up["count"]})
    return out.sort_index()


def weather_archive(start: str, end: str, lat: float = CENTRAL_PARK[0],
                    lon: float = CENTRAL_PARK[1]) -> pd.DataFrame:
    """Daily ERA5 weather at Central Park from the Open-Meteo archive."""
    q = (f"{ARCHIVE_URL}?latitude={lat}&longitude={lon}&start_date={start}&end_date={end}"
         f"&daily={','.join(DAILY_WEATHER)}&timezone=America%2FNew_York")
    d = json.loads(_get(q))["daily"]
    w = pd.DataFrame(d).rename(columns={"time": "date", **SHORT})
    w["date"] = pd.to_datetime(w["date"])
    return w.set_index("date")


def weather_forecast(lat: float = CENTRAL_PARK[0], lon: float = CENTRAL_PARK[1]) -> pd.DataFrame:
    """Today's and tomorrow's daily forecast at Central Park (Open-Meteo forecast API)."""
    q = (f"{FORECAST_URL}?latitude={lat}&longitude={lon}&daily={','.join(DAILY_WEATHER)}"
         "&timezone=America%2FNew_York&past_days=7&forecast_days=2")
    d = json.loads(_get(q))["daily"]
    w = pd.DataFrame(d).rename(columns={"time": "date", **SHORT})
    w["date"] = pd.to_datetime(w["date"])
    return w.set_index("date")


def airnow_day(day: pd.Timestamp) -> pd.DataFrame:
    """Site means of one day from AirNow's daily file (PM2.5, preliminary), New York State only."""
    raw = _get(AIRNOW_URL.format(y=day.year, ymd=day.strftime("%Y%m%d"))).decode("latin-1")
    rows = [r.split("|") for r in raw.splitlines() if r]
    df = pd.DataFrame(rows).iloc[:, :8]
    df.columns = ["date", "aqsid", "site_name", "parameter", "units", "value", "hours", "agency"]
    df = df[(df["parameter"] == "PM2.5-24hr") & df["aqsid"].str.startswith(NY_STATE)]
    df["county"] = df["aqsid"].str[2:5]
    df["site"] = df["aqsid"].str[5:9]
    df["pm25"] = pd.to_numeric(df["value"], errors="coerce")
    df["date"] = day.strftime("%Y-%m-%d")
    return df[["county", "site", "date", "pm25"]].dropna()


def model_table(daily: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """One row per target day D: PM2.5 up to D-1, weather of D and D-1, calendar of D."""
    idx = pd.date_range(daily.index.min(), max(daily.index.max(), weather.index.max()), freq="D")
    pm = daily["pm25"].reindex(idx)
    up = daily["upstate"].reindex(idx)
    w = weather.reindex(idx)
    t = pd.DataFrame(index=idx)
    t["pm25"] = pm                                   # the target: the day's mean at the target monitor
    for k in range(1, 8):
        t[f"pm_lag{k}"] = pm.shift(k)
    t["pm_mean7"] = pm.shift(1).rolling(7, min_periods=5).mean()
    t["pm_max7"] = pm.shift(1).rolling(7, min_periods=5).max()
    t["pm_mean28"] = pm.shift(1).rolling(28, min_periods=20).mean()
    t["upstate_lag1"] = up.shift(1)
    t["upstate_lag2"] = up.shift(2)
    for c in ["tmax", "tmin", "tmean", "precip", "wind_max", "swrad", "rh", "pmsl", "cloud"]:
        t[c] = w[c]
    rad = np.deg2rad(w["wind_dir"])
    t["wind_dir_sin"], t["wind_dir_cos"] = np.sin(rad), np.cos(rad)
    for c in ["tmax", "precip", "wind_max"]:
        t[f"{c}_lag1"] = w[c].shift(1)
    t["dow"] = idx.dayofweek
    doy = idx.dayofyear
    t["doy_sin"], t["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    t.index.name = "date"
    return t.reset_index()
