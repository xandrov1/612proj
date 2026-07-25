"""
Fetch daily weather for College Park, MD as past-observed covariates.

Source note (important for the writeup): the proposal named NOAA's Climate Data
Online for station KCGS (College Park Airport). NOAA CDO requires a per-user API
token that cannot be committed to a shared repo without leaking a credential,
which would break the "grader clones and runs one line" requirement. We
therefore pull the equivalent daily series from the Open-Meteo Historical
Weather API, which is keyless, and which serves ERA5 reanalysis interpolated to
a coordinate. Coordinates are those of College Park Airport (KCGS), so the
series is the same location the proposal specified, from a different provider.

Reanalysis is appropriate here: we need a consistent daily record over nine
years, and ERA5 has no station-outage gaps. Weather enters the model as a
past-observed covariate; at true inference time a forecast would stand in,
exactly as the proposal describes.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import load_config

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
# College Park Airport (KCGS) -- the station named in the proposal.
KCGS_LAT, KCGS_LON = 38.9806, -76.9222
DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "snowfall_sum",
    "wind_speed_10m_max",
]


def fetch_daily_weather(start: str, end: str) -> pd.DataFrame:
    params = {
        "latitude": KCGS_LAT,
        "longitude": KCGS_LON,
        "start_date": start,
        "end_date": end,
        "daily": ",".join(DAILY_VARS),
        "timezone": "America/New_York",
        "temperature_unit": "fahrenheit",
        "precipitation_unit": "inch",
    }
    resp = requests.get(ARCHIVE_URL, params=params, timeout=60)
    resp.raise_for_status()
    daily = resp.json()["daily"]

    df = pd.DataFrame(daily).rename(columns={"time": "date"})
    df["date"] = pd.to_datetime(df["date"])
    return df.rename(columns={
        "temperature_2m_max": "temp_max_f",
        "temperature_2m_min": "temp_min_f",
        "temperature_2m_mean": "temp_mean_f",
        "precipitation_sum": "precip_in",
        "snowfall_sum": "snowfall_in",
        "wind_speed_10m_max": "wind_max_mph",
    })


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    raw = pd.read_csv(cfg["data"]["raw_csv"])
    dates = pd.to_datetime(
        raw[cfg["data"]["date_column"]].astype(str).str.split(" - ").str[0].str.strip(),
        format="%m/%d/%Y", errors="coerce",
    ).dropna()
    start, end = dates.min().strftime("%Y-%m-%d"), dates.max().strftime("%Y-%m-%d")

    print(f"Fetching KCGS daily weather {start} -> {end}")
    wx = fetch_daily_weather(start, end)

    out = Path(cfg["data"]["raw_csv"]).parent / "weather_daily.csv"
    wx.to_csv(out, index=False)
    missing = int(wx[["temp_mean_f", "precip_in"]].isna().sum().sum())
    print(f"Wrote {out} -- {len(wx):,} days, {missing} missing values")
    print(wx.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
