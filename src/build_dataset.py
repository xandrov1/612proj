"""
Stage 2/3: turn the raw incident log into a daily modeling table.

One row per calendar date over the full scraped span, zero-filled on days with
no incidents (199 such days in the 2019-2026 pull, so they are real zeros, not
missing data). Grouping is on `report_date`, which parses 100% clean;
`date_occurred` is dirty (52 unparseable values, backdated reports to 1986).

Also left-joins the campus event calendar as known-future covariates. If
`data/events.csv` is absent, the event columns fall back to calendar-derived
proxies and the table records which mode was used, so the real file can be
dropped in later and the pipeline rerun with no code change.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import load_config, set_seeds

# ---------------------------------------------------------------------------
# Crime type buckets
# ---------------------------------------------------------------------------
# Four coarse buckets, chosen to partition all 72 normalized crime types.
# Per-category daily forecasting is infeasible at this volume (Theft is the
# densest single type at 0.70/day, and everything below rank 10 is under
# 0.1/day), so the modeling target is the daily total and these buckets are
# reported as secondary series only.
#
# Violent/person offenses are deliberately folded into `other` rather than
# given their own bucket: Assault runs ~0.04/day and Robbery ~0.002/day, far
# below daily forecastable resolution. Splitting them out would produce an
# almost-always-zero series.
BUCKET_RULES = {
    "medical_welfare": [
        "Injured/Sick Person", "Emergency Petition", "Check on the Welfare",
        "Overdose", "Suicide", "Death Investigation", "Injured Officer",
        "Pedestrian Struck",
    ],
    "property": [
        "Theft", "Vandalism", "Damage to State Property", "Theft from Auto",
        "Burglary", "Fraud", "Stolen Motor Vehicle", "Recovered Stolen Property",
        "Recovered Stolen Motor Vehicle", "Damaged Property", "Lost Property",
        "Dept Property Damage/Loss", "Found/Recovered Property",
        "Identity Theft", "Embezzlement", "Vehicle Tampering", "Extortion",
    ],
    "alcohol_drug": [
        "DWI/DUI", "CDS Violation", "Alcohol Violation",
    ],
}
RESIDUAL_BUCKET = "other"
BUCKET_COLUMNS = list(BUCKET_RULES) + [RESIDUAL_BUCKET]

# ---------------------------------------------------------------------------
# Academic calendar
# ---------------------------------------------------------------------------
# Approximate UMD term boundaries by (month, day). These are proxies, not
# registrar-published dates -- they are accurate to within about a week and are
# used only as coarse regime flags. The brief's verified figures show the
# in-semester effect is large enough (5.75 vs 3.17 incidents/day) that
# week-level boundary error does not threaten the signal.
FALL_START, FALL_END = (8, 25), (12, 20)
SPRING_START, SPRING_END = (1, 25), (5, 20)
SUMMER_START, SUMMER_END = (5, 21), (8, 24)


def _between(dates: pd.Series, start, end) -> pd.Series:
    """True where (month, day) falls in [start, end] within the same year."""
    md = list(zip(dates.dt.month, dates.dt.day))
    return pd.Series([start <= x <= end for x in md], index=dates.index)


def normalize_crime_type(s: pd.Series) -> pd.Series:
    """Collapse internal whitespace runs and trim.

    The raw log contains irregular whitespace -- in the 2017-2026 pull exactly
    one label, 'Check on the  Welfare', carries a double space. Verified: no
    two raw labels collapse onto each other, so this canonicalizes spelling
    (74 types before and after) rather than merging distinct categories. It is
    kept because the site's labels are hand-entered and a future pull could
    introduce a true single/double-spaced pair.
    """
    return s.fillna("Unknown").str.strip().str.replace(r"\s+", " ", regex=True)


def assign_bucket(crime_type: str) -> str:
    for bucket, members in BUCKET_RULES.items():
        if crime_type in members:
            return bucket
    return RESIDUAL_BUCKET


def load_incidents(raw_csv: str, date_column: str) -> pd.DataFrame:
    """Read the raw log, normalize crime types, and parse the modeling date."""
    df = pd.read_csv(raw_csv)
    df["crime_type"] = normalize_crime_type(df["crime_type"])

    # report_date looks like '01/01/2019 - 00:01'; take the date half.
    date_part = df[date_column].astype(str).str.split(" - ").str[0].str.strip()
    df["date"] = pd.to_datetime(date_part, format="%m/%d/%Y", errors="coerce")

    n_bad = int(df["date"].isna().sum())
    if n_bad:
        print(f"  [warn] dropped {n_bad} rows with unparseable {date_column}")
        df = df.dropna(subset=["date"])

    df["bucket"] = df["crime_type"].map(assign_bucket)
    return df


def build_daily_frame(incidents: pd.DataFrame) -> pd.DataFrame:
    """Aggregate to one zero-filled row per calendar date."""
    totals = incidents.groupby("date").size().rename("total_incidents")

    buckets = (
        incidents.pivot_table(index="date", columns="bucket", aggfunc="size", fill_value=0)
        .reindex(columns=BUCKET_COLUMNS, fill_value=0)
    )

    # Reindex onto a gap-free daily calendar; absent days are true zeros.
    full_index = pd.date_range(totals.index.min(), totals.index.max(), freq="D")
    daily = (
        pd.concat([totals, buckets], axis=1)
        .reindex(full_index, fill_value=0)
        .rename_axis("date")
        .reset_index()
    )
    daily[["total_incidents"] + BUCKET_COLUMNS] = (
        daily[["total_incidents"] + BUCKET_COLUMNS].astype(int)
    )
    return daily


def add_calendar_features(daily: pd.DataFrame, covid_start, covid_end) -> pd.DataFrame:
    d = daily["date"]
    daily["day_of_week"] = d.dt.dayofweek           # Monday=0
    daily["month"] = d.dt.month
    daily["year"] = d.dt.year
    daily["day_of_year"] = d.dt.dayofyear
    daily["week_of_year"] = d.dt.isocalendar().week.astype(int)
    daily["is_weekend"] = (daily["day_of_week"] >= 5).astype(int)

    # Academic term regime flags (approximate; see module comment).
    in_fall = _between(d, FALL_START, FALL_END)
    in_spring = _between(d, SPRING_START, SPRING_END)
    in_summer = _between(d, SUMMER_START, SUMMER_END)
    daily["is_fall_term"] = in_fall.astype(int)
    daily["is_spring_term"] = in_spring.astype(int)
    daily["is_summer_session"] = in_summer.astype(int)
    daily["is_in_semester"] = (in_fall | in_spring).astype(int)
    daily["is_break"] = (~(in_fall | in_spring | in_summer)).astype(int)

    # COVID as an explicit level shift, plus a slow recovery ramp so the model
    # can separate the 2020 collapse from the gradual return to baseline.
    covid_start = pd.Timestamp(covid_start)
    covid_end = pd.Timestamp(covid_end)
    daily["is_covid"] = ((d >= covid_start) & (d <= covid_end)).astype(int)
    days_since = (d - covid_start).dt.days
    daily["covid_recovery"] = np.clip(
        days_since / max((covid_end - covid_start).days, 1), 0, 1
    ).where(d >= covid_start, 0.0)

    daily["time_idx"] = np.arange(len(daily), dtype=int)
    return daily


def attach_events(daily: pd.DataFrame, events_csv: str) -> tuple[pd.DataFrame, str]:
    """Left-join the event calendar as known-future binary features.

    Returns (frame, mode) where mode is 'calendar' when a real events.csv was
    joined and 'proxy' when the fallback was used. Event columns are always
    present with the same names either way, so downstream stages are identical.
    """
    d = daily["date"]

    # Proxy always computed: it is both the fallback and a useful extra feature.
    # Fall Saturdays average 7.62 incidents vs 4.33 on all other days (+76%),
    # which is the effect a real home-game calendar should sharpen.
    daily["is_fall_saturday"] = (
        (daily["day_of_week"] == 5) & d.dt.month.isin([9, 10, 11])
    ).astype(int)

    event_cols = ["ev_football", "ev_move_in", "ev_commencement", "ev_any"]
    path = Path(events_csv)

    if not path.exists():
        print(f"  [events] {path.name} not found -- using calendar proxies")
        # Fall Saturday stands in for a home football game; the other event
        # types have no defensible proxy and stay zero rather than invented.
        daily["ev_football"] = daily["is_fall_saturday"]
        daily["ev_move_in"] = 0
        daily["ev_commencement"] = 0
        daily["ev_any"] = daily["ev_football"]
        daily["event_source"] = "proxy"
        return daily, "proxy"

    events = pd.read_csv(path)
    events["date"] = pd.to_datetime(events["date"], errors="coerce")
    events = events.dropna(subset=["date"])
    events["event_type"] = (
        events["event_type"].astype(str).str.strip().str.lower().str.replace(r"\s+", "_", regex=True)
    )

    # One binary column per known event type, aligned to our schema.
    type_map = {
        "football": "ev_football",
        "home_football": "ev_football",
        "move_in": "ev_move_in",
        "movein": "ev_move_in",
        "commencement": "ev_commencement",
        "graduation": "ev_commencement",
    }
    for col in event_cols:
        daily[col] = 0
    unmapped = set()
    for _, row in events.iterrows():
        col = type_map.get(row["event_type"])
        if col is None:
            unmapped.add(row["event_type"])
            continue
        daily.loc[daily["date"] == row["date"], col] = 1
    if unmapped:
        print(f"  [events] ignored unrecognized event types: {sorted(unmapped)}")

    daily["ev_any"] = daily[["ev_football", "ev_move_in", "ev_commencement"]].max(axis=1)
    daily["event_source"] = "calendar"
    n = {c: int(daily[c].sum()) for c in event_cols}
    print(f"  [events] joined {path.name}: {n}")
    return daily, "calendar"


WEATHER_COLUMNS = ["temp_max_f", "temp_min_f", "temp_mean_f",
                   "precip_in", "snowfall_in", "wind_max_mph"]


def attach_weather(daily: pd.DataFrame, weather_csv: Path) -> tuple[pd.DataFrame, str]:
    """Left-join daily weather as past-observed covariates.

    Weather is *observed*, not known-future: at true inference time a forecast
    would substitute, as the proposal describes. Keeping it out of the
    known-future block is what makes the event-calendar comparison honest --
    only the calendar is genuinely knowable in advance.
    """
    if not weather_csv.exists():
        print(f"  [weather] {weather_csv.name} not found -- continuing without it")
        for c in WEATHER_COLUMNS:
            daily[c] = 0.0
        daily["has_weather"] = 0
        return daily, "absent"

    wx = pd.read_csv(weather_csv, parse_dates=["date"])
    daily = daily.merge(wx[["date"] + WEATHER_COLUMNS], on="date", how="left")

    n_missing = int(daily[WEATHER_COLUMNS].isna().any(axis=1).sum())
    if n_missing:
        print(f"  [weather] {n_missing} days missing; forward/back filling")
        daily[WEATHER_COLUMNS] = daily[WEATHER_COLUMNS].ffill().bfill()
    daily["has_weather"] = 1
    # Derived flags: precipitation and cold are the plausible mechanisms for
    # suppressing outdoor activity, so give the model them directly.
    daily["is_rainy"] = (daily["precip_in"] > 0.1).astype(int)
    daily["is_freezing"] = (daily["temp_min_f"] < 32).astype(int)
    print(f"  [weather] joined {weather_csv.name} ({len(WEATHER_COLUMNS)} columns)")
    return daily, "joined"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seeds(cfg["seed"])
    dcfg = cfg["data"]

    print(f"Reading {dcfg['raw_csv']}")
    incidents = load_incidents(dcfg["raw_csv"], dcfg["date_column"])
    print(f"  {len(incidents):,} incidents, "
          f"{incidents['crime_type'].nunique()} normalized crime types")

    daily = build_daily_frame(incidents)
    daily = add_calendar_features(daily, dcfg["covid_start"], dcfg["covid_end"])
    daily, mode = attach_events(daily, dcfg["events_csv"])
    weather_csv = Path(dcfg["raw_csv"]).parent / "weather_daily.csv"
    daily, wx_mode = attach_weather(daily, weather_csv)

    out = Path(dcfg["daily_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out, index=False)

    span = f"{daily['date'].min():%Y-%m-%d} to {daily['date'].max():%Y-%m-%d}"
    print(f"\nWrote {out} -- {len(daily):,} days ({span})")
    print(f"  events: {mode}, weather: {wx_mode}, {daily.shape[1]} columns")
    print(f"  mean {daily.total_incidents.mean():.2f}/day, "
          f"median {daily.total_incidents.median():.0f}, "
          f"max {daily.total_incidents.max()}, "
          f"{int((daily.total_incidents == 0).sum())} zero days")

    # Sanity check the effect the whole project rests on.
    if daily["ev_football"].sum() > 0:
        on = daily.loc[daily.ev_football == 1, "total_incidents"].mean()
        off = daily.loc[daily.ev_football == 0, "total_incidents"].mean()
        n = int(daily.ev_football.sum())
        print(f"  home football days (n={n}): {on:.2f}/day vs {off:.2f} otherwise "
              f"({(on / off - 1) * 100:+.0f}%)")


if __name__ == "__main__":
    main()
