"""Build the daily modeling table from the raw incident log.

One zero-filled row per calendar date (222 days genuinely had no incidents).
Grouped on report_date, which parses clean; date_occurred has 52 unparseable
values and backdated reports to 1986.

Joins the event calendar as known-future covariates, falling back to calendar
proxies if events.csv is absent so the real file can drop in later.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import load_config, set_seeds

# Four buckets partitioning all 74 crime types. Per-category daily forecasting
# is infeasible here (Theft, the densest, is 0.70/day), so the target is the
# daily total and these are descriptive only. Violent offenses fold into
# `other`: Assault is ~0.04/day, which would be an all-zero series.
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


def normalize_crime_type(s: pd.Series) -> pd.Series:
    """Collapse whitespace runs and trim.

    One label ('Check on the  Welfare') has a double space. No two raw labels
    collapse onto each other, so this canonicalizes spelling rather than
    merging categories -- 74 types either way. Kept because the site's labels
    are hand-entered.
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

    # Absent days are true zeros, not missing data.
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

    # Academic term flags (is_fall_term, is_spring_term, is_summer_session,
    # is_in_semester, is_break) are now set in attach_academic_calendar(),
    # from the precise provost-calendar-derived table, not approximated here.

    # Explicit level shift plus a recovery ramp, so the 2020 collapse and the
    # gradual return to baseline are separable.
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

    Returns (frame, mode): 'calendar' if events.csv was joined, 'proxy' if the
    fallback was used. Column names are identical either way.
    """
    d = daily["date"]

    # Always computed: serves as both fallback and an extra feature.
    daily["is_fall_saturday"] = (
        (daily["day_of_week"] == 5) & d.dt.month.isin([9, 10, 11])
    ).astype(int)

    event_cols = ["ev_football", "ev_move_in", "ev_commencement", "ev_any"]
    path = Path(events_csv)

    if not path.exists():
        print(f"  [events] {path.name} not found -- using calendar proxies")
        # Fall Saturday stands in for a game day. The other types have no
        # defensible proxy, so they stay zero rather than being invented.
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


# Academic-period labels that represent a break (no classes in session).
# Used to derive is_break precisely from the joined calendar table, rather
# than the old month/day approximation.
BREAK_LABELS = {
    "winter_break", "summer_break", "spring_break",
    "thanksgiving_break", "fall_break",
}


def attach_academic_calendar(daily: pd.DataFrame, calendar_csv: Path) -> tuple[pd.DataFrame, str]:
    """Left-join the precise academic calendar as known-future covariates.

    The semester calendar is published a year+ in advance, same category as
    the event calendar (known future, not observed). Replaces the hardcoded
    month/day term windows that used to live in add_calendar_features() --
    those were accurate to about a week; this is exact, sourced from
    provost.umd.edu/calendar (2019 on) and the archived pre-2019 pages.

    Adds:
      academic_period  -- raw categorical (in_session, finals_fall, etc.),
                           the actual known-future feature for TFT
      term              -- fall/winter/spring/summer, covering every day
      is_fall_term, is_spring_term, is_summer_session, is_winter_term
                        -- one-hot versions of `term`, for the baselines
                           and for readability
      is_in_semester    -- fall or spring AND not on a break day (finals/
                           reading days count as in-semester; breaks don't)
      is_break          -- academic_period is one of the break labels
    """
    if not calendar_csv.exists():
        print(f"  [calendar] {calendar_csv.name} not found -- academic term flags unavailable")
        daily["academic_period"] = "unknown"
        daily["term"] = "unknown"
        for col in ["is_fall_term", "is_spring_term", "is_summer_session",
                    "is_winter_term", "is_in_semester", "is_break"]:
            daily[col] = 0
        return daily, "absent"

    cal = pd.read_csv(calendar_csv, parse_dates=["date"])
    daily = daily.merge(cal[["date", "academic_period", "term"]], on="date", how="left")

    n_missing = int(daily["term"].isna().sum())
    if n_missing:
        print(f"  [calendar] {n_missing} days not covered by the calendar table "
              f"(outside 2017-08-27 to 2026-07-31) -- left as NaN")

    daily["is_fall_term"] = (daily["term"] == "fall").astype(int)
    daily["is_spring_term"] = (daily["term"] == "spring").astype(int)
    daily["is_summer_session"] = (daily["term"] == "summer").astype(int)
    daily["is_winter_term"] = (daily["term"] == "winter").astype(int)

    daily["is_break"] = daily["academic_period"].isin(BREAK_LABELS).astype(int)
    daily["is_in_semester"] = (
        daily["term"].isin(["fall", "spring"]) & ~daily["is_break"].astype(bool)
    ).astype(int)

    print(f"  [calendar] joined {calendar_csv.name} "
          f"({daily['academic_period'].nunique()} academic_period labels, "
          f"{daily['term'].nunique()} terms)")
    return daily, "calendar"


WEATHER_COLUMNS = ["temp_max_f", "temp_min_f", "temp_mean_f",
                   "precip_in", "snowfall_in", "wind_max_mph"]


def attach_weather(daily: pd.DataFrame, weather_csv: Path) -> tuple[pd.DataFrame, str]:
    """Left-join daily weather as past-observed covariates.

    Observed, not known-future: at inference a forecast would substitute. Only
    the calendar is genuinely knowable in advance, and keeping that line clean
    is what makes the event comparison meaningful.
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
    # Rain and cold are the plausible suppressors of outdoor activity.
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
    calendar_csv = Path(dcfg["raw_csv"]).parent / "umd_academic_calendar.csv"
    daily, cal_mode = attach_academic_calendar(daily, calendar_csv)

    out = Path(dcfg["daily_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out, index=False)

    span = f"{daily['date'].min():%Y-%m-%d} to {daily['date'].max():%Y-%m-%d}"
    print(f"\nWrote {out} -- {len(daily):,} days ({span})")
    print(f"  events: {mode}, weather: {wx_mode}, calendar: {cal_mode}, {daily.shape[1]} columns")
    print(f"  mean {daily.total_incidents.mean():.2f}/day, "
          f"median {daily.total_incidents.median():.0f}, "
          f"max {daily.total_incidents.max()}, "
          f"{int((daily.total_incidents == 0).sum())} zero days")

    # Sanity-check the effect the project rests on.
    if daily["ev_football"].sum() > 0:
        on = daily.loc[daily.ev_football == 1, "total_incidents"].mean()
        off = daily.loc[daily.ev_football == 0, "total_incidents"].mean()
        n = int(daily.ev_football.sum())
        print(f"  home football days (n={n}): {on:.2f}/day vs {off:.2f} otherwise "
              f"({(on / off - 1) * 100:+.0f}%)")

    if daily["is_in_semester"].sum() > 0:
        on = daily.loc[daily.is_in_semester == 1, "total_incidents"].mean()
        off = daily.loc[daily.is_in_semester == 0, "total_incidents"].mean()
        print(f"  in-semester days: {on:.2f}/day vs {off:.2f} on break/summer "
              f"({(on / off - 1) * 100:+.0f}%)")


if __name__ == "__main__":
    main()