"""
Build a daily academic_period backbone for UMD College Park, 2017-08-27 to 2026-07-31.

Source: https://provost.umd.edu/calendar and https://provost.umd.edu/calendar/archived
(Fall-to-Summer academic year blocks, hand-transcribed from the fetched pages)

Label precedence: the LAST day of a range keeps the range's own label (e.g. last
day of finals = "finals_fall", not "break") -- ranges below are entered as the
exact [start, end] inclusive dates as published, so no extra precedence logic
is needed at build time.
"""

import pandas as pd
from datetime import date, timedelta

periods = [

    # ---- Spring/Summer 2017 (backfill for the Jan-Aug 2017 gap) ----
    ("2017-01-01", "2017-01-02", "winter_break"),  # tail of Dec 2016, before data range but needed for continuity
    ("2017-01-03", "2017-01-23", "winter_term"),
    ("2017-01-16", "2017-01-16", "mlk_day"),
    ("2017-01-24", "2017-01-24", "winter_break"),
    ("2017-01-25", "2017-01-25", "first_day_spring"),
    ("2017-03-19", "2017-03-26", "spring_break"),
    ("2017-05-12", "2017-05-12", "reading_day"),
    ("2017-05-13", "2017-05-19", "finals_spring"),
    ("2017-05-20", "2017-05-29", "summer_break"),
    ("2017-05-30", "2017-06-16", "summer_i"),
    ("2017-06-17", "2017-06-18", "summer_break"),
    ("2017-06-19", "2017-07-07", "summer_i"),
    ("2017-07-04", "2017-07-04", "independence_day"),
    ("2017-07-08", "2017-07-09", "summer_break"),
    ("2017-07-10", "2017-07-28", "summer_ii"),
    ("2017-07-29", "2017-07-30", "summer_break"),
    ("2017-07-31", "2017-08-18", "summer_ii"),

    # ---- Fall 2017 - Summer 2018 ----
    ("2017-08-19", "2017-08-27", "summer_break"),  
    ("2017-08-28", "2017-08-28", "first_day_fall"),
    ("2017-09-04", "2017-09-04", "labor_day"),
    ("2017-11-22", "2017-11-26", "thanksgiving_break"),
    ("2017-12-12", "2017-12-12", "reading_day"),
    ("2017-12-13", "2017-12-19", "finals_fall"),
    ("2017-12-20", "2018-01-01", "winter_break"),
    ("2018-01-02", "2018-01-22", "winter_term"),
    ("2018-01-15", "2018-01-15", "mlk_day"),
    ("2018-01-23", "2018-01-23", "winter_break"),
    ("2018-01-24", "2018-01-24", "first_day_spring"),
    ("2018-03-18", "2018-03-25", "spring_break"),
    ("2018-05-11", "2018-05-11", "reading_day"),
    ("2018-05-12", "2018-05-18", "finals_spring"),
    ("2018-05-19", "2018-05-28", "summer_break"),
    ("2018-05-29", "2018-07-06", "summer_i"),
    ("2018-07-04", "2018-07-04", "independence_day"),
    ("2018-07-07", "2018-07-08", "summer_break"),
    ("2018-07-09", "2018-08-17", "summer_ii"),

    # ---- Fall 2018 - Summer 2019 ----
    ("2018-08-18", "2018-08-26", "summer_break"),  # gap filled
    ("2018-08-27", "2018-08-27", "first_day_fall"),
    ("2018-09-03", "2018-09-03", "labor_day"),
    ("2018-11-21", "2018-11-25", "thanksgiving_break"),
    ("2018-12-10", "2018-12-10", "reading_day"),
    ("2018-12-11", "2018-12-18", "finals_fall"),
    ("2018-12-19", "2019-01-01", "winter_break"),
    ("2019-01-02", "2019-01-22", "winter_term"),
    ("2019-01-21", "2019-01-21", "mlk_day"),
    ("2019-01-23", "2019-01-27", "winter_break"),
    ("2019-01-28", "2019-01-28", "first_day_spring"),
    ("2019-03-17", "2019-03-24", "spring_break"),
    ("2019-05-15", "2019-05-15", "reading_day"),
    ("2019-05-16", "2019-05-22", "finals_spring"),
    ("2019-05-23", "2019-05-27", "summer_break"),
    ("2019-05-28", "2019-07-05", "summer_i"),
    ("2019-07-04", "2019-07-04", "independence_day"),
    ("2019-07-06", "2019-07-07", "summer_break"),
    ("2019-07-08", "2019-08-16", "summer_ii"),

    # ---- Fall 2019 - Summer 2020 ----
    ("2019-08-17", "2019-08-25", "summer_break"),  # gap filled
    ("2019-08-26", "2019-08-26", "first_day_fall"),
    ("2019-09-02", "2019-09-02", "labor_day"),
    ("2019-11-27", "2019-12-01", "thanksgiving_break"),
    ("2019-12-10", "2019-12-10", "reading_day"),
    ("2019-12-11", "2019-12-17", "finals_fall"),
    ("2019-12-18", "2020-01-01", "winter_break"),
    ("2020-01-02", "2020-01-22", "winter_term"),
    ("2020-01-20", "2020-01-20", "mlk_day"),
    ("2020-01-23", "2020-01-26", "winter_break"),
    ("2020-01-27", "2020-01-27", "first_day_spring"),
    ("2020-03-15", "2020-03-22", "spring_break"),
    ("2020-05-13", "2020-05-13", "reading_day"),
    ("2020-05-14", "2020-05-20", "finals_spring"),
    ("2020-05-21", "2020-05-31", "summer_break"),
    ("2020-06-01", "2020-06-19", "summer_i"),
    ("2020-06-20", "2020-06-21", "summer_break"),
    ("2020-06-22", "2020-07-10", "summer_i"),
    ("2020-07-03", "2020-07-03", "independence_day"),
    ("2020-07-11", "2020-07-12", "summer_break"),
    ("2020-07-13", "2020-08-21", "summer_ii"),

    # ---- Fall 2020 - Spring 2021 ----
    ("2020-08-22", "2020-08-30", "summer_break"),
    ("2020-08-31", "2020-08-31", "first_day_fall"),
    ("2020-09-07", "2020-09-07", "labor_day"),
    ("2020-11-25", "2020-11-29", "thanksgiving_break"),
    ("2020-12-15", "2020-12-15", "reading_day"),
    ("2020-12-16", "2020-12-22", "finals_fall"),
    ("2020-12-23", "2021-01-03", "winter_break"),
    ("2021-01-04", "2021-01-22", "winter_term"),
    ("2021-01-18", "2021-01-18", "mlk_day"),
    ("2021-01-23", "2021-01-24", "winter_break"),
    ("2021-01-25", "2021-01-25", "first_day_spring"),
    ("2021-03-14", "2021-03-21", "spring_break"),
    ("2021-05-12", "2021-05-12", "reading_day"),
    ("2021-05-13", "2021-05-19", "finals_spring"),
    ("2021-05-20", "2021-05-31", "summer_break"),
    ("2021-06-01", "2021-07-05", "summer_i"),
    ("2021-07-05", "2021-07-05", "independence_day"),
    ("2021-07-06", "2021-07-11", "summer_break"),
    ("2021-07-12", "2021-08-20", "summer_ii"),

    # ---- Fall 2021 - Spring 2022 ----
    ("2021-08-21", "2021-08-29", "summer_break"),
    ("2021-08-30", "2021-08-30", "first_day_fall"),
    ("2021-09-06", "2021-09-06", "labor_day"),
    ("2021-11-24", "2021-11-28", "thanksgiving_break"),
    ("2021-12-14", "2021-12-14", "reading_day"),
    ("2021-12-15", "2021-12-21", "finals_fall"),
    ("2021-12-22", "2022-01-02", "winter_break"),
    ("2022-01-03", "2022-01-21", "winter_term"),
    ("2022-01-17", "2022-01-17", "mlk_day"),
    ("2022-01-22", "2022-01-23", "winter_break"),
    ("2022-01-24", "2022-01-24", "first_day_spring"),
    ("2022-03-20", "2022-03-27", "spring_break"),
    ("2022-05-11", "2022-05-11", "reading_day"),
    ("2022-05-12", "2022-05-18", "finals_spring"),
    ("2022-05-19", "2022-05-30", "summer_break"),
    ("2022-05-31", "2022-07-08", "summer_i"),
    ("2022-06-20", "2022-06-20", "juneteenth"),
    ("2022-07-04", "2022-07-04", "independence_day"),
    ("2022-07-09", "2022-07-10", "summer_break"),
    ("2022-07-11", "2022-08-19", "summer_ii"),

    # ---- Fall 2022 - Spring 2023 ----
    ("2022-08-20", "2022-08-28", "summer_break"),  # gap filled
    ("2022-08-29", "2022-08-29", "first_day_fall"),  # not explicitly listed, approx (day before Labor Day week)
    ("2022-09-05", "2022-09-05", "labor_day"),
    ("2022-11-23", "2022-11-27", "thanksgiving_break"),
    ("2022-12-13", "2022-12-13", "reading_day"),
    ("2022-12-14", "2022-12-20", "finals_fall"),
    ("2022-12-21", "2023-01-02", "winter_break"),
    ("2023-01-03", "2023-01-23", "winter_term"),
    ("2023-01-16", "2023-01-16", "mlk_day"),
    ("2023-01-24", "2023-01-24", "first_day_spring"),
    ("2023-03-19", "2023-03-26", "spring_break"),
    ("2023-05-12", "2023-05-12", "reading_day"),
    ("2023-05-13", "2023-05-19", "finals_spring"),
    ("2023-05-20", "2023-05-29", "summer_break"),
    ("2023-05-30", "2023-07-07", "summer_i"),
    ("2023-06-19", "2023-06-19", "juneteenth"),
    ("2023-07-04", "2023-07-04", "independence_day"),
    ("2023-07-08", "2023-07-09", "summer_break"),
    ("2023-07-10", "2023-08-18", "summer_ii"),

    # ---- Fall 2023 - Summer 2024 ----
    ("2023-08-19", "2023-08-27", "summer_break"),
    ("2023-08-28", "2023-08-28", "first_day_fall"),
    ("2023-09-04", "2023-09-04", "labor_day"),
    ("2023-11-22", "2023-11-26", "thanksgiving_break"),
    ("2023-12-12", "2023-12-12", "reading_day"),
    ("2023-12-13", "2023-12-19", "finals_fall"),
    ("2023-12-20", "2024-01-01", "winter_break"),
    ("2024-01-02", "2024-01-22", "winter_term"),
    ("2024-01-15", "2024-01-15", "mlk_day"),
    ("2024-01-23", "2024-01-23", "winter_break"),
    ("2024-01-24", "2024-01-24", "first_day_spring"),
    ("2024-03-17", "2024-03-24", "spring_break"),
    ("2024-05-09", "2024-05-09", "reading_day"),
    ("2024-05-10", "2024-05-17", "finals_spring"),
    ("2024-05-18", "2024-05-27", "summer_break"),
    ("2024-05-28", "2024-07-05", "summer_i"),
    ("2024-06-19", "2024-06-19", "juneteenth"),
    ("2024-07-04", "2024-07-04", "independence_day"),
    ("2024-07-06", "2024-07-07", "summer_break"),
    ("2024-07-08", "2024-08-16", "summer_ii"),

    # ---- Fall 2024 - Summer 2025 ----
    ("2024-08-17", "2024-08-25", "summer_break"),
    ("2024-08-26", "2024-08-26", "first_day_fall"),
    ("2024-09-02", "2024-09-02", "labor_day"),
    ("2024-11-27", "2024-12-01", "thanksgiving_break"),
    ("2024-12-09", "2024-12-09", "reading_day"),
    ("2024-12-10", "2024-12-17", "finals_fall"),
    ("2024-12-18", "2025-01-01", "winter_break"),
    ("2025-01-02", "2025-01-22", "winter_term"),
    ("2025-01-20", "2025-01-20", "mlk_day"),
    ("2025-01-23", "2025-01-26", "winter_break"),
    ("2025-01-27", "2025-01-27", "first_day_spring"),
    ("2025-03-16", "2025-03-23", "spring_break"),
    ("2025-05-13", "2025-05-13", "reading_day"),
    ("2025-05-14", "2025-05-21", "finals_spring"),
    ("2025-05-22", "2025-06-01", "summer_break"),
    ("2025-06-02", "2025-06-20", "summer_i"),
    ("2025-06-19", "2025-06-19", "juneteenth"),
    ("2025-06-21", "2025-06-22", "summer_break"),
    ("2025-06-23", "2025-07-11", "summer_i"),
    ("2025-07-04", "2025-07-04", "independence_day"),
    ("2025-07-12", "2025-07-13", "summer_break"),
    ("2025-07-14", "2025-08-22", "summer_ii"),

    # ---- Fall 2025 - Summer 2026 ----
    ("2025-08-23", "2025-09-01", "summer_break"),
    ("2025-09-02", "2025-09-02", "first_day_fall"),
    ("2025-10-13", "2025-10-14", "fall_break"),
    ("2025-11-26", "2025-11-30", "thanksgiving_break"),
    ("2025-12-12", "2025-12-12", "reading_day"),
    ("2025-12-15", "2025-12-20", "finals_fall"),  # duplicate Dec 13 line removed
    ("2025-12-21", "2026-01-01", "winter_break"),
    ("2026-01-02", "2026-01-04", "winter_break"),
    ("2026-01-05", "2026-01-23", "winter_term"),
    ("2026-01-19", "2026-01-19", "mlk_day"),
    ("2026-01-24", "2026-01-25", "winter_break"),
    ("2026-01-26", "2026-01-26", "first_day_spring"),
    ("2026-03-15", "2026-03-22", "spring_break"),
    ("2026-05-09", "2026-05-09", "reading_day"),
    ("2026-05-11", "2026-05-18", "finals_spring"),
    ("2026-05-19", "2026-05-31", "summer_break"),
    ("2026-06-01", "2026-06-18", "summer_i"),
    ("2026-06-19", "2026-06-19", "juneteenth"),
    ("2026-06-20", "2026-06-21", "summer_break"),
    ("2026-06-22", "2026-07-10", "summer_i"),
    ("2026-07-03", "2026-07-03", "independence_day"),
    ("2026-07-11", "2026-07-12", "summer_break"),
    ("2026-07-13", "2026-07-31", "summer_ii"),  # only through data end (2026-07-31)
]

# Build full daily backbone
start_date = date(2017, 1, 1)
end_date = date(2026, 7, 31)
all_days = pd.date_range(start_date, end_date, freq="D")
df = pd.DataFrame({"date": all_days})
df["academic_period"] = "in_session"  # default

for start_str, end_str, label in periods:
    mask = (df["date"] >= pd.Timestamp(start_str)) & (df["date"] <= pd.Timestamp(end_str))
    df.loc[mask, "academic_period"] = label

# Derive a `term` column (fall/winter/spring/summer) covering every day, not
# just the special ones -- academic_period alone can't tell "regular Tuesday
# in October" apart from "regular Tuesday in March" (both just "in_session").
# This replaces the hardcoded month/day approximation that used to live in
# build_dataset.py's add_calendar_features(). Derived from boundaries already
# present in `periods` above, so nothing needed re-transcribing:
#   - "first_day_fall"  -> term becomes "fall" from that date on
#   - "first_day_spring" -> term becomes "spring" from that date on
#   - day after "finals_fall" ends   -> term becomes "winter"
#   - day after "finals_spring" ends -> term becomes "summer"
term_markers = []
for start_str, end_str, label in periods:
    if label == "first_day_fall":
        term_markers.append((start_str, "fall"))
    elif label == "first_day_spring":
        term_markers.append((start_str, "spring"))
    elif label == "finals_fall":
        next_day = (pd.Timestamp(end_str) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        term_markers.append((next_day, "winter"))
    elif label == "finals_spring":
        next_day = (pd.Timestamp(end_str) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        term_markers.append((next_day, "summer"))

term_markers.sort()  # chronological, so later markers correctly overwrite earlier ranges

df["term"] = pd.NA
for marker_date, term in term_markers:
    df.loc[df["date"] >= pd.Timestamp(marker_date), "term"] = term

# Days before the very first marker (2017-01-01 to 2017-01-24) predate any
# transition; academic_period for these is winter_break/winter_term, so
# "winter" is the correct fallback here.
df["term"] = df["term"].fillna("winter")

df["date"] = df["date"].dt.strftime("%Y-%m-%d")
df.to_csv("../data/umd_academic_calendar.csv", index=False)
print(f"Wrote {len(df)} rows to umd_academic_calendar.csv")
print(df["academic_period"].value_counts())
print()
print(df["term"].value_counts())