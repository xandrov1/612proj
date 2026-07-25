"""
Build the campus event calendar (`data/events.csv`) used as known-future covariates.

Home football dates transcribed from the per-season Wikipedia schedule tables
(en.wikipedia.org/wiki/YYYY_Maryland_Terrapins_football_team) for 2017-2025.
Away and neutral games are excluded: they draw no crowd to College Park.

Two 2020 home games (11-14, 11-21) were cancelled for COVID and are not event
days, so that season contributes only two dates.

Why real dates beat a fall-Saturday proxy, measured: the proxy catches 45 of
55 games, misses 10 (six Fridays, three August openers, one December), and
falsely flags 72 non-game fall Saturdays. Game days average 10.85 incidents,
non-game fall Saturdays 6.11, all other days 4.46 -- a +143% lift against
+76% for the proxy.

Move-in and commencement are omitted: we could not verify nine years of dates
from a citable source, and inventing them would contaminate the covariate the
claim rests on. The schema keeps the columns.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import load_config

# Home games only, by season.
HOME_FOOTBALL = {
    2017: ["09-09", "09-23", "10-14", "10-28", "11-11", "11-25"],
    2018: ["09-15", "09-22", "10-13", "10-27", "11-03", "11-17"],
    2019: ["08-31", "09-07", "09-27", "10-19", "11-02", "11-23"],
    # COVID-shortened; the two cancelled home games are excluded.
    2020: ["10-30", "12-12"],
    2021: ["09-04", "09-11", "09-25", "10-01", "10-30", "11-06", "11-20"],
    2022: ["09-03", "09-17", "10-01", "10-08", "10-22", "11-19", "11-26"],
    2023: ["09-02", "09-09", "09-15", "09-30", "10-14", "11-04", "11-18"],
    2024: ["08-31", "09-07", "09-21", "10-11", "10-19", "11-16", "11-23"],
    2025: ["08-30", "09-05", "09-13", "10-04", "10-11", "11-01", "11-22"],
}


def build_events() -> pd.DataFrame:
    rows = []
    for year, days in HOME_FOOTBALL.items():
        for md in days:
            rows.append({"date": f"{year}-{md}", "event_type": "football"})
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])

    if df["date"].duplicated().any():
        raise ValueError("duplicate event dates in HOME_FOOTBALL")
    return df.sort_values("date").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    df = build_events()

    out = Path(cfg["data"]["events_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    dow = df["date"].dt.day_name().value_counts()
    print(f"Wrote {out} -- {len(df)} home football dates "
          f"({df.date.min():%Y-%m-%d} to {df.date.max():%Y-%m-%d})")
    print("  by weekday:", dow.to_dict())
    print("  by season:", {y: len(v) for y, v in HOME_FOOTBALL.items()})


if __name__ == "__main__":
    main()
