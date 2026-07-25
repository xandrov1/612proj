"""
UMPD Daily Crime & Incident Log scraper.

Pulls monthly incident tables from:
  https://umpd.umd.edu/statistics-reports/daily-crime-and-incident-logs/{year}/{month:02d}

Each incident spans two <tr> rows in the table body:
  Row 1: case number | date occurred | report date | crime type | disposition
  Row 2: single <td> (often colspan) containing just the location text

Verified against the live site: one table per month page, no pagination, and
data rows == location rows exactly for every month sampled 2017-2026.
Month pages spill across boundaries (the Apr 2022 page carries two 05/01
report dates); this is expected and is handled downstream by grouping on the
parsed report_date rather than on the page the row came from.

Months with no data (2016-12 and earlier) return HTTP 200 with no table, so
they are caught by the `table is None` branch, not by the status-code guard.
"""
import time
import csv
import requests
from bs4 import BeautifulSoup
from datetime import date
from pathlib import Path

BASE_URL = "https://umpd.umd.edu/statistics-reports/daily-crime-and-incident-logs/{year}/{month:02d}"
HEADERS = {"User-Agent": "Mozilla/5.0 (research scraper; MSML612 project)"} # User agent


def fetch_month(year: int, month: int, session: requests.Session):
    """Return list of incident dicts for one year/month, or [] if page has no table."""

    url = BASE_URL.format(year=year, month=month) # Build month URL
    resp = session.get(url, headers=HEADERS, timeout=30)  # HTTP request
    if resp.status_code != 200: # Return [] if fail
        print(f"  [skip] {year}-{month:02d}: HTTP {resp.status_code}")
        return []

    soup = BeautifulSoup(resp.text, "html.parser") # Parse html string to a tree
    table = soup.find("table") # Find table tag in html (Each month page has exactly one table)
    if table is None: # If table not found return []
        print(f"  [skip] {year}-{month:02d}: no table found")
        return []

    rows = table.find_all("tr") # Table rows
    incidents = [] # Incidents list
    pending = None

    for row in rows:
        cells = row.find_all("td") # Look for data "<td>" in each row
        if not cells:
            continue  # Header row so ignore and jump to next row

        if len(cells) >= 5: # If a row has 5+ <td>s, it's a data row
            # New incident row
            if pending is not None: # Previous incident never got location
                incidents.append(pending)  # Save previous incident with no location found
            pending = { # Build current incident dictionary from the cells
                "case_number": cells[0].get_text(strip=True),
                "date_occurred": cells[1].get_text(strip=True),
                "report_date": cells[2].get_text(strip=True),
                "crime_type": cells[3].get_text(strip=True),
                "disposition": cells[4].get_text(strip=True),
                "location": None, # Location starts at none cause it comes in the next row
            }
        elif len(cells) == 1 and pending is not None: # Location row
            pending["location"] = cells[0].get_text(strip=True) # Location row belonging to the previous incident
            incidents.append(pending) # Push incident in list 
            pending = None # Reset pending

    if pending is not None: # Append whatever incident was sitting in pending and had no location at end of table. There was none
        incidents.append(pending)

    return incidents


def scrape_range(start_year: int, start_month: int, end_year: int, end_month: int,
                 out_path: str, sleep_seconds: float = 1.0):
    session = requests.Session() # Passed to every call of fetch_month
    all_incidents = [] # Master incident list

    y, m = start_year, start_month # Start of range
    while (y, m) <= (end_year, end_month): # Make sure to be within range after month/year increment
        print(f"Fetching {y}-{m:02d}...")
        month_data = fetch_month(y, m, session) # Gather month's incidents
        all_incidents.extend(month_data) # Add each incident dictionary to list
        print(f"  -> {len(month_data)} incidents") # Report incidents N per this month

        # Increment month and year
        m += 1
        if m > 12:
            m = 1
            y += 1

        time.sleep(sleep_seconds)  # be polite to the server

    # Write incidents to .csv
    if all_incidents:
        fieldnames = ["case_number", "date_occurred", "report_date", "crime_type", "disposition", "location"]
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_incidents)
        print(f"\nSaved {len(all_incidents)} incidents to {out_path}")
    else:
        print("No incidents scraped.")


def main():
    """Scrape the range declared in config.yaml (2017-01 through the current month)."""
    from config import load_config

    cfg = load_config()["scrape"]
    today = date.today()
    end_year = cfg.get("end_year") or today.year
    end_month = cfg.get("end_month") or today.month

    scrape_range(
        cfg["start_year"],
        cfg["start_month"],
        end_year,
        end_month,
        cfg["raw_csv"],
        sleep_seconds=cfg.get("sleep_seconds", 1.0),
    )


if __name__ == "__main__":
    main()
