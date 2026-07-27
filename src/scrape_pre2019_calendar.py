"""
Scrape the 2017-2018 and 2018-2019 UMD academic calendars from the archived
calendars page. These two years render inside a JS accordion (a custom web
component, slot="headline") that only populates content on click.

Setup (run once):
    pip install playwright
    playwright install chromium

Run (from repo root, so the data/ folder resolves correctly):
    python3 src/scrape_pre2019_calendar.py
"""

from playwright.sync_api import sync_playwright
import json
import os

URL = "https://provost.umd.edu/calendar/archived"
TARGET_LABELS = ["2018-2019 Academic Calendar", "2017-2018 Academic Calendar", "2016-2017 Academic Calendar"]

# Labels in document order -- used as boundary markers to slice each year's
# section out of the full page text dump.
LABEL_ORDER = [
    "2018-2019 Academic Calendar",
    "2017-2018 Academic Calendar",
    "2016-2017 Academic Calendar",
    "2015-2016 Academic Calendar",
    "2014-2015 Academic Calendar",
]


def expand_all(page):
    for label in TARGET_LABELS:
        btn = page.get_by_role("button", name=label, exact=True)
        btn.click()
        page.wait_for_timeout(1500)


def slice_section(full_text: str, label: str) -> str:
    start = full_text.find(label)
    if start == -1:
        return ""
    idx = LABEL_ORDER.index(label)
    end = len(full_text)
    for next_label in LABEL_ORDER[idx + 1:]:
        pos = full_text.find(next_label, start + len(label))
        if pos != -1:
            end = pos
            break
    return full_text[start:end].strip()


def main():
    os.makedirs("../data", exist_ok=True)
    results = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(URL, wait_until="networkidle")

        expand_all(page)

        full_text = page.locator("body").inner_text()
        print(f"Captured {len(full_text)} total characters from page body")

        # Always dump the full text -- if slicing comes back empty, this file
        # is how we figure out why (wrong label text, click didn't render, etc.)
        with open("../data/pre2019_full_page_debug.txt", "w", encoding="utf-8") as f:
            f.write(full_text)
        print("Saved full page text to ../data/pre2019_full_page_debug.txt for inspection")

        for label in TARGET_LABELS:
            section = slice_section(full_text, label)
            results[label] = section
            print(f"{label}: got {len(section)} characters")
            if not section:
                print(f"  [warning] empty section for {label} -- see debug file")

        browser.close()

    with open("../data/pre2019_calendar_raw.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved raw extracted text to ../data/pre2019_calendar_raw.json")


if __name__ == "__main__":
    main()