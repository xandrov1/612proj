"""
End-to-end pipeline: scrape -> build -> baselines -> train -> evaluate -> figures.

    python run_all.py --pretrained   # score the shipped model, no training (~1 min)
    python run_all.py --skip-scrape  # retrain everything from the committed data (~12 min)
    python run_all.py                # same, but re-scrape the UMPD site first

Every stage is a standalone script under src/ and can be run on its own; this
file only sequences them so a grader can reproduce every number with one
command.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def run(label: str, script: str, *extra):
    cmd = [PY, str(ROOT / "src" / script), *extra]
    print(f"\n{'=' * 72}\n{label}\n{'=' * 72}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT)
    if proc.returncode != 0:
        raise SystemExit(f"\nFAILED: {label} (exit {proc.returncode})")
    print(f"[{label} finished in {time.perf_counter() - t0:.1f}s]", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-scrape", action="store_true",
                    help="reuse the committed raw CSV instead of re-scraping")
    ap.add_argument("--skip-weather", action="store_true",
                    help="reuse the committed weather CSV")
    ap.add_argument("--skip-ablation", action="store_true",
                    help="skip the no-event-calendar TFT control run")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--pretrained", action="store_true",
                    help="skip training; evaluate the committed checkpoint and predictions")
    args = ap.parse_args()

    if args.pretrained:
        run("1/4  Build event calendar", "build_events.py")
        run("2/4  Build daily modeling table", "build_dataset.py")
        run("3/4  Evaluate all models", "evaluate.py")
        run("4/4  Generate figures", "figures.py")
        print(f"\nDone. Results in results/metrics.csv. Try the demo next:\n"
              f"  {PY} src/demo.py")
        return

    if not args.skip_scrape:
        run("1/7  Scrape UMPD incident logs (2017-01 to present)", "umpd_scraper.py")
    if not args.skip_weather:
        run("2/7  Fetch daily weather covariates", "fetch_weather.py")

    run("3/7  Build event calendar", "build_events.py")
    run("4/7  Build daily modeling table", "build_dataset.py")
    run("5/7  Baseline forecasters", "baselines.py")

    epochs = ["--max-epochs", str(args.max_epochs)] if args.max_epochs else []
    run("6/7  Train TFT (with event calendar)", "train_tft.py", *epochs)
    if not args.skip_ablation:
        run("6/7  Train TFT (event calendar ablated)", "train_tft.py",
            "--no-events", *epochs)

    run("7/7  Evaluate all models", "evaluate.py")
    run("7/7  Generate figures", "figures.py")

    metrics = ROOT / "results" / "metrics.csv"
    print(f"\n{'=' * 72}\nDone. Final contents of {metrics.relative_to(ROOT)}:\n{'=' * 72}")
    print(metrics.read_text())


if __name__ == "__main__":
    main()
