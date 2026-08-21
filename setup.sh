#!/usr/bin/env bash
# Creates .venv with Python 3.11 and installs the pinned requirements.
set -e
cd "$(dirname "$0")"
PY=$(command -v python3.11 || command -v python3)
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 11), "need Python 3.11 (pytorch-forecasting has no 3.12+/3.13 wheels)"'
"$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt
echo
echo "Done. Next:"
echo "  .venv/bin/python run_all.py --pretrained     # results from the shipped model (~1 min)"
echo "  .venv/bin/python src/demo.py                 # 7-day forecast demo"
echo "  .venv/bin/python run_all.py --skip-scrape    # retrain from scratch (~12 min)"
