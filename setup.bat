@echo off
REM Creates .venv with Python 3.11 and installs the pinned requirements.
cd /d "%~dp0"
py -3.11 -m venv .venv || (echo need Python 3.11 && exit /b 1)
.venv\Scripts\python -m pip install -q --upgrade pip
.venv\Scripts\pip install -q -r requirements.txt
echo.
echo Done. Next:
echo   .venv\Scripts\python run_all.py --pretrained     results from the shipped model (~1 min)
echo   .venv\Scripts\python src\demo.py                 7-day forecast demo
echo   .venv\Scripts\python run_all.py --skip-scrape    retrain from scratch (~12 min)
