@echo off
rem Double-click to open the window, or drop songs or folders onto this file.
setlocal
set "HERE=%~dp0"
set "PY=%HERE%.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo First run: setting up, this takes a minute...
  py -3 -m venv "%HERE%.venv" 2>nul || python -m venv "%HERE%.venv"
)
if not exist "%PY%" (
  echo Python 3.10 or newer is needed. Get it from https://www.python.org/downloads/
  pause
  exit /b 1
)
"%PY%" -c "import numpy, scipy, soundfile, mutagen, av" 2>nul || "%PY%" -m pip install -q --disable-pip-version-check -r "%HERE%requirements.txt"
if errorlevel 1 (
  echo Could not install the audio libraries. Check your internet connection and try again.
  pause
  exit /b 1
)
"%PY%" "%HERE%run.py" --gui %*
if errorlevel 1 pause
