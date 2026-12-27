@echo off
cd /d "%~dp0"
if not exist requirements.txt (
  echo This folder is only a part of the project. Copy it into the full project folder first.
  pause
  exit /b 1
)
if not exist .venv\Scripts\activate.bat call setup.bat
call .venv\Scripts\activate.bat
python run.py
python scripts\make_figures.py
pause
