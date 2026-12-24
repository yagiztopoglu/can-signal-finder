@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python run.py
python scripts\make_figures.py
pause
