@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python second_car.py
pause
