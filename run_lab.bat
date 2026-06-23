@echo off
cd /d "%~dp0"
call .venv\Scripts\activate 2>nul
python main.py --all
pause
