@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" deploy\college_demo.py --local
if errorlevel 1 pause
