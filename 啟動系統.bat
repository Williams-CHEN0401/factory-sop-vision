@echo off
rem Starts the system. Keep this window open; closing it stops the daily sampling.
title SOP Vision 8096 - keep this window open
cd /d "%~dp0"
".venv\Scripts\python.exe" app.py %*
echo.
pause
