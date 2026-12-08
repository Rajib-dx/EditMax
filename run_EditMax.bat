@echo off
title EditMax — Reverse Layout Engine
cd /d "%~dp0"

echo ======================================================
echo           EditMax: Layout Reverse Engineer
echo ======================================================

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" app_gui.py
) else (
    python app_gui.py
)

echo.
echo Press any key to close...
pause >nul