@echo off
rem Launch the M31 sky viewer GUI (requires Python 3 with tkinter)
cd /d "%~dp0"
where pythonw >nul 2>nul
if not errorlevel 1 (
    start "" pythonw sky_viewer.py
    exit /b
)
where python >nul 2>nul
if not errorlevel 1 (
    python sky_viewer.py
    exit /b
)
echo Python 3 was not found in PATH.
pause
