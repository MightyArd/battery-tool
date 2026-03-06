@echo off
echo Starting Battery Tool environment...
echo.

REM Change to project directory
cd /d C:\dev\battery-tool || (
    echo ERROR: Project directory not found: C:\dev\battery-tool
    pause
    exit /b
)

REM Ensure Python can find battery_model
set PYTHONPATH=C:\dev\battery-tool

REM Activate virtual environment
call .venv\Scripts\activate || (
    echo ERROR: Virtual environment not found: .venv
    pause
    exit /b
)

echo Virtual environment activated.
echo.

REM Open project in VS Code WITHOUT blocking this script
where code >nul 2>nul
if %errorlevel%==0 (
    start "" code .
) else (
    echo WARNING: 'code' not found on PATH. Opening folder via Explorer instead.
    start "" explorer .
)

echo VS Code launch command issued.
echo.
echo Ready: run python commands in this window.
echo.

REM Keep THIS window open without starting a second cmd instance
echo.
echo (Close this window when finished.)

