@echo off
REM Double-click to run everything: setup, data pipeline, training and testing.
REM Safe to run again after any stop - it resumes where it left off.
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
    py -3.11 -c "import sys" >nul 2>nul && (py -3.11 run_all.py %* & goto end)
    py -3 run_all.py %* & goto end
)
python -c "import sys" >nul 2>nul
if %errorlevel%==0 (python run_all.py %* & goto end)
echo.
echo Python is not installed. Install Python 3.11, then open a NEW terminal and run this again:
echo     winget install -e --id Python.Python.3.11
:end
pause
