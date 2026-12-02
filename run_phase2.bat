@echo off
REM Windows: double-click this file, or run "run_phase2.bat --device 0" from a terminal in this folder.
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
    py -3.11 -c "import sys" >nul 2>nul && (py -3.11 run_phase2.py %* & goto end)
    py -3 run_phase2.py %* & goto end
)
python -c "import sys" >nul 2>nul
if %errorlevel%==0 (python run_phase2.py %* & goto end)
echo.
echo Python is not installed. Install Python 3.11, then open a NEW terminal and run this again:
echo     winget install -e --id Python.Python.3.11
echo or download it from https://www.python.org/downloads/release/python-3119/ (tick "Add python.exe to PATH").
:end
pause
