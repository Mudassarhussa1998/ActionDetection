@echo off
REM Windows: double-click this file, or run "run_phase2.bat --device 0" from a terminal in this folder.
cd /d "%~dp0"
where py >nul 2>nul && (py -3 run_phase2.py %*) || (python run_phase2.py %*)
pause
