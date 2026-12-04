@echo off
REM Step 1: create the V2 environment (.venv) and check GPU, YOLO26-pose and data. Safe to run again.
cd /d "%~dp0"
py -3.11 run_setup.py %*
pause
