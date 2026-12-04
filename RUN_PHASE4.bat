@echo off
REM Phase 4: evaluation report + real-time demo on held-out test videos.
REM   RUN_PHASE4.bat                                   evaluate + demo
REM   RUN_PHASE4.bat --steps demo --source D:\my_room  your own recordings (sub-folders normal\ violence\ fall\)
REM   RUN_PHASE4.bat --steps live --source 0           webcam (q to quit)
cd /d "%~dp0"
py -3.11 run_phase4.py %*
pause
