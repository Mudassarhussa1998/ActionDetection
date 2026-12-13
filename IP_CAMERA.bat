@echo off
REM Double-click: V2 detector on an IP camera (RTSP). Press q in the video window to stop.
REM Or: IP_CAMERA.bat "rtsp://user:pass@192.168.1.10:554/cam/realmonitor?channel=1&subtype=1"
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo No .venv found - run SETUP.bat first.
    pause
    exit /b 1
)
set "URL=%~1"
if "%URL%"=="" set /p "URL=RTSP URL: "
".venv\Scripts\python.exe" -m actv2.realtime --source "%URL%" --out runs/ipcamera --show
pause
