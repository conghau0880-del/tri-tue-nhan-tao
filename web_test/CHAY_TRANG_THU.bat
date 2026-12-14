@echo off
cd /d "%~dp0"
if not exist "..\helmet_traffic\.venv\Scripts\python.exe" (
  echo Chua cai Python cho du an. Hay chay ..\helmet_traffic\CAI_DAT.bat truoc.
  pause
  exit /b 1
)
set "HELMET_OPEN_BROWSER=1"
..\helmet_traffic\.venv\Scripts\python.exe -u server.py
pause
