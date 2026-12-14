@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Hay chay CAI_DAT.bat truoc.
  pause
  exit /b 1
)
.venv\Scripts\python.exe app.py
if errorlevel 1 pause
