@echo off
cd /d "%~dp0"
if not exist "helmet_traffic\.venv\Scripts\python.exe" (
  call "helmet_traffic\CAI_DAT.bat"
)
if not exist "helmet_traffic\.venv\Scripts\python.exe" exit /b 1
call "web_test\CHAY_TRANG_THU.bat"
