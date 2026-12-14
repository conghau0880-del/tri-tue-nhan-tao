@echo off
cd /d "%~dp0"
if exist .venv\Scripts\python.exe goto install
where uv >nul 2>&1
if not errorlevel 1 (
  uv venv --python 3.12 --seed .venv
  if errorlevel 1 goto failed
  goto install
)
py -3.12 -m venv .venv
if errorlevel 1 goto failed
:install
.venv\Scripts\python.exe -m ensurepip --upgrade
.venv\Scripts\python.exe -m pip install -r ..\web_test\requirements.txt
pause
exit /b
:failed
echo Hay cai Python 3.12 tu python.org, sau do chay lai.
pause
exit /b 1
