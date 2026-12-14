@echo off
REM One-time setup for Windows: creates .venv and installs the libraries.
cd /d "%~dp0"

set PY=py -3
where py >nul 2>nul
if errorlevel 1 set PY=python
%PY% --version >nul 2>nul
if errorlevel 1 goto nopython

if not exist .venv (
  echo Creating virtual environment...
  %PY% -m venv .venv
)

echo Installing libraries...
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto failed

echo.
.venv\Scripts\python.exe src\check_setup.py
echo.
echo Next: open this folder in VS Code (File ^> Open Folder).
pause
exit /b 0

:nopython
echo Python is not installed. Get it from https://www.python.org/downloads/
echo IMPORTANT: tick "Add python.exe to PATH" in the installer, then run this again.
pause
exit /b 1

:failed
echo Install failed. Check your internet connection and try again.
pause
exit /b 1
