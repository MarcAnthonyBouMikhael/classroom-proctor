@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  where py >nul 2>&1
  if errorlevel 1 (
    python -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" >nul 2>&1
    if errorlevel 1 goto needpython
    python -m venv ".venv"
  ) else (
    py -3.12 -m venv ".venv"
  )
  if errorlevel 1 goto needpython
)
if not exist ".venv\classroom-proctor-2.0.1" (
  echo Installing the local application dependencies...
  ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
  if errorlevel 1 goto failed
  echo installed>".venv\classroom-proctor-2.0.1"
)
".venv\Scripts\python.exe" run.py %*
if errorlevel 1 goto failed
exit /b 0

:needpython
echo Install 64-bit Python 3.12 from python.org and run START_WINDOWS.bat again.
pause
exit /b 1

:failed
echo The monitor could not finish starting. Check the error above.
pause
exit /b 1
