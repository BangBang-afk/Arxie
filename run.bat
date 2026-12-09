@echo off
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel% equ 0 (
  py -3 start.py %*
  goto done
)
where python >nul 2>nul
if %errorlevel% equ 0 (
  python start.py %*
  goto done
)
echo.
echo Python 3.10 or newer is required.
echo Install it from https://www.python.org/downloads/
echo On Windows, tick "Add Python to PATH" during setup, then run this file again.
pause
exit /b 1
:done
if errorlevel 1 pause
