@echo off
setlocal
cd /d "%~dp0" || goto :failed
if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>nul
    if errorlevel 1 (
        python -m venv .venv || goto :failed
    ) else (
        py -3 -m venv .venv || goto :failed
    )
)
".venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check -r requirements.txt || goto :failed
".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 goto :failed
exit /b 0

:failed
echo.
echo Startup failed. Check that Python 3.10 or newer is installed.
pause
exit /b 1
