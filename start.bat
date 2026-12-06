@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 (
        echo Install Python 3.12 and run this file again.
        pause
        exit /b 1
    )
)
if not exist ".venv\cardiolens-ready.txt" (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Dependency installation failed. Check the error above.
        pause
        exit /b 1
    )
    echo Dependencies installed>".venv\cardiolens-ready.txt"
)
".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 pause
