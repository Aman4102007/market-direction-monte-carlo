@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Create the project virtual environment and install requirements first.
    exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py
exit /b %errorlevel%

