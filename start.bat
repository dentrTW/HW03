@echo off
cd /d "%~dp0"
set PY=py
where py >nul 2>nul || set PY=python

rem Install packages only when they are missing
%PY% -c "import sys, importlib.util as u; sys.exit(not all(u.find_spec(m) for m in ('gradio', 'ultralytics')))"
if errorlevel 1 (
    echo Installing packages for the first time. This may take a few minutes...
    %PY% -m pip install -r requirements.txt
)

echo Starting... The browser will open automatically.
echo Close this window to stop.
%PY% app.py
pause
