@echo off
cd /d "%~dp0"
set PY=py
where py >nul 2>nul || set PY=python

rem Install packages only when any required dependency is missing
%PY% -c "import sys, importlib.util as u; reqs = ('gradio', 'ultralytics', 'matplotlib', 'cv2', 'numpy', 'PIL'); sys.exit(not all(u.find_spec(m) for m in reqs))"
if errorlevel 1 (
    echo Installing required packages for the first time. This may take a few minutes...
    %PY% -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo [ERROR] Package installation failed. Please check your Python or network environment.
        pause
        exit /b 1
    )
)

echo Starting... The browser will open automatically.
echo Close this window to stop.
%PY% app.py
pause
