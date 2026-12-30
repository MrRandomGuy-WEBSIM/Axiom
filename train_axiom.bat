@echo off
cd /d "%~dp0"
py -3.13 -c "import torch, flask" 2>nul
if errorlevel 1 (
    echo Axiom dependencies are missing.
    echo Installing requirements for Python 3.13...
    py -3.13 -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Dependency installation failed.
        pause
        exit /b 1
    )
)
py -3.13 -m training.train
pause
