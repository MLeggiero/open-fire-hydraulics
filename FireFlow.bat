@echo off
python -c "import matplotlib, numpy" 2>nul
if errorlevel 1 (
    echo Installing required packages...
    pip install matplotlib numpy
)
start "" pythonw "%~dp0fire_flow_gui.py"
