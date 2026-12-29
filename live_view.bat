@echo off
rem Double-click to open the live view of the training (tools\live_view.py) in your browser.
rem It uses the normal Python with PyTorch, not the GPU one: that needs far less memory next to a training run.
cd /d "%~dp0"
set PY=%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe
if not exist "%PY%" set PY=python
start "Mahjong live view (close this window to stop it)" /min "%PY%" tools\live_view.py %*
