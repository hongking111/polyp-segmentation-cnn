@echo off
cd /d "%~dp0"
"D:\Anaconda\envs\py310\python.exe" "%~dp0inference_ui.py"
if errorlevel 1 pause
