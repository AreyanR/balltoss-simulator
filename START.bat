@echo off
rem Double-click me: opens the simulator and its website. Choose a controller script folder there and press Run.
rem Close this window to stop the simulator.
cd /d "%~dp0"
".venv\Scripts\python.exe" balltoss\simulator\server.py
pause
