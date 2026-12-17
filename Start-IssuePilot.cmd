@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -File "%~dp0backend\start.ps1"
if errorlevel 1 pause
