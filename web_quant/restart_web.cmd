@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0open_web.ps1" -Restart
if errorlevel 1 pause
