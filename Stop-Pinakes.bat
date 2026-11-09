@echo off
setlocal
chcp 65001 >nul
title Stop Pinakes AI
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0deployment\stop-pinakes.ps1" %*
if errorlevel 1 pause
endlocal
