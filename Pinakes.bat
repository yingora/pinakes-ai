@echo off
setlocal
chcp 65001 >nul
title Pinakes AI
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0deployment\start-pinakes.ps1" %*
if errorlevel 1 (
  echo.
  echo Pinakes could not open. Run install-pinakes.bat or contact the administrator.
  pause
  exit /b 1
)
endlocal
