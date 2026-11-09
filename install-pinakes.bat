@echo off
setlocal
chcp 65001 >nul
title Pinakes AI Setup
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0deployment\install-pinakes.ps1" %*
if errorlevel 1 (
  echo.
  echo Pinakes setup needs attention. See .pinakes\logs\pinakes-startup.log.
  pause
  exit /b 1
)
endlocal
