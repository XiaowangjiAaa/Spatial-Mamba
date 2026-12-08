@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_env.ps1" %*
set "setup_exit=%ERRORLEVEL%"
echo.
if "%setup_exit%"=="0" (echo Setup completed successfully.) else (echo Setup failed. Check the output and setup-logs folder.)
pause
exit /b %setup_exit%
