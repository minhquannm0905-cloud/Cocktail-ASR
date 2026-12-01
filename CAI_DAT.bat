@echo off
rem Bam dup file nay de cai dat va chay thu cocktail-asr
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_windows.ps1"
echo.
echo Nhan phim bat ky de dong cua so nay.
pause >nul
