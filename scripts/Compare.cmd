@echo off
cd /d "%~dp0.."
set PYTHONUTF8=1
uv run --frozen python -m wit.compare %*
if errorlevel 1 pause
