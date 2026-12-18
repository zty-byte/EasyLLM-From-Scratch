@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PY=python"
if defined VIRTUAL_ENV set "PY=%VIRTUAL_ENV%\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" easyllm.py play %*
if errorlevel 1 (
  echo If CUDA is unavailable, try python easyllm.py play --device cpu
  echo See README.md for installation instructions.
  pause
  exit /b 1
)
endlocal
