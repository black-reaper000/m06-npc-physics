@echo off
setlocal
set "PY=E:\training_resources\venvs\protomotions\Scripts\python.exe"
cd /d "%~dp0"
"%PY%" -m unittest -v test_m05 test_input test_perception test_benchmark
pause
