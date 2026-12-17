@echo off
setlocal
set "PY=E:\training_resources\venvs\protomotions\Scripts\python.exe"
set "REPO=E:\training_resources\repos\ProtoMotions"
if not exist "%PY%" (echo Missing Python: %PY% & pause & exit /b 1)
if not exist "%REPO%\protomotions\inference_agent.py" (echo Missing repository: %REPO% & pause & exit /b 1)
for %%D in (pip temp huggingface torch inductor) do if not exist "E:\AI_cache\%%D" mkdir "E:\AI_cache\%%D"
set "TEMP=E:\AI_cache\temp"
set "TMP=E:\AI_cache\temp"
set "PIP_CACHE_DIR=E:\AI_cache\pip"
set "HF_HOME=E:\AI_cache\huggingface"
set "TORCH_HOME=E:\AI_cache\torch"
set "TORCHINDUCTOR_CACHE_DIR=E:\AI_cache\inductor"
set "TORCH_COMPILE_DISABLE=1"
set "TORCHDYNAMO_DISABLE=1"
set "OMP_NUM_THREADS=4"
set "MKL_NUM_THREADS=4"
"%PY%" "%~dp0run_m05.py" --repo "%REPO%" --out "%~dp0runs" --reflex %*
set "RC=%ERRORLEVEL%"
echo Exit code: %RC%
pause
exit /b %RC%
