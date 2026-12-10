@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONIOENCODING=utf-8"
if /i "%~1"=="--terminal" (
    python -u -m experiments.local_model start
) else if /i "%~1"=="--no-browser" (
    python -u -m experiments.local_model web --no-browser
) else (
    python -u -m experiments.local_model web
)
set "status=%errorlevel%"
popd
exit /b %status%
