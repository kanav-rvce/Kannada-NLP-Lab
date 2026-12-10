@echo off
setlocal
pushd "%~dp0" || exit /b 1
python -m experiments.local_model stop
set "status=%errorlevel%"
popd
exit /b %status%
