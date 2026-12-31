@echo off
setlocal EnableExtensions DisableDelayedExpansion
if "%~1"=="" (
    "%~dp0AiforSekiro.exe"
    exit /b
)
if not exist "%~dp0app\runtime\python.exe" (
    echo Missing runtime. Extract the entire Windows zip first. 1>&2
    exit /b 1
)
"%~dp0app\runtime\python.exe" -I -B -u -X utf8 -m portable.player %*
exit /b %ERRORLEVEL%
