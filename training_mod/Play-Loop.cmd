@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "CHECK_ONLY="
set "MARKER="
:parse
if [%1]==[] goto verify
if /i "%~1"=="--check" (
    if defined CHECK_ONLY goto usage
    set "CHECK_ONLY=1"
) else if /i "%~1"=="--front-only" (
    if defined MARKER goto usage
    set "MARKER=1"
) else goto usage
shift /1
goto parse

:verify
for %%I in (me3.exe) do set "ME3=%%~$PATH:I"
if not defined ME3 set "ME3=D:\GAME\me3\bin\me3.exe"
if not exist "%ME3%" (
    echo Cannot find me3.exe. Check the ME3 installation. 1>&2
    exit /b 1
)
python -B "%~dp0assemble.py" --check --front-only
if errorlevel 1 exit /b 1
python -B "%~dp0reflection_loop.py"
if errorlevel 1 exit /b 1
if defined CHECK_ONLY (
    echo Found launcher "%ME3%". No game launched.
    exit /b 0
)
"%ME3%" launch -g sekiro --package "%~dp0package-monk-front" --package "%~dp0loop"
if not errorlevel 1 exit /b 0
echo Launch failed. Check that Steam is running and ME3 is installed. 1>&2
exit /b 1

:usage
echo Usage: Play-Loop.cmd [--front-only] [--check] 1>&2
exit /b 2
