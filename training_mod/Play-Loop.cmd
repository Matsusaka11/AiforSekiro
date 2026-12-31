@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "MODE="
set "MARKER="
:parse
if [%1]==[] goto verify
if /i "%~1"=="--check" (
    if defined MODE goto usage
    set "MODE=--check"
) else if /i "%~1"=="--dry-run" (
    if defined MODE goto usage
    set "MODE=--dry-run"
) else if /i "%~1"=="--front-only" (
    if defined MARKER goto usage
    set "MARKER=1"
) else goto usage
shift /1
goto parse

:verify
if not defined MODE set "MODE=--launch"
pushd "%~dp0.." || exit /b 1
python -B -m training_mod.play %MODE%
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%

:usage
echo Usage: Play-Loop.cmd [--front-only] [--check ^| --dry-run] 1>&2
exit /b 2
