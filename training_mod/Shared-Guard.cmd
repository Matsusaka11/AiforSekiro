@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0.."
if errorlevel 1 exit /b 1
set "MARKER=unknown"
if /i "%~1"=="--front-only" (
    set "MARKER=front"
    shift /1
)
set "GUARD="
if /i "%~1"=="--specialist" (
    set "GUARD=--specialist"
    shift /1
) else if /i "%~1"=="--specialist-only" (
    set "GUARD=--specialist-only"
    shift /1
)
if not "%~2%~3%~4%~5%~6%~7%~8%~9"=="" goto usage
if /i "%~1"=="--stop" goto stop
if /i "%~1"=="--check" goto check
if /i "%~1"=="--simulate" goto simulate
if not "%~1"=="" goto usage
if "%GUARD%"=="--specialist" echo [LIVE] Choose per opponent. Use shared defense until a specialist is calibrated.
if "%GUARD%"=="--specialist-only" echo [LIVE] Single specialist defense trial. No shared fallback.
echo [LIVE] Real inputs only in confirmed foreground combat. Ctrl+C stops and saves.
python -B -m enemy_vision.teacher_live --live --marker %MARKER% %GUARD%
goto done
:simulate
python -B -m enemy_vision.teacher_live --simulate --marker %MARKER% %GUARD%
goto done
:check
call ".\training_mod\Play-Loop.cmd" --front-only --check
if errorlevel 1 goto done
python -B -m enemy_vision.teacher_live --check --marker %MARKER% %GUARD%
goto done
:stop
python -B -m enemy_vision.teacher_live --stop
goto done
:usage
echo Usage: "%~nx0" [--front-only] [--specialist ^| --specialist-only] [--check ^| --simulate ^| --stop] 1>&2
popd
exit /b 2
:done
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%
