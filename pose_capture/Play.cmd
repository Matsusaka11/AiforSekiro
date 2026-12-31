@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "USE_RIG="
set "CHECK_ONLY="
set "FAILED="

:parse
if [%1]==[] goto verify
if /i "%~1"=="--rig" (
    if defined USE_RIG goto usage
    set "USE_RIG=1"
) else if /i "%~1"=="--check" (
    if defined CHECK_ONLY goto usage
    set "CHECK_ONLY=1"
) else goto usage
shift /1
goto parse

:verify
set "PACKAGE=%~dp0package"
if defined USE_RIG set "PACKAGE=%~dp0rig"
call :require chr\c7100.chrbnd.dcx
call :require chr\c7110.chrbnd.dcx
call :require other\systex.tpf.dcx
for %%P in (fc_m_0200 bd_m_9000 bd_m_9030 bd_m_9040 am_m_9000 am_m_9010 lg_m_9000 lg_m_9050) do (
    call :require parts\%%P.partsbnd.dcx
    call :require parts\%%P_l.partsbnd.dcx
)
if defined FAILED goto failed

for %%I in (me3.exe) do set "ME3=%%~$PATH:I"
if not defined ME3 set "ME3=D:\GAME\me3\bin\me3.exe"
if not exist "%ME3%" (
    echo Cannot find me3.exe. Check the ME3 installation. 1>&2
    goto failed
)
if defined CHECK_ONLY (
    echo Found the required files in "%PACKAGE%" and launcher "%ME3%".
    exit /b 0
)

"%ME3%" launch -g sekiro --package "%PACKAGE%"
if not errorlevel 1 exit /b 0
echo Launch failed. Check that Steam is running and ME3 is installed. 1>&2

:failed
if not defined CHECK_ONLY pause
exit /b 1

:usage
echo Usage: Play.cmd [--rig] [--check] or Play-Rig.cmd [--check] 1>&2
exit /b 2

:require
for %%F in ("%PACKAGE%\%~1") do (
    if not exist "%%~F" (
        echo Missing file "%%~F" 1>&2
        set "FAILED=1"
    ) else if "%%~zF"=="0" (
        echo Empty file "%%~F" 1>&2
        set "FAILED=1"
    )
)
exit /b 0
