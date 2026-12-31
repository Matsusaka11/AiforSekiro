@echo off
setlocal EnableExtensions DisableDelayedExpansion
if not defined ME3 for %%I in (me3.exe) do set "ME3=%%~$PATH:I"
if not exist "%ME3%" (
    echo Set ME3 to the full path of me3.exe or add its folder to PATH. 1>&2
    exit /b 1
)
if not exist "%~dp0package\other\systex.tpf.dcx" (
    echo Missing mod files. Keep Play.cmd beside the package folder.
    pause
    exit /b 1
)
"%ME3%" launch -g sekiro --package "%~dp0package"
if errorlevel 1 (
    echo Launch failed. Check that Steam is running and me3 is installed.
    pause
    exit /b 1
)
