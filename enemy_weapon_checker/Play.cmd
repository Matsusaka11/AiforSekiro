@echo off
setlocal
set "ME3=me3.exe"
where me3.exe >nul 2>nul
if errorlevel 1 set "ME3=D:\GAME\me3\bin\me3.exe"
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
