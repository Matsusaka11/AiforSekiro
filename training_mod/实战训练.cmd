@echo off
setlocal EnableExtensions DisableDelayedExpansion
call "%~dp0Shared-Guard.cmd" %*
exit /b %ERRORLEVEL%
