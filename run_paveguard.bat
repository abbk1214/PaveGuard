@echo off
setlocal EnableExtensions
rem ============================================================================
rem PaveGuard - Windows launcher that starts the Gradio demo through WSL.
rem
rem What it does:
rem   1. validates that WSL is installed and (optionally) that the configured
rem      distro exists,
rem   2. resolves the project path inside WSL (derived from this .bat, or
rem      taken from PAVEGUARD_PROJECT_DIR),
rem   3. validates the project directory, .venv, model and threshold files,
rem   4. starts run_paveguard.sh inside WSL in its own window,
rem   5. waits for http://127.0.0.1:7860 and opens it in the default browser.
rem
rem Configuration - environment variables, all optional:
rem   PAVEGUARD_WSL_DISTRO    WSL distro to use. Default: WSL default distro.
rem   PAVEGUARD_PROJECT_DIR   Project path INSIDE WSL, e.g. /mnt/c/Projects/DLLPRO.
rem                           Default: derived from this .bat's location.
rem   PAVEGUARD_NO_BROWSER=1  Do not open the browser automatically.
rem
rem Usage:
rem   run_paveguard.bat            validate, start the demo, open the browser
rem   run_paveguard.bat --check    validate only - nothing is started
rem   run_paveguard.bat --help     show this help
rem
rem Exit codes:
rem   0 success / all checks passed   2 bad arguments or path derivation
rem   3 WSL unavailable               4 WSL distro not found
rem   5 project path invalid in WSL   7 wsl.exe could not run the launcher
rem   other codes come from run_paveguard.sh
rem ============================================================================
set "CHECK_ONLY=0"

if "%~1"=="" goto :args_done
if /i "%~1"=="--check" (set "CHECK_ONLY=1" & goto :args_done)
if /i "%~1"=="--help" goto :usage
if /i "%~1"=="-h" goto :usage
echo ERROR: unknown argument "%~1". Use --check or --help.
exit /b 2

:usage
echo PaveGuard Windows launcher - starts the demo through WSL.
echo.
echo Usage:  run_paveguard.bat --check   or   run_paveguard.bat --help
echo.
echo Configuration - environment variables:
echo   PAVEGUARD_WSL_DISTRO    WSL distro name - default: WSL default distro
echo   PAVEGUARD_PROJECT_DIR   project path inside WSL - default: derived from this file
echo   PAVEGUARD_NO_BROWSER=1  do not open the browser
echo.
echo Examples:
echo   set PAVEGUARD_WSL_DISTRO=Ubuntu
echo   set PAVEGUARD_PROJECT_DIR=/mnt/c/Users/you/Projects/DLLPRO
exit /b 0

:args_done
echo.
echo PaveGuard launcher - Windows to WSL

rem --- 1. WSL availability ---------------------------------------------------
where wsl.exe >nul 2>nul
if errorlevel 1 goto :no_wsl

rem --- 2. distro check -------------------------------------------------------
rem NOTE: wsl.exe returns -1 when a distro is missing, and "if errorlevel 1"
rem does not catch negative values - every wsl.exe call is therefore checked
rem by capturing the code and comparing it to "0".
set "WSL_DISTRO_ARG="
if defined PAVEGUARD_WSL_DISTRO goto :distro_explicit
wsl.exe -- echo wsl-distro-ok >nul 2>nul
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto :no_default_distro
echo   distro  : WSL default
goto :distro_done

:distro_explicit
echo   distro  : %PAVEGUARD_WSL_DISTRO% - from PAVEGUARD_WSL_DISTRO
wsl.exe -d %PAVEGUARD_WSL_DISTRO% -- echo wsl-distro-ok >nul 2>nul
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto :bad_distro
set "WSL_DISTRO_ARG=-d %PAVEGUARD_WSL_DISTRO%"

:distro_done
rem --- 3. project path inside WSL --------------------------------------------
if defined PAVEGUARD_PROJECT_DIR goto :project_from_env

rem Derive /mnt/<drive>/... from this .bat's own location.
set "WIN_DIR=%~dp0"
if "%WIN_DIR:~-1%"=="\" set "WIN_DIR=%WIN_DIR:~0,-1%"
if not "%WIN_DIR:~1,1%"==":" goto :cannot_derive
set "DRIVE=%WIN_DIR:~0,1%"
rem Linux mounts are case-sensitive: /mnt/c exists, /mnt/C does not.
for %%A in (a b c d e f g h i j k l m n o p q r s t u v w x y z) do if /i "%%A"=="%DRIVE%" set "DRIVE=%%A"
set "REST=%WIN_DIR:~2%"
set "WSL_PROJECT=/mnt/%DRIVE%%REST:\=/%"
echo   project : %WSL_PROJECT% - derived from %~nx0
goto :project_resolved

:project_from_env
set "WSL_PROJECT=%PAVEGUARD_PROJECT_DIR%"
echo   project : %WSL_PROJECT% - from PAVEGUARD_PROJECT_DIR

:project_resolved
wsl.exe %WSL_DISTRO_ARG% -- test -d "%WSL_PROJECT%" >nul 2>nul
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto :bad_project
wsl.exe %WSL_DISTRO_ARG% -- test -f "%WSL_PROJECT%/run_paveguard.sh" >nul 2>nul
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto :no_launcher_script

if "%CHECK_ONLY%"=="1" goto :check_only

rem --- 4. start the server in its own window ---------------------------------
echo.
echo   starting the demo server in a new WSL window...
start "PaveGuard demo - WSL" wsl.exe %WSL_DISTRO_ARG% --cd "%WSL_PROJECT%" -- bash ./run_paveguard.sh

rem --- 5. wait for the server, then open the browser -------------------------
if defined PAVEGUARD_NO_BROWSER goto :no_browser
where curl.exe >nul 2>nul
if errorlevel 1 goto :no_curl

set /a WAITED=0
:wait_port
curl.exe -s -o nul -m 2 http://127.0.0.1:7860
set "RC=%ERRORLEVEL%"
if "%RC%"=="0" goto :open_browser
set /a WAITED+=1
if %WAITED% GEQ 15 goto :port_timeout
ping -n 3 127.0.0.1 >nul
goto :wait_port

:open_browser
echo   opening http://127.0.0.1:7860
start "" http://127.0.0.1:7860
exit /b 0

:port_timeout
echo.
echo WARNING: the server did not answer on http://127.0.0.1:7860 within 45 s.
echo   Check the "PaveGuard demo - WSL" window for the error message.
echo   Common causes: missing virtual environment, missing model files,
echo   or another process already using port 7860.
echo   Opening the browser anyway - refresh it once the server is up.
goto :open_browser

:no_browser
echo   PAVEGUARD_NO_BROWSER=1 set - not opening the browser.
echo   When the server is up, open: http://127.0.0.1:7860
exit /b 0

:no_curl
rem No curl available: give the server a fixed head start instead of polling.
ping -n 9 127.0.0.1 >nul
echo   opening http://127.0.0.1:7860
start "" http://127.0.0.1:7860
exit /b 0

:check_only
rem Run validation synchronously and propagate its exit code.
echo.
echo Running validation only - check mode
wsl.exe %WSL_DISTRO_ARG% --cd "%WSL_PROJECT%" -- bash ./run_paveguard.sh --check
set "RC=%ERRORLEVEL%"
rem wsl.exe reports failures as -1; normalise to a documented code.
if %RC% LSS 0 set "RC=7"
echo.
if "%RC%"=="0" (echo Validation PASSED.) else (echo Validation FAILED with exit code %RC%.)
exit /b %RC%

:cannot_derive
echo.
echo ERROR: cannot derive a WSL path from "%WIN_DIR%".
echo   This .bat appears to run from a UNC or WSL filesystem location.
echo   Set PAVEGUARD_PROJECT_DIR to the project path inside WSL instead:
echo     set PAVEGUARD_PROJECT_DIR=/mnt/c/Projects/DLLPRO
exit /b 2

:no_wsl
echo.
echo ERROR: wsl.exe not found on this machine.
echo   WSL is not installed or not on PATH.
echo   Install it from an elevated PowerShell with:  wsl --install
echo   Then re-run this launcher.
exit /b 3

:no_default_distro
echo.
echo ERROR: no default WSL distro is registered.
echo   Install one with:  wsl --install
echo   Or set PAVEGUARD_WSL_DISTRO to an existing distro name.
exit /b 4

:bad_distro
echo.
echo ERROR: WSL distro "%PAVEGUARD_WSL_DISTRO%" is not available.
echo   Registered distros:
wsl.exe -l -v
echo   Fix: set PAVEGUARD_WSL_DISTRO to one of the names above, or
echo   unset the variable to use the default distro.
exit /b 4

:bad_project
echo.
echo ERROR: project directory does not exist inside WSL: %WSL_PROJECT%
echo   Check that the Windows folder is reachable from WSL, then set:
echo     set PAVEGUARD_PROJECT_DIR=/mnt/c/path/to/DLLPRO
echo   and re-run this launcher.
exit /b 5

:no_launcher_script
echo.
echo ERROR: run_paveguard.sh not found in %WSL_PROJECT%
echo   PAVEGUARD_PROJECT_DIR probably points at the wrong folder.
exit /b 5
