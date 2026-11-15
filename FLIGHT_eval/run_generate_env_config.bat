@echo off
setlocal

set "BASE_DIR=%~dp0"
cd /d "%BASE_DIR%"

REM ============================================================
REM  Run generate_env_config_batch.py
REM
REM  Usage:
REM    1. Double click to run with defaults below
REM    2. Or pass a scene name as the first argument:
REM         run_generate_env_config.bat ModularBuilding
REM         run_generate_env_config.bat all
REM    3. Edit the user config section to change binaries/output
REM ============================================================

REM ---------- user config ----------
REM Scenes to generate: a single map name, a comma-separated list, or "all".
REM Edit this line, then run this bat directly (no command line args needed).
REM   examples: set "ENV_MAP=Tokyo"
REM             set "ENV_MAP=ModularNeighborhood,DowntownWest"
REM             set "ENV_MAP=all"
set "ENV_MAP=all"

REM UE4 binary path (Collection.exe)
set "UE4_BIN=C:\UnrealEnv\Collection_WinNoEditor_0424_25\Collection\Binaries\Win64\Collection.exe"

REM UE5 binary path (UnrealZoo_UE5_5.exe)
set "UE5_BIN=C:\UnrealZoo_UE5_5_Win64_v1.0.4\UnrealZoo_UE5_5\Binaries\Win64\UnrealZoo_UE5_5.exe"

REM Output folder for generated config JSONs
set "TARGET_DIR=%BASE_DIR%gym_unrealcv\envs\setting\Track"

REM Resolution / offscreen rendering (set OFFSCREEN=1 for headless)
set "RESOLUTION=640x480"
set "OFFSCREEN=0"

REM Extra args (rarely needed, e.g. --display 0 --gpu-id 0)
set "EXTRA_ARGS="
REM ---------- end user config ----------

set "OFFSCREEN_ARG="
if /I "%OFFSCREEN%"=="1" set "OFFSCREEN_ARG=--offscreen"

echo ============================================================
echo  Generate Env Config Batch
echo ============================================================
echo  Scenes          : %ENV_MAP%
echo  UE4 Binary      : %UE4_BIN%
echo  UE5 Binary      : %UE5_BIN%
echo  Target Dir      : %TARGET_DIR%
echo  Resolution      : %RESOLUTION%
echo  Offscreen       : %OFFSCREEN%
echo  Extra Args      : %EXTRA_ARGS%
echo ============================================================

if not exist "%UE4_BIN%" echo [WARN] UE4 binary not found: %UE4_BIN%
if not exist "%UE5_BIN%" echo [WARN] UE5 binary not found: %UE5_BIN%

echo.
echo Starting...
python "%BASE_DIR%generate_env_config_batch.py" --env-map "%ENV_MAP%" --ue4-bin "%UE4_BIN%" --ue5-bin "%UE5_BIN%" --target_dir "%TARGET_DIR%" --resolution %RESOLUTION% %OFFSCREEN_ARG% %EXTRA_ARGS%
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if %EXIT_CODE% NEQ 0 (
    echo ============================================================
    echo  FAILED with exit code %EXIT_CODE%.
    echo ============================================================
) else (
    echo ============================================================
    echo  DONE. Configs saved to: %TARGET_DIR%
    echo ============================================================
)
pause
endlocal
exit /b %EXIT_CODE%
