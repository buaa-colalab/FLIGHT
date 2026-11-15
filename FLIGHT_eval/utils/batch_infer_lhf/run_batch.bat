@echo off
setlocal EnableDelayedExpansion

set "BASE_DIR=%~dp0"
cd /d "%BASE_DIR%"
set "RUN_NAME=lhf"

@REM Repository root (FLIGHT folder), resolved relative to this script:
@REM FLIGHT_eval\utils\batch_infer_lhf\..\..\.. -> FLIGHT
set "FLIGHT_ROOT=%BASE_DIR%..\..\.."

set "SAVE_DIR=%BASE_DIR%results\%RUN_NAME%"
@REM Action stats for the lhflow dataset (denormalizes model actions before
@REM appending to trajectories). Keep in sync with the UNSEEN/GT JSONL source.
set "ACTION_STAT=%FLIGHT_ROOT%\FLIGHT_eval\jsonl\action_stat_lhf.json"
set "INSTRUCTIONS_JSON=%BASE_DIR%instructions.json"
set "SERVER_HOST=10.252.129.161"
set "SERVER_PORT=5008"
set "MAX_STEPS=10"
set "BATCH_SIZE=2"
set "INITIAL_BATCH_SIZE=4"
set "IMAGES_PER_CHUNK=4"

@REM ---- All run artifacts live under results\<RUN_NAME> ----
@REM results\<RUN_NAME>\
@REM   start_positions\   generated start position JSONs (source of this run)
@REM   trajectories\      working trajectory JSONs (reset each run, truncated at the end)
@REM   inference\         per-mission inference results and batch logs
@REM   images\            replay screenshot chunks
@REM   videos\            composed videos
@REM   plots\             trajectory figures
@REM   evaluation\        trajectory backup + nDTW reports
set "RUN_DIR=%SAVE_DIR%"
set "START_POSITION_DIR=%RUN_DIR%\start_positions"
set "TRAJECTORY_DIR=%RUN_DIR%\trajectories"
set "INFER_LOG_DIR=%RUN_DIR%\inference"
set "RUN_PHOTO_DIR=%RUN_DIR%\images"
set "RUN_VIDEO_DIR=%RUN_DIR%\videos"
set "RUN_PLOT_DIR=%RUN_DIR%\plots"

@REM jsonl data source (start positions are generated from these at run start)
set "JSONL_ROOT=%FLIGHT_ROOT%\FLIGHT_eval\jsonl"
set "UNSEEN_JSONL=%JSONL_ROOT%\eval_unseen_lhf.jsonl"
set "GT_JSONL=%JSONL_ROOT%\eval_gt_lhf.jsonl"
set "NDTW_EXE=%BASE_DIR%compute_ndtw.py"
set "NDTW_ETA=300.0"
set "TMP_JSON_DIR=%RUN_DIR%\evaluation\predictions"
set "NDTW_DIR=%RUN_DIR%\evaluation\ndtw"

@REM 实时打印 Python 日志，避免缓冲导致“看起来像卡住”
set "PYTHONUNBUFFERED=1"

if not exist "%RUN_DIR%" mkdir "%RUN_DIR%"
if not exist "%START_POSITION_DIR%" mkdir "%START_POSITION_DIR%"
if not exist "%TRAJECTORY_DIR%" mkdir "%TRAJECTORY_DIR%"
if not exist "%INFER_LOG_DIR%" mkdir "%INFER_LOG_DIR%"
if not exist "%RUN_PHOTO_DIR%" mkdir "%RUN_PHOTO_DIR%"
if not exist "%RUN_VIDEO_DIR%" mkdir "%RUN_VIDEO_DIR%"
if not exist "%RUN_PLOT_DIR%" mkdir "%RUN_PLOT_DIR%"
if not exist "%TMP_JSON_DIR%" mkdir "%TMP_JSON_DIR%"
if not exist "%NDTW_DIR%" mkdir "%NDTW_DIR%"

@REM ---- Resume detection ----
@REM If a previous run left trajectory JSONs, keep them and resume from that state
@REM (only copy start positions for missions that have no trajectory yet).
@REM Set RESUME_PREVIOUS_RUN=0 to force a clean restart from the JSONL.
set "RESUME_PREVIOUS_RUN=1"
set "RESUME_COUNT=0"
for %%F in ("%TRAJECTORY_DIR%\*.json") do set /a RESUME_COUNT+=1

if "!RESUME_COUNT!"=="0" (
  echo.
  echo No previous run found under %TRAJECTORY_DIR% . Starting fresh from JSONL...
  call :dbg "BEGIN start_position_generate_gt.py"
  python "%BASE_DIR%start_position_generate_gt.py" --input "%UNSEEN_JSONL%" --gt-jsonl "%GT_JSONL%" --output-dir "%START_POSITION_DIR%" --num-positions 4
  set "ERR_SP=!errorlevel!"
  call :dbg "END start_position_generate_gt.py exit_code=!ERR_SP!"
  if not "!ERR_SP!"=="0" (
    echo Failed to generate start positions from JSONL. Aborting.
    pause
    endlocal
    exit /b 1
  )
  for %%F in ("%START_POSITION_DIR%\*.json") do copy /Y "%%~fF" "%TRAJECTORY_DIR%\%%~nxF" >nul
) else if "!RESUME_PREVIOUS_RUN!"=="1" (
  echo.
  echo Found !RESUME_COUNT! existing trajectory JSON(s) from a previous run.
  echo Resuming: existing trajectories are kept, missing ones are generated from JSONL...
  call :dbg "RESUME mode: !RESUME_COUNT! existing trajectory files kept"
  python "%BASE_DIR%start_position_generate_gt.py" --input "%UNSEEN_JSONL%" --gt-jsonl "%GT_JSONL%" --output-dir "%START_POSITION_DIR%" --num-positions 4
  set "ERR_SP=!errorlevel!"
  if not "!ERR_SP!"=="0" (
    echo Failed to generate start positions from JSONL. Aborting.
    pause
    endlocal
    exit /b 1
  )
  for %%F in ("%START_POSITION_DIR%\*.json") do (
    if not exist "%TRAJECTORY_DIR%\%%~nxF" copy /Y "%%~fF" "%TRAJECTORY_DIR%\%%~nxF" >nul
  )
) else (
  echo.
  echo RESUME_PREVIOUS_RUN=0: clearing previous trajectories for a clean restart...
  del /Q "%TRAJECTORY_DIR%\*.json" >nul 2>&1
  python "%BASE_DIR%start_position_generate_gt.py" --input "%UNSEEN_JSONL%" --gt-jsonl "%GT_JSONL%" --output-dir "%START_POSITION_DIR%" --num-positions 4
  set "ERR_SP=!errorlevel!"
  if not "!ERR_SP!"=="0" (
    echo Failed to generate start positions from JSONL. Aborting.
    pause
    endlocal
    exit /b 1
  )
  for %%F in ("%START_POSITION_DIR%\*.json") do copy /Y "%%~fF" "%TRAJECTORY_DIR%\%%~nxF" >nul
)

set "DEBUG_LOG=%RUN_DIR%\run_batch_debug.log"
>>"%DEBUG_LOG%" echo.
>>"%DEBUG_LOG%" echo ========== NEW RUN ==========
call :dbg "run_batch.bat started (cwd=%CD%)"

echo Starting Batch Inference...
echo Run Directory: %RUN_DIR%
echo Trajectory Directory: %TRAJECTORY_DIR%
echo Inference Log Directory: %INFER_LOG_DIR%
echo Photo Directory: %RUN_PHOTO_DIR%
echo Action Stat: %ACTION_STAT%
echo Instructions: %INSTRUCTIONS_JSON%
echo Inference Server: http://%SERVER_HOST%:%SERVER_PORT%/predict
echo Max Steps Per Mission: %MAX_STEPS%
echo Batch Size: %BATCH_SIZE%
echo Initial Batch Size: %INITIAL_BATCH_SIZE%
echo Images Per Chunk: %IMAGES_PER_CHUNK%
set "BATCH_CONTROL=%RUN_DIR%\control\.batch_control.json"
if not exist "%RUN_DIR%\control" mkdir "%RUN_DIR%\control"
echo Batch Control: %BATCH_CONTROL%
echo Debug log file: %DEBUG_LOG%
call :dbg "paths ok, about to run batch_run.py"

call :dbg "BEGIN batch_run.py"
python "%BASE_DIR%batch_run.py" --json_dir "%TRAJECTORY_DIR%" --save_dir "%INFER_LOG_DIR%" --photo_dir "%RUN_PHOTO_DIR%" --action_stat "%ACTION_STAT%" --instructions_json "%INSTRUCTIONS_JSON%" --server_host "%SERVER_HOST%" --server_port %SERVER_PORT% --batch_control "%BATCH_CONTROL%" --max_steps %MAX_STEPS% --batch_size %BATCH_SIZE% --initial_batch_size %INITIAL_BATCH_SIZE% --images_per_chunk %IMAGES_PER_CHUNK%
set "ERR_BATCH=!errorlevel!"
call :dbg "END batch_run.py exit_code=!ERR_BATCH!"
if not "!ERR_BATCH!"=="0" (
  call :dbg "WARNING: batch_run.py returned non-zero, later steps may be meaningless"
)

echo.
echo Visualizing Trajectories...
call :dbg "BEGIN visualize_trajectory.py"
python "%BASE_DIR%visualize_trajectory.py" --target_dir "%TRAJECTORY_DIR%"
set "ERR_V=!errorlevel!"
call :dbg "END visualize_trajectory.py exit_code=!ERR_V!"
if exist "%TRAJECTORY_DIR%\trajectory_plots" (
    if not exist "%RUN_PLOT_DIR%" mkdir "%RUN_PLOT_DIR%"
    robocopy "%TRAJECTORY_DIR%\trajectory_plots" "%RUN_PLOT_DIR%" /E /MOVE >nul
    call :dbg "Moved trajectory plots to %RUN_PLOT_DIR%"
)

echo.
echo Composing Videos from images...
call :dbg "BEGIN composed_videos.py"
python "%BASE_DIR%composed_videos.py" --source_dir "%RUN_PHOTO_DIR%" --output_dir "%RUN_VIDEO_DIR%" --clean
set "ERR_C=!errorlevel!"
call :dbg "END composed_videos.py exit_code=!ERR_C!"

echo.
echo Backing up full trajectory JSONs before cleanup...
call :dbg "BEGIN trajectory backup"
if exist "%TMP_JSON_DIR%\*.json" del /Q "%TMP_JSON_DIR%\*.json" >nul 2>&1
set "BACKUP_OK=1"
for %%F in ("%TRAJECTORY_DIR%\*.json") do (
    copy /Y "%%~fF" "%TMP_JSON_DIR%\%%~nxF" >nul
    if not exist "%TMP_JSON_DIR%\%%~nxF" set "BACKUP_OK=0"
)
if "!BACKUP_OK!"=="1" (
    echo Trajectory backup completed: %TMP_JSON_DIR%
) else (
    echo Trajectory backup FAILED. Skipping nDTW and cleanup to protect full trajectory JSONs.
    pause
    endlocal
    exit /b 1
)
call :dbg "END trajectory backup"

echo.
echo Computing nDTW from JSONL ground truth...
call :dbg "BEGIN compute_ndtw.py"
python "%NDTW_EXE%" --pred-dir "%TMP_JSON_DIR%" --gt-dir "%GT_JSONL%" --eta %NDTW_ETA% --output-json "%NDTW_DIR%\summary.json" --output-per-sample "%NDTW_DIR%\per_sample.json"
set "ERR_N=!errorlevel!"
call :dbg "END compute_ndtw.py exit_code=!ERR_N!"
if not "!ERR_N!"=="0" (
  echo nDTW computation failed. Skipping cleanup to preserve full trajectory JSONs.
  pause
  endlocal
  exit /b 1
)

echo.
echo Cleaning up JSON files in %TRAJECTORY_DIR%...
call :dbg "BEGIN cleanup.py"
python "%BASE_DIR%cleanup.py" --dir "%TRAJECTORY_DIR%"
set "ERR_U=!errorlevel!"
call :dbg "END cleanup.py exit_code=!ERR_U!"

call :dbg "run_batch.bat finished all steps"
echo.
echo If inference seemed stuck: check last lines in %DEBUG_LOG% and console above.
echo Typical causes: waiting for replay images under PHOTO_DIR, or HTTP to inference server hanging ^(see batch_run / remote_connection timeouts^).
pause
endlocal
goto :eof

:dbg
set "MSG=%~1"
echo [DEBUG %date% %time%] !MSG!
>>"%DEBUG_LOG%" echo [DEBUG %date% %time%] !MSG!
exit /b 0
