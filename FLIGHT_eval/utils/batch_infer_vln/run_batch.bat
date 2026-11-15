@echo off
setlocal

set "BASE_DIR=%~dp0"
cd /d "%BASE_DIR%"
set "RUN_NAME=vln"
set "RESULTS_ROOT=%BASE_DIR%results"

@REM Repository root (FLIGHT folder), resolved relative to this script:
@REM FLIGHT_eval\utils\batch_infer_vln\..\..\.. -> FLIGHT
set "FLIGHT_ROOT=%BASE_DIR%..\..\.."
set "JSONL_ROOT=%FLIGHT_ROOT%\FLIGHT_eval\jsonl"
set "UNSEEN_JSONL=%JSONL_ROOT%\eval_unseen_vln.jsonl"
set "GT_JSONL=%JSONL_ROOT%\eval_gt_vln.jsonl"

@REM Flat run directory (no per-run RUN_ID layer): re-running run_batch.bat
@REM resumes the previous run in place; a failed run's trajectories are kept.
set "RUN_DIR=%RESULTS_ROOT%\%RUN_NAME%"
set "START_POSITION_DIR=%RUN_DIR%\start_positions"
set "JSON_DIR=%RUN_DIR%\trajectories"
set "SAVE_DIR=%RUN_DIR%\inference"
set "PHOTO_DIR=%RUN_DIR%\images"
set "VIDEO_DIR=%RUN_DIR%\videos"
set "CONTROL_DIR=%RUN_DIR%\control"
set "REPLAY_STATE_DIR=%RUN_DIR%\replay"
set "EVALUATION_DIR=%RUN_DIR%\evaluation"
set "ACTION_STAT=%JSONL_ROOT%\action_stat_vln.json"
set "INSTRUCTIONS_JSON=%BASE_DIR%instructions.json"
set "ENABLE_MISSION_RESUME=1"
set "ENABLE_TMP_JSON_BACKUP=1"
set "TMP_JSON_DIR=%EVALUATION_DIR%\predictions"
set "ENABLE_STALL_PROTECTION=1"
set "ENABLE_RETRY_FAILED_ONLY=0"
set "FAILED_LOG_DIR=%SAVE_DIR%\_batch_logs"
set "REPLAY_HEARTBEAT=%REPLAY_STATE_DIR%\.replay_guard.json"
set "BATCH_CONTROL=%CONTROL_DIR%\.batch_control.json"
set "FIRST_IMAGE_TIMEOUT_SEC=180"
set "IMAGE_PROGRESS_TIMEOUT_SEC=180"
set "SERVER_HOST=10.212.253.216"
set "SERVER_PORT=5007"
set "MAX_STEPS=150"
set "BATCH_SIZE=2"
set "INITIAL_BATCH_SIZE=6"
set "IMAGES_PER_CHUNK=6"
set "THRESHOLD_M=10.0"
set "PLOT_DIR=%EVALUATION_DIR%\plots"
set "EVAL_PRED_DIR=%TMP_JSON_DIR%"

if not exist "%START_POSITION_DIR%" mkdir "%START_POSITION_DIR%"
if not exist "%JSON_DIR%" mkdir "%JSON_DIR%"
if not exist "%SAVE_DIR%" mkdir "%SAVE_DIR%"
if not exist "%PHOTO_DIR%" mkdir "%PHOTO_DIR%"
if not exist "%VIDEO_DIR%" mkdir "%VIDEO_DIR%"
if not exist "%CONTROL_DIR%" mkdir "%CONTROL_DIR%"
if not exist "%REPLAY_STATE_DIR%" mkdir "%REPLAY_STATE_DIR%"
if not exist "%EVALUATION_DIR%" mkdir "%EVALUATION_DIR%"
if not exist "%TMP_JSON_DIR%" mkdir "%TMP_JSON_DIR%"

echo Generating start position JSONs from eval_unseen JSONL...
echo Unseen JSONL: %UNSEEN_JSONL%
echo Start Position Directory: %START_POSITION_DIR%
python "%BASE_DIR%start_position_generate_gt.py" --input "%UNSEEN_JSONL%" --gt-jsonl "%GT_JSONL%" --output-dir "%START_POSITION_DIR%" --fps 4 --num-positions 6
if errorlevel 1 goto generation_failed

for %%F in ("%START_POSITION_DIR%\*.json") do (
    if not exist "%JSON_DIR%\%%~nxF" copy /Y "%%~fF" "%JSON_DIR%\%%~nxF" >nul
)

echo Starting Batch Inference...
echo Run Name: %RUN_NAME%
echo Run Directory: %RUN_DIR%
echo Start Position Directory: %START_POSITION_DIR%
echo JSON Directory: %JSON_DIR%
echo Save Directory: %SAVE_DIR%
echo Photo Directory: %PHOTO_DIR%
echo Action Stat: %ACTION_STAT%
echo Instructions: %INSTRUCTIONS_JSON%
echo GT JSONL: %GT_JSONL%
echo Max Steps Per Mission: %MAX_STEPS%
echo Batch Size: %BATCH_SIZE%
echo Initial Batch Size: %INITIAL_BATCH_SIZE%
echo Images Per Chunk: %IMAGES_PER_CHUNK%
echo Success Threshold: %THRESHOLD_M% m
echo Batch Control: %BATCH_CONTROL%
echo Mission Resume Enabled: %ENABLE_MISSION_RESUME%
echo Tmp JSON Backup Enabled: %ENABLE_TMP_JSON_BACKUP%
echo Evaluation Predictions: %TMP_JSON_DIR%
echo Stall Protection Enabled: %ENABLE_STALL_PROTECTION%
echo Retry Failed Only: %ENABLE_RETRY_FAILED_ONLY%
echo Failed Log Directory: %FAILED_LOG_DIR%
echo Replay Heartbeat: %REPLAY_HEARTBEAT%
echo First Image Timeout Sec: %FIRST_IMAGE_TIMEOUT_SEC%
echo Image Progress Timeout Sec: %IMAGE_PROGRESS_TIMEOUT_SEC%
set "MISSION_RESUME_ARG=--resume-missions"
if /I "%ENABLE_MISSION_RESUME%"=="0" set "MISSION_RESUME_ARG=--no-resume-missions"
set "STALL_PROTECTION_ARG=--enable-stall-protection"
if /I "%ENABLE_STALL_PROTECTION%"=="0" set "STALL_PROTECTION_ARG=--disable-stall-protection"
set "RETRY_FAILED_ONLY_ARG="
if /I "%ENABLE_RETRY_FAILED_ONLY%"=="1" set "RETRY_FAILED_ONLY_ARG=--retry-failed-only"

python "%BASE_DIR%batch_run.py" --json_dir "%JSON_DIR%" --save_dir "%SAVE_DIR%" --photo_dir "%PHOTO_DIR%" --action_stat "%ACTION_STAT%" --instructions_json "%INSTRUCTIONS_JSON%" --server_host "%SERVER_HOST%" --server_port %SERVER_PORT% --batch_control "%BATCH_CONTROL%" --heartbeat_path "%REPLAY_HEARTBEAT%" --failed-log-dir "%FAILED_LOG_DIR%" --max_steps %MAX_STEPS% --batch_size %BATCH_SIZE% --initial_batch_size %INITIAL_BATCH_SIZE% --images_per_chunk %IMAGES_PER_CHUNK% --first-image-timeout-sec %FIRST_IMAGE_TIMEOUT_SEC% --image-progress-timeout-sec %IMAGE_PROGRESS_TIMEOUT_SEC% %MISSION_RESUME_ARG% %STALL_PROTECTION_ARG% %RETRY_FAILED_ONLY_ARG%
if errorlevel 1 goto batch_failed

echo.
echo Visualizing Trajectories...
python "%BASE_DIR%visualize_trajectory.py" --target_dir "%JSON_DIR%"

echo.
echo Composing Videos from images...
python "%BASE_DIR%composed_videos.py" --source_dir "%PHOTO_DIR%" --output_dir "%VIDEO_DIR%" --clean

if /I "%ENABLE_TMP_JSON_BACKUP%"=="1" (
    echo.
    echo Backing up full trajectory JSONs to tmp...
    if not exist "%TMP_JSON_DIR%\" (
        mkdir "%TMP_JSON_DIR%"
        if not exist "%TMP_JSON_DIR%\" goto tmp_backup_failed
    )
    if exist "%TMP_JSON_DIR%\*.json" (
        del /Q "%TMP_JSON_DIR%\*.json" >nul 2>&1
        if errorlevel 1 goto tmp_backup_failed
    )
    if exist "%JSON_DIR%\*.json" (
        for %%F in ("%JSON_DIR%\*.json") do (
            copy /Y "%%~fF" "%TMP_JSON_DIR%\%%~nxF" >nul
            if not exist "%TMP_JSON_DIR%\%%~nxF" goto tmp_backup_failed
        )
        echo Tmp JSON backup completed: %TMP_JSON_DIR%
        set "EVAL_PRED_DIR=%TMP_JSON_DIR%"
    ) else (
        echo No JSON files found in %JSON_DIR% for tmp backup.
    )
) else (
    echo.
    echo Tmp JSON backup disabled.
)

echo.
echo Evaluating trajectories...
echo Prediction Directory: %EVAL_PRED_DIR%
python "%BASE_DIR%evaluate_vln.py" --gt_dir "%GT_JSONL%" --pred_dir "%EVAL_PRED_DIR%" --threshold %THRESHOLD_M% --plot_dir "%PLOT_DIR%"
if errorlevel 1 goto eval_failed

echo.
echo Cleaning up JSON files in %JSON_DIR%...
python "%BASE_DIR%cleanup.py" --dir "%JSON_DIR%"

goto done

:tmp_backup_failed
echo.
echo Tmp JSON backup failed. Skipping cleanup to protect full trajectory JSONs.
pause
endlocal
exit /b 1

:generation_failed
echo.
echo Failed to generate start position JSONs from eval_unseen.
pause
endlocal
exit /b 1

:eval_failed
echo.
echo Evaluation failed. Skipping cleanup to preserve full trajectory JSONs.
pause
endlocal
exit /b 1

:batch_failed
echo.
echo Batch run failed or replay supervisor was lost. Skipping post-processing to preserve full trajectory JSONs.
pause
endlocal
exit /b 1

:done
pause
endlocal
