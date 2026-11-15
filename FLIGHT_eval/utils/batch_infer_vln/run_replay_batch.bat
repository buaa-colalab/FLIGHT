@echo off
setlocal

set "BASE_DIR=%~dp0"
cd /d "%BASE_DIR%"
set "RUN_NAME=vln"
set "RESULTS_ROOT=%BASE_DIR%results"

@REM Flat run directory (no per-run RUN_ID layer): restarting the replay keeps
@REM the same directories, so a resumed run_batch.bat continues in place.
set "RUN_DIR=%RESULTS_ROOT%\%RUN_NAME%"
set "PHOTO_DIR=%RUN_DIR%\images"
set "CONTROL_DIR=%RUN_DIR%\control"
set "REPLAY_STATE_DIR=%RUN_DIR%\replay"
set "BATCH_CONTROL=%CONTROL_DIR%\.batch_control.json"
set "REPLAY_HEARTBEAT=%REPLAY_STATE_DIR%\.replay_guard.json"
set "REPLAY_WORKER_HEARTBEAT=%REPLAY_STATE_DIR%\.replay_worker.json"
set "REPLAY_GUARD_LOCK=%REPLAY_STATE_DIR%\.replay_guard.lock.json"
set "IMAGES_PER_CHUNK=6"
set "CHUNK_DURATION=3.0"
set "ENABLE_REPLAY_GUARD=1"
set "OFFSCREEN=1"
set "MISSION_RECOVERY_MAX_ATTEMPTS=3"
set "FIRST_PROGRESS_TIMEOUT_SEC=180"
set "PROGRESS_STALL_TIMEOUT_SEC=180"
set "HEARTBEAT_STALE_TIMEOUT_SEC=180"
set "SIM_CLEANUP_SETTLE_SEC=3"

if not exist "%RESULTS_ROOT%" mkdir "%RESULTS_ROOT%"
if not exist "%PHOTO_DIR%" mkdir "%PHOTO_DIR%"
if not exist "%CONTROL_DIR%" mkdir "%CONTROL_DIR%"
if not exist "%REPLAY_STATE_DIR%" mkdir "%REPLAY_STATE_DIR%"

>> "%RUN_DIR%\run_metadata.txt" echo replay_restart=%DATE% %TIME%

echo Starting Batch Replay Mode...
echo Run Name: %RUN_NAME%
echo Run Directory: %RUN_DIR%
echo Photo Directory: %PHOTO_DIR%
echo Watching Control File: %BATCH_CONTROL%
echo Replay Heartbeat: %REPLAY_HEARTBEAT%
echo Replay Worker Heartbeat: %REPLAY_WORKER_HEARTBEAT%
echo Replay Guard Lock: %REPLAY_GUARD_LOCK%
echo Environment Source: .batch_control.json env_id
echo Images Per Chunk: %IMAGES_PER_CHUNK%
echo Chunk Duration: %CHUNK_DURATION%
echo Replay Guard Enabled: %ENABLE_REPLAY_GUARD%
echo Mission Recovery Max Attempts: %MISSION_RECOVERY_MAX_ATTEMPTS%
echo First Progress Timeout Sec: %FIRST_PROGRESS_TIMEOUT_SEC%
echo Progress Stall Timeout Sec: %PROGRESS_STALL_TIMEOUT_SEC%
echo Heartbeat Stale Timeout Sec: %HEARTBEAT_STALE_TIMEOUT_SEC%
echo Sim Cleanup Settle Sec: %SIM_CLEANUP_SETTLE_SEC%
echo Offscreen (Headless) Mode: %OFFSCREEN%

set "OFFSCREEN_ARG="
if /I "%OFFSCREEN%"=="1" set "OFFSCREEN_ARG=--offscreen"

if /I "%ENABLE_REPLAY_GUARD%"=="1" (
    python "%BASE_DIR%replay_guard.py" --save_dir "%PHOTO_DIR%" --batch_control "%BATCH_CONTROL%" --heartbeat-path "%REPLAY_HEARTBEAT%" --worker-heartbeat-path "%REPLAY_WORKER_HEARTBEAT%" --lock-path "%REPLAY_GUARD_LOCK%" --images_per_chunk %IMAGES_PER_CHUNK% --chunk_duration %CHUNK_DURATION% --mission-recovery-max-attempts %MISSION_RECOVERY_MAX_ATTEMPTS% --first-progress-timeout-sec %FIRST_PROGRESS_TIMEOUT_SEC% --progress-stall-timeout-sec %PROGRESS_STALL_TIMEOUT_SEC% --heartbeat-stale-timeout-sec %HEARTBEAT_STALE_TIMEOUT_SEC% --sim-cleanup-settle-sec %SIM_CLEANUP_SETTLE_SEC% %OFFSCREEN_ARG%
) else (
    python "%BASE_DIR%inference_replay_mode.py" --save_dir "%PHOTO_DIR%" --batch_control "%BATCH_CONTROL%" --images_per_chunk %IMAGES_PER_CHUNK% --chunk_duration %CHUNK_DURATION% --heartbeat-path "%REPLAY_HEARTBEAT%" --first-progress-timeout-sec %FIRST_PROGRESS_TIMEOUT_SEC% --progress-stall-timeout-sec %PROGRESS_STALL_TIMEOUT_SEC% %OFFSCREEN_ARG%
)

pause
endlocal
