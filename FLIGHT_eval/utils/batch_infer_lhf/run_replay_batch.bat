@echo off
setlocal

set "BASE_DIR=%~dp0"
cd /d "%BASE_DIR%"
set "RUN_NAME=lhf"

set "PHOTO_DIR=%BASE_DIR%results\%RUN_NAME%\images"
set "BATCH_CONTROL=%BASE_DIR%results\%RUN_NAME%\control\.batch_control.json"
set "IMAGES_PER_CHUNK=4"
set "CHUNK_DURATION=2.0"

if not exist "%PHOTO_DIR%" mkdir "%PHOTO_DIR%"
for %%D in ("%BATCH_CONTROL%") do if not exist "%%~dpD" mkdir "%%~dpD"

echo Starting Batch Replay Mode...
echo Photo Directory: %PHOTO_DIR%
echo Watching Control File: %BATCH_CONTROL%
echo Environment Source: .batch_control.json env_id
echo Images Per Chunk: %IMAGES_PER_CHUNK%
echo Chunk Duration: %CHUNK_DURATION%

python "%BASE_DIR%inference_replay_mode.py" --save_dir "%PHOTO_DIR%" --batch_control "%BATCH_CONTROL%" --images_per_chunk %IMAGES_PER_CHUNK% --chunk_duration %CHUNK_DURATION%

pause
endlocal
