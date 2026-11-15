# FLIGHT simulation evaluation toolkit

This repository contains the simulation side of **FLIGHT** closed-loop evaluation. It replays drone flights in UnrealZoo/UnrealCV, sends captured images to a FLIGHT inference server, applies the returned actions, and computes trajectory-level metrics. The model and HTTP inference server are maintained in the separate FLIGHT repository.

## Requirements

- Windows 10/11 and Python 3.10–3.12 are recommended for the supplied batch scripts and Windows Unreal executables.
- An UnrealZoo UE4/UE5 build with UnrealCV. The simulator binaries are not included here.
- A reachable FLIGHT inference server with a compatible `/predict` endpoint.

Install the Python package from this directory:

```bash
pip install -e .
```

The package dependencies are declared in `pyproject.toml`. The optional `dev` extra adds `wget` and `docker`.

## Simulator binaries

Download and extract the appropriate UnrealZoo build. The [UnrealZoo project](https://github.com/UnrealZoo/unrealzoo-gym) links to its [UE4](https://modelscope.cn/datasets/UnrealZoo/UnrealZoo-UE4/files) and [UE5](https://modelscope.cn/datasets/UnrealZoo/UnrealZoo-UE5/files) packages. The evaluation build used by this project is also available as [UnrealZoo UE5.5 Win64 v1.0.4](https://pan.baidu.com/s/11myDa5iY1xi0OLziOZi-Nw?pwd=ae7w) (access code `ae7w`). Check the download terms for any simulator assets separately.

The Windows scripts expect executable paths resembling:

```text
<UE4 directory>\Collection\Binaries\Win64\Collection.exe
<UE5 directory>\UnrealZoo_UE5_5\Binaries\Win64\UnrealZoo_UE5_5.exe
```

## Generate scene settings

Edit the configuration block at the top of `run_generate_env_config.bat`:

```bat
set "ENV_MAP=all"
set "UE4_BIN=C:\path\to\Collection.exe"
set "UE5_BIN=C:\path\to\UnrealZoo_UE5_5.exe"
set "TARGET_DIR=%BASE_DIR%gym_unrealcv\envs\setting\Track"
set "RESOLUTION=640x480"
set "OFFSCREEN=0"
```

Run `run_generate_env_config.bat` from a Windows terminal. It launches the simulator and writes one JSON setting file per scene. Existing files are skipped, so the command can be rerun after interruption. The repository already contains setting files, but generating them for your particular simulator build is recommended.

## Start the inference server

In the separate FLIGHT repository, configure the checkpoint, HTTP port, and action normalization statistics in the corresponding server script, then start one of:

```bash
bash scripts/inference_server_async_lhf.sh
bash scripts/inference_server_async_vln.sh
```

The evaluation scripts send requests to `http://<SERVER_HOST>:<SERVER_PORT>/predict`. The server must be reachable from the Windows simulation machine. Use the action statistics from the same training distribution on both sides; the local files are `jsonl/action_stat_lhf.json` and `jsonl/action_stat_vln.json`.

## Run evaluation

Each task has two Windows batch scripts in `utils/batch_infer_lhf/` or `utils/batch_infer_vln/`. In **both** `run_batch.bat` and `run_replay_batch.bat`, set the same `RUN_NAME`. In `run_batch.bat`, set `SERVER_HOST` and `SERVER_PORT` to your inference server. The defaults are port 5008 for LHF and 5007 for VLN.

Open two Windows terminals. Start the replay worker first, then the evaluation driver:

```bat
cd utils\batch_infer_lhf
run_replay_batch.bat
```

```bat
cd utils\batch_infer_lhf
run_batch.bat
```

For VLN, use `utils\batch_infer_vln` in both terminals. The driver creates start positions from `jsonl/eval_unseen_*.jsonl`, runs inference, makes trajectory plots and videos, backs up predictions, and computes the task metrics. VLN includes replay-worker recovery and mission-level resume (`ENABLE_MISSION_RESUME=1`). LHF uses `RESUME_PREVIOUS_RUN=1` by default. Reuse a run name only when you intend to resume its existing results.

### Results and metrics

Artifacts are written under `utils\batch_infer_<task>\results\<RUN_NAME>\`:

```text
start_positions\       generated mission starting points
trajectories\          working trajectory JSON files
inference\             per-mission inference output and logs
images\                replay frames
videos\                composed mission videos
plots\                 trajectory figures
control\               coordination file for the two processes
replay\                replay state and heartbeat (VLN)
evaluation\predictions\   full trajectory backups
evaluation\ndtw\          LHF nDTW results
evaluation\plots\         VLN prediction/ground-truth plots
```

| Task | Metrics | Summary file |
| --- | --- | --- |
| LHF | nDTW (mean, median, minimum, maximum); default `eta=300` cm | `evaluation\ndtw\summary.json` (`per_sample.json` contains mission scores) |
| VLN | SR, OSR, SPL, NE; default success threshold 10 m | `evaluation\predictions\eval_results.json` |

## Troubleshooting

- **No replay images:** Start `run_replay_batch.bat` before `run_batch.bat`, and verify the two `RUN_NAME` values match.
- **Inference times out:** Check network access to the configured host and port, then review the timeout settings in `remote_connection.py`.
- **Gym environment is not registered:** Generate the missing scene settings and check the task's `registered_env_ids.json`.
- **Custom model gives implausible trajectories:** Verify that its training action statistics are used by both the inference server and the local evaluation script.

## Repository status

This repository provides the evaluation scripts and sample data, but a full run also requires the separately hosted Unreal simulator and FLIGHT inference service. See [README.md](README.md) for the Chinese guide.
