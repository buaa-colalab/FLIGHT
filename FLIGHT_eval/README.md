# FLIGHT 仿真端闭环评测使用指南

本仓库（`FLIGHT_eval`）是 **FLIGHT 基准的仿真端闭环评测工具**：在 UnrealZoo/UnrealCV 仿真环境中回放无人机飞行、采集图像，与远端 FLIGHT推理服务交互，完成轨迹级指标评测

整个评测采用**双端架构**：


- **仿真端**：运行 UE4/UE5 仿真环境获取飞行图像，按批次把图像发给推理服务，并把服务返回的动作反归一化后追加到轨迹 JSON；循环直至任务完成。最后自动计算指标。
- **推理服务端**：即主仓库 `FLIGHT/`（训练与在线推理代码），通过 `scripts/inference_server_async_vln.sh` / `inference_server_async_lhf.sh` 起一个 HTTP 服务。详见主仓库 [README_CN](../FLIGHT/README_CN.md) 的「在线推理」一节。

## 目录

- [1. 环境安装](#1-环境安装)
- [2. 下载 UE 二进制](#2-下载-ue-二进制)
- [3. 生成场景配置](#3-生成场景配置)
- [4. 启动推理服务](#4-启动推理服务)
- [5. 运行评测（LHF / VLN）](#5-运行评测)
- [6. 输出结构与指标](#6-输出结构与指标)
- [7. 断点续跑与常见问题](#7-断点续跑与常见问题)

## 1. 环境安装

仿真端推荐 **Windows 10/11 + Python 3.10~3.12**（UE 仿真引擎目前以 Windows 版为主；Linux 版二进制亦可）。本仓库根目录已提供 `pyproject.toml`：

```bash
cd FLIGHT_eval
pip install -e .          
```



## 2. 下载 UE 仿真引擎

回放依赖 UnrealZoo 预编译的 UE4/UE5 二进制（内置 UnrealCV 服务）。下载地址（来自 [UnrealZoo](https://github.com/UnrealZoo/unrealzoo-gym)）：

| 包 | 大小 | 下载 |
| --- | ---: | --- |
| UE4_ExampleScene | ~3GB | [ModelScope](https://modelscope.cn/datasets/UnrealZoo/UnrealZoo-UE4/files) |
| UE5_ExampleScene | ~10GB | [ModelScope](https://modelscope.cn/datasets/UnrealZoo/UnrealZoo-UE5/files) |
| UE4_Collection_Preview（60+ 场景） | >48GB | [ModelScope](https://modelscope.cn/datasets/UnrealZoo/UnrealZoo-UE4/files) |
| **UnrealZoo_UE5_5_Win64_V1.0.4（评测用，100+ 场景）** | ~67GB | [百度网盘](https://pan.baidu.com/s/11myDa5iY1xi0OLziOZi-Nw?pwd=ae7w)（ ae7w） |

下载解压后放在任意目录，记下两个可执行文件路径：

```
<extract_dir>/Collection/Binaries/Win64/Collection.exe                        <- UE4
<extract_dir>/UnrealZoo_UE5_5/Binaries/Win64/UnrealZoo_UE5_5.exe               <- UE5
```

## 3. 生成场景配置

首次使用需要为每个场景生成一份 actor/相机/导航信息配置（供 gym_unrealcv 注册环境用）。编辑 [run_generate_env_config.bat](run_generate_env_config.bat) 顶部的用户配置区，将刚才UE仿真引擎的文件路径加入进去：

```bat
set "ENV_MAP=all"                          REM scenes to generate: single name / comma-separated list / all
set "UE4_BIN=C:\<extract_dir>\Collection\Binaries\Win64\Collection.exe"
set "UE5_BIN=C:\<extract_dir>\UnrealZoo_UE5_5\Binaries\Win64\UnrealZoo_UE5_5.exe"
set "TARGET_DIR=%BASE_DIR%gym_unrealcv\envs\setting\Track"   REM output dir (default is fine)
set "RESOLUTION=640x480"
set "OFFSCREEN=0"                          REM set to 1 for headless mode
```

然后**在终端中运行** `./run_generate_env_config.bat`。脚本会启动 UE、逐图扫描 actor 并为每个场景写一份 `<场景名>.json`。已生成的场景会自动跳过，中断后重跑即可续上。


## 4. 启动推理服务

在 GPU 服务器上进入主仓库 `FLIGHT/`，按需修改 `scripts/inference_server_async_vln.sh` / `inference_server_async_lhf.sh` 中的 checkpoint 路径、`--http_port`、`--action_normalization_stats_path`（LHF 脚本未显式传统计文件时，需在启动目录放一份 `action_stat.json`），然后：

```bash
bash scripts/inference_server_async_lhf.sh   # LHF server
bash scripts/inference_server_async_vln.sh   # VLN server
```


## 5. 运行评测

两套评测的使用方式完全一致：**先改配置区三要素（服务器 IP、端口、运行名称），先启动回放端，再启动评测端**。LHF 与 VLN 各自独立，互不影响。

> **自训模型注意**：如果你使用自己选取的数据训练了模型，请先替换 `jsonl/` 目录中的动作归一化统计文件（LHF 对应 `action_stat_lhf.json`，VLN 对应 `action_stat_vln.json`，可由主仓库 `data_tools/compute_action_stats.py` 从你的训练标注计算生成），并同步替换推理服务端加载的统计文件；否则动作反归一化会与训练分布失配，轨迹和指标均不可信。

### 5.1 LHF（Long-Horizon Flow，nDTW 指标）

编辑 [utils/batch_infer_lhf/run_batch.bat](utils/batch_infer_lhf/run_batch.bat) 与 [utils/batch_infer_lhf/run_replay_batch.bat](utils/batch_infer_lhf/run_replay_batch.bat)（两个文件的 `RUN_NAME` 必须一致）：

```bat
set "RUN_NAME=lhf"                REM run name: artifacts go to results\<RUN_NAME>\
set "SERVER_HOST=10.252.129.161"  REM inference server IP
set "SERVER_PORT=5008"            REM must match the server-side --http_port
```

然后按顺序在终端中运行（各开一个终端窗口，**先** `./run_replay_batch.bat` **后** `./run_batch.bat`）：

```bat
1) ./run_replay_batch.bat   REM replay side: waits for the control file to assign missions
2) ./run_batch.bat          REM eval side: start positions -> inference -> visualization -> nDTW
```

`run_batch.bat` 一键完成全流程：从 `eval_unseen_lhf.jsonl` 生成起始位置 → 200 个任务逐个推理 → 轨迹可视化 → 合成视频 → 备份轨迹 → 计算 nDTW → 清理。

### 5.2 VLN（Fine-Grained VLN，SR/OSR/SPL/NE 指标）

编辑 [utils/batch_infer_vln/run_batch.bat](utils/batch_infer_vln/run_batch.bat) 与 [utils/batch_infer_vln/run_replay_batch.bat](utils/batch_infer_vln/run_replay_batch.bat)：

```bat
set "RUN_NAME=vln"
set "SERVER_HOST=10.212.253.216"
set "SERVER_PORT=5007"            REM note: differs from LHF — the VLN server script defaults to 5007
```

启动顺序同上（先 `./run_replay_batch.bat` 后 `./run_batch.bat`）。VLN 额外带有：

- **replay_guard 守护**：回放工作进程崩溃/卡死/心跳丢失时自动重启恢复（每任务最多 3 次），超限则标记失败并跳到下一任务；
- **任务级断点续跑**（`ENABLE_MISSION_RESUME=1`）：已产出 `inference_results_*.json` 的任务自动跳过。

## 6. 输出结构与指标

所有产物统一收在各任务的 `results\` 目录下：

```
results\<RUN_NAME>\
├── start_positions\    start position JSONs of this run (generated from the unseen jsonl)
├── trajectories\       working trajectory JSONs (appended during inference; truncated back to start length by cleanup at the end)
├── inference\          per-mission inference_results_*.json and batch logs
├── images\             replay screenshots (<mission>\chunk_XXXX_<time-span>\frame_XXXX.png)
├── videos\             per-mission mp4 videos composed from screenshots
├── plots\              trajectory figures (VLN also stores GT comparison plots under evaluation\plots)
├── control\            .batch_control.json (two-process mission control file)
├── replay\             replay heartbeat/lock files (VLN)
└── evaluation\
    ├── predictions\    full-trajectory backup (evaluation input, protected from cleanup)
    ├── ndtw\           [LHF] summary.json + per_sample.json (nDTW)
    └── plots\          [VLN] per-mission GT vs prediction comparison plots
```

指标汇总（下表路径均相对各任务文件夹，即 `utils\batch_infer_lhf\` / `utils\batch_infer_vln\`）：

| 任务 | 指标 | 结果位置 | 说明 |
| --- | --- | --- | --- |
| LHF | **nDTW**（mean/median/min/max） | `results\<RUN_NAME>\evaluation\ndtw\summary.json` | DTW 轨迹相似度归一化到 [0,1]，η=300（厘米）；同目录 `per_sample.json` 为逐任务得分 |
| VLN | **SR / OSR / SPL / NE** | `results\<RUN_NAME>\evaluation\predictions\eval_results.json` | 阈值默认 10 m（`THRESHOLD_M`）；含整体与分场景汇总、逐任务明细 |

## 7. 断点续跑与常见问题

**断点续跑**（两套均支持"失败不清空"）：评测中断后直接重新按顺序启动两个 bat 即可——已有轨迹保留，LHF 按"已有轨迹继续、缺失任务补起始位置"恢复；VLN 另有任务级跳过。**想全新开始**：LHF 把 `run_batch.bat` 里 `RESUME_PREVIOUS_RUN` 改为 `0`；VLN 手动删除 `results\<RUN_NAME>\trajectories`。

常见问题：

| 现象 | 原因与处理 |
| --- | --- |
| 回放端启动后评测端报 "waiting for replay images" | 启动顺序反了，先起 `run_replay_batch.bat` |
| 推理请求超时/反复重试 | 网络不通或首帧推理慢；`curl .../health` 排查，必要时调大 `remote_connection.py` 的 `timeout` |
| `env_id is not registered in Gym` | 对应场景没生成配置：回到第 3 步补跑该场景 |
