from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2

from bootstrap_paths import inject_project_root, resolve_batch_path

inject_project_root(__file__)

import gym
from gym_unrealcv.envs.wrappers import augmentation, configUE, early_done, monitor, time_dilation
import env_config
from env_registry import (
    EnvRegistryError,
    extract_env_name,
    load_registered_env_names,
    normalize_env_reference,
)


DEFAULT_REPLAY_SAVE_DIR = resolve_batch_path(os.path.join("tests", "default_run"))
DEFAULT_FIRST_PROGRESS_TIMEOUT_SEC = 60.0
DEFAULT_PROGRESS_STALL_TIMEOUT_SEC = 60.0
DEFAULT_IDLE_POLL_INTERVAL = 0.5
DEFAULT_HEARTBEAT_FILENAME = ".replay_guard.json"
DEFAULT_ATOMIC_WRITE_RETRIES = 8
DEFAULT_ATOMIC_WRITE_RETRY_DELAY_SEC = 0.05
WORKER_EXIT_STALLED = 20
WORKER_EXIT_ERROR = 21

UE4 = False
Use_cam_0 = False

_CREATE_NO_WINDOW = 0x08000000
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_NEW_CONSOLE = 0x00000010
_headless_patch_applied = False


def _apply_headless_launcher_patch():
    """Patch unrealcv launcher to suppress the simulator window on Windows.

    -RenderOffScreen tells UE to render to an offscreen buffer but does not
    hide the native Win32 window.  The launcher uses start_new_session=True
    which on Windows maps to CREATE_NEW_PROCESS_GROUP – incompatible with
    passing creationflags directly.  We replace Popen inside the launcher
    module so that start_new_session is converted to its creationflags
    equivalent, CREATE_NO_WINDOW is added, and the mutually-exclusive
    CREATE_NEW_CONSOLE flag is cleared.

    The function is idempotent: repeated calls from multiple env builds in
    the same process are safe and only install the patch once.
    """
    global _headless_patch_applied
    if _headless_patch_applied:
        return
    # Mark applied before the early returns so non-Windows processes are also
    # protected from stacking patches if the platform check is somehow retried.
    _headless_patch_applied = True

    if sys.platform != "win32":
        return

    try:
        from unrealcv import launcher as _ue_launcher
    except ImportError:
        return

    _orig_popen = _ue_launcher.subprocess.Popen

    def _patched_popen(*args, **kwargs):
        flags = kwargs.pop("creationflags", 0)
        if kwargs.pop("start_new_session", False):
            flags |= _CREATE_NEW_PROCESS_GROUP
        flags &= ~_CREATE_NEW_CONSOLE  # mutually exclusive with CREATE_NO_WINDOW
        flags |= _CREATE_NO_WINDOW
        return _orig_popen(*args, creationflags=flags, **kwargs)

    _ue_launcher.subprocess.Popen = _patched_popen


class MissionStalledError(RuntimeError):
    """Raised when replay worker detects local mission progress has stalled."""


def _configure_scene_flags(env_id):
    global UE4, Use_cam_0

    scene = extract_env_name(env_id)
    Use_cam_0 = False

    if scene in env_config.UE4_Sence:
        UE4 = True
        if scene in ("DowntownWest", "ModularNeighborhood"):
            Use_cam_0 = True
    elif scene in env_config.UE5_Sence:
        UE4 = False
    else:
        raise ValueError(f"Invalid environment map: {scene}")


def _normalize_supported_env(env_reference, supported_env_names):
    env_name, env_id = normalize_env_reference(env_reference, supported_env_names)
    return env_name, env_id


def _read_json_file(path):
    if not path or not os.path.exists(path):
        return None

    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return None


def _should_retry_atomic_write(exc):
    if isinstance(exc, PermissionError):
        return True

    if isinstance(exc, OSError) and getattr(exc, "winerror", None) in (5, 32):
        return True

    return False


def _unique_temp_json_path(path):
    return f"{path}.{os.getpid()}.{time.time_ns()}.tmp"


def _write_json_atomic(path, payload, label):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    last_exc = None
    for attempt in range(DEFAULT_ATOMIC_WRITE_RETRIES):
        temp_file = _unique_temp_json_path(path)
        try:
            with open(temp_file, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, ensure_ascii=False)
            os.replace(temp_file, path)
            return
        except Exception as exc:
            last_exc = exc
            try:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
            except OSError:
                pass

            if not _should_retry_atomic_write(exc) or attempt >= (DEFAULT_ATOMIC_WRITE_RETRIES - 1):
                break

            time.sleep(DEFAULT_ATOMIC_WRITE_RETRY_DELAY_SEC * (attempt + 1))

    print(f">>> Warning: failed to write {label} {path}: {last_exc}")


def _default_heartbeat_path(control_file):
    if not control_file:
        return None
    return os.path.join(os.path.dirname(os.path.abspath(control_file)), DEFAULT_HEARTBEAT_FILENAME)


def _write_batch_control(
    control_file,
    mission_name,
    json_path,
    photo_dir,
    status,
    env_id="",
    error=None,
):
    if not control_file:
        return

    data = {
        "mission_name": mission_name,
        "json_path": json_path,
        "photo_dir": photo_dir,
        "env_id": env_id or "",
        "status": status,
        "timestamp": time.time(),
    }
    if error:
        data["error"] = error

    _write_json_atomic(control_file, data, "batch control")


def _write_worker_heartbeat(
    heartbeat_path,
    mission_name,
    worker_state,
    worker_pid,
    recovery_attempt,
    last_progress_at=None,
    processed_point=-1,
    env_id="",
    error=None,
):
    if not heartbeat_path:
        return

    payload = {
        "mission_name": mission_name or "",
        "worker_state": worker_state,
        "worker_pid": int(worker_pid) if worker_pid is not None else None,
        "last_seen_at": time.time(),
        "last_progress_at": last_progress_at,
        "processed_point": int(processed_point) if processed_point is not None else -1,
        "recovery_attempt": int(recovery_attempt),
        "env_id": env_id or "",
    }
    if error:
        payload["error"] = error

    _write_json_atomic(heartbeat_path, payload, "worker heartbeat")


def _close_env(env):
    if env is None:
        return

    try:
        env.close()
    except Exception as exc:
        print(f">>> Warning: failed to close environment cleanly: {exc}")


def _build_replay_env(env_reference, args, supported_env_names):
    env_name, validated_env_id = _normalize_supported_env(env_reference, supported_env_names)
    _configure_scene_flags(validated_env_id)

    offscreen = getattr(args, "offscreen", False)
    if offscreen:
        _apply_headless_launcher_patch()

    env = None
    try:
        env = gym.make(validated_env_id)
        if int(args.time_dilation) > 0:
            env = time_dilation.TimeDilationWrapper(env, args.time_dilation)
        if int(args.early_done) > 0:
            env = early_done.EarlyDoneWrapper(env, args.early_done)
        if args.monitor:
            env = monitor.DisplayWrapper(env)

        env.unwrapped.agents_category = ["drone"]
        env = configUE.ConfigUEWrapper(env, resolution=(640, 480), offscreen=offscreen)
        env = augmentation.RandomPopulationWrapper(env, 2, 2, random_target=False)

        env.seed(int(args.seed))
        print(f"Initializing environment for {env_name} ({validated_env_id})...")
        env.reset()

        drone_id = env.unwrapped.player_list[0]
        env.unwrapped.unrealcv.set_viewport(drone_id)
        env.unwrapped.unrealcv.set_phy(drone_id, 0)
        return env, env_name, validated_env_id
    except Exception:
        _close_env(env)
        raise


def _control_transition(control_file, mission_name, json_path):
    if not control_file:
        return None

    cdata = _read_json_file(control_file)
    if not isinstance(cdata, dict):
        return None

    status = cdata.get("status")
    control_mission = cdata.get("mission_name")
    control_json = cdata.get("json_path")

    if status == "all_done":
        return "all_done"
    if control_mission != mission_name or control_json != json_path:
        return "switched"
    if status == "done":
        return "done"
    if status == "failed":
        return "failed"
    if status != "active":
        return "switched"
    return None


def _extract_positions(data):
    positions = []
    if isinstance(data, list):
        if data and isinstance(data[0], dict) and "response" in data[0]:
            for item in data:
                response = item.get("response")
                if isinstance(response, dict) and isinstance(response.get("positions"), list):
                    positions.extend(response["positions"])
        else:
            positions = data
    elif isinstance(data, dict):
        positions = data.get("positions", [])
    return positions if isinstance(positions, list) else []


def process_dynamic_json(
    env,
    json_path,
    base_save_dir,
    mission_name,
    mission_env_id,
    poll_interval=0.2,
    move_interval=0.5,
    images_per_chunk=4,
    chunk_duration=2.0,
    control_file=None,
    heartbeat_path=None,
    first_progress_timeout_sec=DEFAULT_FIRST_PROGRESS_TIMEOUT_SEC,
    progress_stall_timeout_sec=DEFAULT_PROGRESS_STALL_TIMEOUT_SEC,
    recovery_attempt=0,
    worker_pid=None,
):
    save_dir = os.path.join(base_save_dir, mission_name)
    os.makedirs(save_dir, exist_ok=True)

    next_idx = 0
    initial_len = None
    drone_id = env.unwrapped.player_list[0]
    last_mod_time = 0
    mission_started_monotonic = time.monotonic()
    last_progress_monotonic = None
    last_progress_at = None
    first_progress_timeout = float(first_progress_timeout_sec)
    progress_stall_timeout = float(progress_stall_timeout_sec)

    def _raise_if_replay_progress_stalled(now, reason, available_points=None):
        if progress_stall_timeout <= 0 or last_progress_monotonic is None:
            return

        stalled_for = now - last_progress_monotonic
        if stalled_for <= progress_stall_timeout:
            return

        available_text = "" if available_points is None else f" (available_points={available_points})"
        raise MissionStalledError(
            f"{reason} for {stalled_for:.1f}s after processed point {next_idx - 1}"
            f"{available_text} on mission {mission_name}"
        )

    print(f"\n>>> Watching file: {json_path}")
    print(f"Output directory: {save_dir}")

    while True:
        transition = _control_transition(control_file, mission_name, json_path)
        if transition:
            return transition

        now = time.monotonic()
        if last_progress_monotonic is None and (now - mission_started_monotonic) > first_progress_timeout:
            raise MissionStalledError(
                f"no replay progress observed within {first_progress_timeout:.1f}s "
                f"for mission {mission_name}"
            )

        try:
            if os.path.exists(json_path):
                current_mod_time = os.path.getmtime(json_path)
                if current_mod_time == last_mod_time:
                    _raise_if_replay_progress_stalled(now, "no new replay points observed")
                    _write_worker_heartbeat(
                        heartbeat_path,
                        mission_name,
                        "running",
                        worker_pid,
                        recovery_attempt,
                        last_progress_at=last_progress_at,
                        processed_point=next_idx - 1,
                        env_id=mission_env_id,
                    )
                    time.sleep(poll_interval)
                    continue
                last_mod_time = current_mod_time
            else:
                _raise_if_replay_progress_stalled(now, "replay JSON missing after last progress")
                _write_worker_heartbeat(
                    heartbeat_path,
                    mission_name,
                    "running",
                    worker_pid,
                    recovery_attempt,
                    last_progress_at=last_progress_at,
                    processed_point=next_idx - 1,
                    env_id=mission_env_id,
                )
                time.sleep(poll_interval)
                continue

            with open(json_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except Exception:
            _raise_if_replay_progress_stalled(now, "replay JSON unreadable after last progress")
            _write_worker_heartbeat(
                heartbeat_path,
                mission_name,
                "running",
                worker_pid,
                recovery_attempt,
                last_progress_at=last_progress_at,
                processed_point=next_idx - 1,
                env_id=mission_env_id,
            )
            time.sleep(poll_interval)
            continue

        positions = _extract_positions(data)

        if initial_len is None:
            initial_len = len(positions)
            print(f"[Info] initial points count: {initial_len}")

        if next_idx >= len(positions):
            _raise_if_replay_progress_stalled(now, "no new replay points observed", len(positions))

        if next_idx < len(positions) and last_progress_monotonic is not None:
            stalled_for = time.monotonic() - last_progress_monotonic
            if progress_stall_timeout > 0 and stalled_for > progress_stall_timeout:
                raise MissionStalledError(
                    f"pending replay points stalled for {stalled_for:.1f}s "
                    f"on mission {mission_name}"
                )

        _write_worker_heartbeat(
            heartbeat_path,
            mission_name,
            "running",
            worker_pid,
            recovery_attempt,
            last_progress_at=last_progress_at,
            processed_point=next_idx - 1,
            env_id=mission_env_id,
        )

        while next_idx < len(positions):
            transition = _control_transition(control_file, mission_name, json_path)
            if transition:
                return transition

            point = positions[next_idx]
            state = point.get("state") if isinstance(point, dict) else None
            if not state or len(state) < 2:
                next_idx += 1
                _write_worker_heartbeat(
                    heartbeat_path,
                    mission_name,
                    "running",
                    worker_pid,
                    recovery_attempt,
                    last_progress_at=last_progress_at,
                    processed_point=next_idx - 1,
                    env_id=mission_env_id,
                )
                continue

            loc = state[0]
            rot = state[1]
            if not isinstance(loc, list) or len(loc) < 3 or not isinstance(rot, list) or len(rot) < 3:
                next_idx += 1
                _write_worker_heartbeat(
                    heartbeat_path,
                    mission_name,
                    "running",
                    worker_pid,
                    recovery_attempt,
                    last_progress_at=last_progress_at,
                    processed_point=next_idx - 1,
                    env_id=mission_env_id,
                )
                continue

            rot_converted = [rot[2], rot[1], rot[0]]

            chunk_idx = next_idx // images_per_chunk
            frame_in_chunk = next_idx % images_per_chunk
            start_time = chunk_idx * chunk_duration
            end_time = (chunk_idx + 1) * chunk_duration
            chunk_dirname = f"chunk_{chunk_idx:04d}_{start_time:.1f}s-{end_time:.1f}s"
            chunk_path = os.path.join(save_dir, chunk_dirname)
            os.makedirs(chunk_path, exist_ok=True)

            img_name = f"frame_{frame_in_chunk:04d}.png"
            full_path = os.path.join(chunk_path, img_name)

            _write_worker_heartbeat(
                heartbeat_path,
                mission_name,
                "running",
                worker_pid,
                recovery_attempt,
                last_progress_at=last_progress_at,
                processed_point=next_idx - 1,
                env_id=mission_env_id,
            )

            try:
                env.unwrapped.unrealcv.set_obj_location(drone_id, loc)
                env.unwrapped.unrealcv.set_obj_rotation(drone_id, rot_converted)

                _GET_IMAGE_RETRIES = 3
                _GET_IMAGE_RETRY_DELAY = 0.5
                img_data = None
                for _attempt in range(_GET_IMAGE_RETRIES):
                    if Use_cam_0:
                        img_data = env.unwrapped.unrealcv.get_image(0, "lit")
                    elif not UE4:
                        img_data = env.unwrapped.unrealcv.get_image(2, "lit")
                    else:
                        img_data = env.unwrapped.unrealcv.get_image(1, "lit")
                    if img_data is not None:
                        break
                    if _attempt < _GET_IMAGE_RETRIES - 1:
                        print(f"[Warn] get_image returned None at point {next_idx}, retry {_attempt + 1}/{_GET_IMAGE_RETRIES - 1}")
                        time.sleep(_GET_IMAGE_RETRY_DELAY)

                if img_data is None:
                    raise MissionStalledError(
                        f"capture point {next_idx} returned no image data after {_GET_IMAGE_RETRIES} attempts"
                    )

                if img_data.ndim == 3 and img_data.shape[2] == 4:
                    write_ok = cv2.imwrite(full_path, cv2.cvtColor(img_data, cv2.COLOR_BGRA2BGR))
                else:
                    write_ok = cv2.imwrite(full_path, img_data)

                if not write_ok or not os.path.exists(full_path):
                    raise MissionStalledError(
                        f"capture point {next_idx} failed to write image {full_path}"
                    )
            except Exception as exc:
                raise MissionStalledError(f"capture point {next_idx} failed: {exc}") from exc

            print(f"[Info] processed point #{next_idx} -> {img_name}")
            next_idx += 1
            last_progress_monotonic = time.monotonic()
            last_progress_at = time.time()
            _write_worker_heartbeat(
                heartbeat_path,
                mission_name,
                "running",
                worker_pid,
                recovery_attempt,
                last_progress_at=last_progress_at,
                processed_point=next_idx - 1,
                env_id=mission_env_id,
            )
            time.sleep(move_interval)

        time.sleep(poll_interval)


def run_batch_replay_mode(args, supported_env_names):
    control_file = args.batch_control
    heartbeat_path = args.heartbeat_path or _default_heartbeat_path(control_file)
    worker_pid = os.getpid()

    print("=== Batch Replay Worker Started ===")
    print(f"Watching control file: {control_file}")
    print(f"Heartbeat path: {heartbeat_path}")
    print("Environment will be selected from `.batch_control.json` env_id.")

    base_save_dir = args.save_dir
    os.makedirs(base_save_dir, exist_ok=True)

    current_env = None
    current_env_name = None
    current_env_id = None
    _write_worker_heartbeat(heartbeat_path, "", "idle", worker_pid, args.recovery_attempt)

    try:
        while True:
            if not os.path.exists(control_file):
                _write_worker_heartbeat(heartbeat_path, "", "idle", worker_pid, args.recovery_attempt)
                time.sleep(DEFAULT_IDLE_POLL_INTERVAL)
                continue

            data = _read_json_file(control_file)
            if not isinstance(data, dict):
                _write_worker_heartbeat(heartbeat_path, "", "idle", worker_pid, args.recovery_attempt)
                time.sleep(DEFAULT_IDLE_POLL_INTERVAL)
                continue

            status = data.get("status")
            mission_name = data.get("mission_name")
            json_path = data.get("json_path")
            mission_photo_dir = data.get("photo_dir")
            mission_env_ref = data.get("env_id")

            if status == "all_done":
                print("\n>>> All missions completed. Exiting worker.")
                _write_worker_heartbeat(heartbeat_path, "", "idle", worker_pid, args.recovery_attempt)
                return 0

            if status != "active" or not mission_name or not json_path:
                _write_worker_heartbeat(heartbeat_path, "", "idle", worker_pid, args.recovery_attempt)
                time.sleep(DEFAULT_IDLE_POLL_INTERVAL)
                continue

            print(f"\n>>> Starting new mission: {mission_name}")

            if not os.path.exists(json_path):
                print(f"Waiting for JSON file: {json_path}")
                _write_worker_heartbeat(
                    heartbeat_path,
                    mission_name,
                    "starting",
                    worker_pid,
                    args.recovery_attempt,
                    env_id=mission_env_ref or "",
                )
                time.sleep(1)
                continue

            try:
                mission_env_name, mission_env_id = _normalize_supported_env(
                    mission_env_ref, supported_env_names
                )
            except ValueError as exc:
                print(f">>> Invalid env_id for mission {mission_name}: {exc}")
                _write_batch_control(
                    control_file,
                    mission_name,
                    json_path,
                    mission_photo_dir,
                    "failed",
                    mission_env_ref,
                    error=str(exc),
                )
                _write_worker_heartbeat(
                    heartbeat_path,
                    mission_name,
                    "failed",
                    worker_pid,
                    args.recovery_attempt,
                    env_id=mission_env_ref or "",
                    error=str(exc),
                )
                time.sleep(DEFAULT_IDLE_POLL_INTERVAL)
                continue

            if current_env is None or mission_env_id != current_env_id:
                _write_worker_heartbeat(
                    heartbeat_path,
                    mission_name,
                    "starting",
                    worker_pid,
                    args.recovery_attempt,
                    env_id=mission_env_id,
                )

                if current_env is not None and mission_env_id != current_env_id:
                    print(
                        f">>> Switching environment: "
                        f"{current_env_name} ({current_env_id}) -> {mission_env_name} ({mission_env_id})"
                    )
                    _close_env(current_env)
                    current_env = None
                    current_env_name = None
                    current_env_id = None

                try:
                    current_env, current_env_name, current_env_id = _build_replay_env(
                        mission_env_id,
                        args,
                        supported_env_names,
                    )
                except Exception as exc:
                    raise MissionStalledError(
                        f"failed to initialize replay environment for {mission_name}: {exc}"
                    ) from exc

            result = process_dynamic_json(
                current_env,
                json_path,
                base_save_dir,
                mission_name=mission_name,
                mission_env_id=mission_env_id,
                poll_interval=args.poll_interval,
                move_interval=args.move_interval,
                images_per_chunk=args.images_per_chunk,
                chunk_duration=args.chunk_duration,
                control_file=control_file,
                heartbeat_path=heartbeat_path,
                first_progress_timeout_sec=args.first_progress_timeout_sec,
                progress_stall_timeout_sec=args.progress_stall_timeout_sec,
                recovery_attempt=args.recovery_attempt,
                worker_pid=worker_pid,
            )

            if result == "done":
                print(f">>> Finished mission: {mission_name}")
            elif result == "failed":
                print(f">>> Mission marked as failed by control file: {mission_name}")
            elif result == "switched":
                print(f">>> Control switched to another mission while processing {mission_name}.")
            elif result == "all_done":
                print("\n>>> All missions completed during mission processing. Exiting worker.")
                _write_worker_heartbeat(heartbeat_path, "", "idle", worker_pid, args.recovery_attempt)
                return 0

            _write_worker_heartbeat(heartbeat_path, "", "idle", worker_pid, args.recovery_attempt)
            time.sleep(0.1)
    finally:
        _close_env(current_env)


def run_replay_mode(env, args):
    target_path = args.load_file
    if not target_path or not os.path.exists(target_path):
        print(f"Error: Path does not exist -> {target_path}")
        return 1

    base_save_dir = args.save_dir
    os.makedirs(base_save_dir, exist_ok=True)
    print("=== Physics disabled, listening for new positions ===")

    if not os.path.isfile(target_path) or not target_path.endswith(".json"):
        print("Error: please provide a single JSON file path.")
        return 1

    result = process_dynamic_json(
        env,
        target_path,
        base_save_dir,
        mission_name=Path(target_path).stem,
        mission_env_id=args.env_id,
        poll_interval=args.poll_interval,
        move_interval=args.move_interval,
        images_per_chunk=args.images_per_chunk,
        chunk_duration=args.chunk_duration,
        heartbeat_path=args.heartbeat_path,
        first_progress_timeout_sec=args.first_progress_timeout_sec,
        progress_stall_timeout_sec=args.progress_stall_timeout_sec,
        recovery_attempt=args.recovery_attempt,
        worker_pid=os.getpid(),
    )
    print(f"Replay mode completed with status: {result}")
    return 0


def _main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--env_id", default="UnrealTrack-DowntownWest-ContinuousColor-v0")
    parser.add_argument("-s", "--seed", default=0)
    parser.add_argument("-t", "--time_dilation", default=10)
    parser.add_argument("-d", "--early_done", default=-1)
    parser.add_argument("-m", "--monitor", action="store_true")
    parser.add_argument("--offscreen", action="store_true", help="Launch the simulator in offscreen (headless) mode via -RenderOffScreen")
    parser.add_argument("--load_file", default=None, help="Path to the dynamically growing JSON file")
    parser.add_argument("--poll_interval", type=float, default=0.15, help="Polling interval (s) for JSON file changes")
    parser.add_argument("--move_interval", type=float, default=0.15, help="Interval (s) between moving/recording points")
    parser.add_argument("--save_dir", default=DEFAULT_REPLAY_SAVE_DIR, help="Root directory to save captured images")
    parser.add_argument("--images_per_chunk", type=int, default=4, help="number of images each chunk")
    parser.add_argument("--chunk_duration", type=float, default=2.0, help="duration of each chunk")
    parser.add_argument("--batch_control", default=None, help="Path to batch control JSON file for coordinated execution")
    parser.add_argument("--worker-mode", action="store_true", help="Run as replay worker managed by replay_guard.py")
    parser.add_argument("--heartbeat-path", default=None, help="Heartbeat JSON path used by replay guard")
    parser.add_argument(
        "--first-progress-timeout-sec",
        type=float,
        default=DEFAULT_FIRST_PROGRESS_TIMEOUT_SEC,
        help="Timeout before replay worker considers lack of initial progress stalled.",
    )
    parser.add_argument(
        "--progress-stall-timeout-sec",
        type=float,
        default=DEFAULT_PROGRESS_STALL_TIMEOUT_SEC,
        help="Timeout before replay worker considers pending replay points stalled.",
    )
    parser.add_argument(
        "--recovery-attempt",
        type=int,
        default=0,
        help="Current recovery attempt count reported by replay guard.",
    )
    args = parser.parse_args()

    args.save_dir = resolve_batch_path(args.save_dir)
    if args.load_file:
        args.load_file = resolve_batch_path(args.load_file)
    if args.batch_control:
        args.batch_control = resolve_batch_path(args.batch_control)
    if args.heartbeat_path:
        args.heartbeat_path = resolve_batch_path(args.heartbeat_path)
    elif args.batch_control:
        args.heartbeat_path = _default_heartbeat_path(args.batch_control)

    try:
        supported_env_names, registry_path = load_registered_env_names()
    except EnvRegistryError as exc:
        raise SystemExit(str(exc)) from exc

    print(f"Loaded {len(supported_env_names)} supported env_names from {registry_path}")
    supported_env_names = set(supported_env_names)

    try:
        if args.batch_control:
            return run_batch_replay_mode(args, supported_env_names)

        env = None
        try:
            env, _, _ = _build_replay_env(args.env_id, args, supported_env_names)
            return run_replay_mode(env, args)
        finally:
            _close_env(env)
    except MissionStalledError as exc:
        current = _read_json_file(args.batch_control) if args.batch_control else {}
        mission_name = current.get("mission_name", "") if isinstance(current, dict) else ""
        env_id = current.get("env_id", "") if isinstance(current, dict) else args.env_id
        _write_worker_heartbeat(
            args.heartbeat_path,
            mission_name,
            "failed",
            os.getpid(),
            args.recovery_attempt,
            env_id=env_id,
            error=str(exc),
        )
        print(f">>> Replay worker stalled: {exc}")
        return WORKER_EXIT_STALLED
    except Exception as exc:
        current = _read_json_file(args.batch_control) if args.batch_control else {}
        mission_name = current.get("mission_name", "") if isinstance(current, dict) else ""
        env_id = current.get("env_id", "") if isinstance(current, dict) else args.env_id
        _write_worker_heartbeat(
            args.heartbeat_path,
            mission_name,
            "failed",
            os.getpid(),
            args.recovery_attempt,
            env_id=env_id,
            error=str(exc),
        )
        print(f">>> Replay worker crashed: {exc}")
        return WORKER_EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(_main())
