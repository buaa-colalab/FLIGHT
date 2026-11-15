import argparse
import json
import os
import time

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

UE4 = False
Use_cam_0 = False


def _configure_scene_flags(env_id):
    global UE4, Use_cam_0

    scene = extract_env_name(env_id)
    Use_cam_0 = False

    if scene in env_config.UE4_Sence:
        UE4 = True
        if scene == "DowntownWest":
            Use_cam_0 = True
    elif scene in env_config.UE5_Sence:
        UE4 = False
    else:
        raise ValueError(f"Invalid environment map: {scene}")


def _normalize_supported_env(env_reference, supported_env_names):
    env_name, env_id = normalize_env_reference(env_reference, supported_env_names)
    return env_name, env_id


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

    temp_file = control_file + ".tmp"
    try:
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(temp_file, control_file)
    except Exception as exc:
        print(f">>> Warning: failed to update control file {control_file}: {exc}")
        try:
            if os.path.exists(temp_file):
                os.remove(temp_file)
        except OSError:
            pass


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
        env = configUE.ConfigUEWrapper(env, resolution=(640, 480))
        env = augmentation.RandomPopulationWrapper(env, 2, 2, random_target=False)

        env.seed(int(args.seed))
        print(f"Initializing environment for {env_name} ({validated_env_id})...")
        env.reset()

        drone_id = env.unwrapped.player_list[0]
        env.unwrapped.unrealcv.set_viewport(drone_id)
        env.unwrapped.unrealcv.set_phy(drone_id, 0)
        return env
    except Exception:
        _close_env(env)
        raise


def process_dynamic_json(
    env,
    json_path,
    base_save_dir,
    poll_interval=0.2,
    move_interval=0.5,
    images_per_chunk=4,
    chunk_duration=2.0,
    control_file=None,
):
    json_filename = os.path.basename(json_path).replace(".json", "")
    save_dir = os.path.join(base_save_dir, json_filename)
    os.makedirs(save_dir, exist_ok=True)

    next_idx = 0
    initial_len = None
    drone_id = env.unwrapped.player_list[0]
    last_mod_time = 0

    print(f"\n>>> Watching file: {json_path}")
    print(f"Output directory: {save_dir}")

    while True:
        if control_file and os.path.exists(control_file):
            try:
                with open(control_file, "r", encoding="utf-8") as cf:
                    cdata = json.load(cf)
                if cdata.get("status") == "done":
                    print(">>> Mission marked as done. Exiting mission loop.")
                    return
            except Exception:
                pass

        try:
            if os.path.exists(json_path):
                current_mod_time = os.path.getmtime(json_path)
                if current_mod_time == last_mod_time:
                    time.sleep(poll_interval)
                    continue
                last_mod_time = current_mod_time
            else:
                time.sleep(poll_interval)
                continue

            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            time.sleep(poll_interval)
            continue

        positions = []
        if isinstance(data, list):
            if len(data) > 0 and isinstance(data[0], dict) and "response" in data[0]:
                for item in data:
                    if "response" in item and "positions" in item["response"]:
                        positions.extend(item["response"]["positions"])
            else:
                positions = data
        elif isinstance(data, dict):
            positions = data.get("positions", [])

        if initial_len is None:
            initial_len = len(positions)
            print(f"[Info] initial points count: {initial_len}")

        while next_idx < len(positions):
            point = positions[next_idx]
            state = point.get("state")
            if not state or len(state) < 2:
                next_idx += 1
                continue

            loc = state[0]
            rot = state[1]
            rot_converted = [rot[2], rot[1], rot[0]]

            env.unwrapped.unrealcv.set_obj_location(drone_id, loc)
            env.unwrapped.unrealcv.set_obj_rotation(drone_id, rot_converted)

            chunk_idx = next_idx // images_per_chunk
            frame_in_chunk = next_idx % images_per_chunk
            start_time = chunk_idx * chunk_duration
            end_time = (chunk_idx + 1) * chunk_duration

            chunk_dirname = f"chunk_{chunk_idx:04d}_{start_time:.1f}s-{end_time:.1f}s"
            chunk_path = os.path.join(save_dir, chunk_dirname)
            os.makedirs(chunk_path, exist_ok=True)

            img_name = f"frame_{frame_in_chunk:04d}.png"
            full_path = os.path.join(chunk_path, img_name)

            try:
                if Use_cam_0:
                    img_data = env.unwrapped.unrealcv.get_image(0, "lit")
                elif not UE4:
                    img_data = env.unwrapped.unrealcv.get_image(2, "lit")
                else:
                    img_data = env.unwrapped.unrealcv.get_image(1, "lit")

                if img_data is not None:
                    if img_data.ndim == 3 and img_data.shape[2] == 4:
                        cv2.imwrite(full_path, cv2.cvtColor(img_data, cv2.COLOR_BGRA2BGR))
                    else:
                        cv2.imwrite(full_path, img_data)
            except Exception as exc:
                print(f"[Error] Capture point {next_idx}: {exc}")

            print(f"[Info] processed point #{next_idx} -> {img_name}")
            next_idx += 1
            time.sleep(move_interval)

        time.sleep(poll_interval)


def run_batch_replay_mode(args, supported_env_names):
    control_file = args.batch_control
    print("=== Batch Replay Mode Started ===")
    print(f"Watching control file: {control_file}")
    print("Environment will be selected from `.batch_control.json` env_id.")

    base_save_dir = args.save_dir
    os.makedirs(base_save_dir, exist_ok=True)

    current_env = None
    current_env_name = None
    current_env_id = None

    try:
        while True:
            if not os.path.exists(control_file):
                time.sleep(0.5)
                continue

            try:
                with open(control_file, "r", encoding="utf-8") as f:
                    data = json.load(f)

                status = data.get("status")
                mission_name = data.get("mission_name")
                json_path = data.get("json_path")
                mission_photo_dir = data.get("photo_dir")
                mission_env_ref = data.get("env_id")

                if status == "all_done":
                    print("\n>>> All missions completed. Exiting.")
                    try:
                        os.remove(control_file)
                        print(f">>> Cleaned up control file: {control_file}")
                    except OSError as exc:
                        print(f">>> Warning: Failed to remove control file: {exc}")
                    break

                if status == "active" and mission_name and json_path:
                    print(f"\n>>> Starting new mission: {mission_name}")

                    if not os.path.exists(json_path):
                        print(f"Waiting for JSON file: {json_path}")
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
                        time.sleep(0.5)
                        continue

                    if current_env is None:
                        try:
                            current_env = _build_replay_env(mission_env_id, args, supported_env_names)
                            current_env_name = mission_env_name
                            current_env_id = mission_env_id
                        except Exception as exc:
                            print(f">>> Failed to initialize environment {mission_env_id}: {exc}")
                            current_env = None
                            current_env_name = None
                            current_env_id = None
                            _write_batch_control(
                                control_file,
                                mission_name,
                                json_path,
                                mission_photo_dir,
                                "failed",
                                mission_env_id,
                                error=f"failed to initialize environment: {exc}",
                            )
                            time.sleep(0.5)
                            continue
                    elif mission_env_id != current_env_id:
                        print(
                            f">>> Switching environment: "
                            f"{current_env_name} ({current_env_id}) -> {mission_env_name} ({mission_env_id})"
                        )
                        _close_env(current_env)
                        current_env = None
                        current_env_name = None
                        current_env_id = None

                        try:
                            current_env = _build_replay_env(mission_env_id, args, supported_env_names)
                            current_env_name = mission_env_name
                            current_env_id = mission_env_id
                        except Exception as exc:
                            print(f">>> Failed to switch environment to {mission_env_id}: {exc}")
                            current_env = None
                            current_env_name = None
                            current_env_id = None
                            _write_batch_control(
                                control_file,
                                mission_name,
                                json_path,
                                mission_photo_dir,
                                "failed",
                                mission_env_id,
                                error=f"failed to switch environment: {exc}",
                            )
                            time.sleep(0.5)
                            continue

                    try:
                        process_dynamic_json(
                            current_env,
                            json_path,
                            base_save_dir,
                            poll_interval=args.poll_interval,
                            move_interval=args.move_interval,
                            images_per_chunk=args.images_per_chunk,
                            chunk_duration=args.chunk_duration,
                            control_file=control_file,
                        )
                        print(f">>> Finished mission: {mission_name}")
                    except Exception as exc:
                        print(f"Error processing mission {mission_name}: {exc}")
                        time.sleep(2)
                else:
                    time.sleep(0.5)
            except Exception as exc:
                print(f"Error reading control file: {exc}")
                time.sleep(1)
    finally:
        _close_env(current_env)


def run_replay_mode(env, args):
    target_path = args.load_file
    if not target_path or not os.path.exists(target_path):
        print(f"Error: Path does not exist -> {target_path}")
        return

    base_save_dir = args.save_dir
    os.makedirs(base_save_dir, exist_ok=True)
    print("=== Physics disabled, listening for new positions ===")

    if not os.path.isfile(target_path) or not target_path.endswith(".json"):
        print("Error: please provide a single JSON file path.")
        return

    try:
        process_dynamic_json(
            env,
            target_path,
            base_save_dir,
            poll_interval=args.poll_interval,
            move_interval=args.move_interval,
            images_per_chunk=args.images_per_chunk,
            chunk_duration=args.chunk_duration,
        )
    except KeyboardInterrupt:
        print("\n=== Interrupted, stop listening ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--env_id", default="UnrealTrack-DowntownWest-ContinuousColor-v0")
    parser.add_argument("-s", "--seed", default=0)
    parser.add_argument("-t", "--time_dilation", default=10)
    parser.add_argument("-d", "--early_done", default=-1)
    parser.add_argument("-m", "--monitor", action="store_true")
    parser.add_argument("--load_file", default=None, help="Path to the dynamically growing JSON file")
    parser.add_argument("--poll_interval", type=float, default=0.15, help="Polling interval (s) for JSON file changes")
    parser.add_argument("--move_interval", type=float, default=0.15, help="Interval (s) between moving/recording points")
    parser.add_argument("--save_dir", default=DEFAULT_REPLAY_SAVE_DIR, help="Root directory to save captured images")
    parser.add_argument("--images_per_chunk", type=int, default=4, help="Number of images in each chunk")
    parser.add_argument("--chunk_duration", type=float, default=2.0, help="Duration of each chunk")
    parser.add_argument("--batch_control", default=None, help="Path to batch control JSON file for coordinated execution")
    args = parser.parse_args()

    args.save_dir = resolve_batch_path(args.save_dir)
    if args.load_file:
        args.load_file = resolve_batch_path(args.load_file)
    if args.batch_control:
        args.batch_control = resolve_batch_path(args.batch_control)

    try:
        supported_env_names, registry_path = load_registered_env_names()
    except EnvRegistryError as exc:
        raise SystemExit(str(exc)) from exc

    print(f"Loaded {len(supported_env_names)} supported env_names from {registry_path}")
    supported_env_names = set(supported_env_names)

    if args.batch_control:
        run_batch_replay_mode(args, supported_env_names)
    else:
        env = None
        try:
            env = _build_replay_env(args.env_id, args, supported_env_names)
            run_replay_mode(env, args)
        finally:
            _close_env(env)
