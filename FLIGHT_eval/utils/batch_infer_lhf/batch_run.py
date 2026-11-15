import os
import json
import time
import requests
import glob
import logging
import argparse
import re
from dataclasses import dataclass
from PIL import Image, ImageFile

import remote_connection
from bootstrap_paths import inject_project_root, resolve_batch_path


inject_project_root(__file__)

from env_registry import EnvRegistryError, load_registered_env_names, normalize_env_reference


logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(asctime)s - %(name)s - %(message)s'
)
logger = logging.getLogger("BatchInfer")

# Some frame writers may temporarily write a PNG while it is still being flushed.
# This setting helps PIL tolerate truncated writes; we still retry and call `img.load()`
# so that we fail fast if the image is still unreadable.
ImageFile.LOAD_TRUNCATED_IMAGES = True

GLOBAL_INSTRUCTION_TEMPLATE = (
    "You are a professional drone flight assistant. Analyze the following inputs: "
    "Previous Modal inference results(History), the video frames, overall mission instruction. "
    "Based on the visual context from the video, provide a single, concise paragraph analyzing "
    "which action or mission should be executed next. **Constraints:** \n "
    "1. **Format:** `Status: [State]. Next: [Action].`\n "
    "2. **Length:** Total output must be **under 30 words**.\n "
    "3. Direct output only. Do not include introductory or concluding remarks. "
    "The overall mission instruction is: \"{instruction}\" "
    "Following is the model inference history: "
)

COMPLETION_REGEX_PATTERNS = [
    re.compile(
        r"\bstatus\b.*\bdrone\b.*\b(?:has\s+)?landed\b.*"
        r"\b(?:completed\s+all\s+missions|all\s+missions\s+completed)\b.*"
        r"\bnext\b.*\bno\s+further\s+action(?:\s+is)?\s+(?:required|needed)\b"
    ),
    re.compile(
        r"\bstatus\b.*\bdrone\b.*\b(?:has\s+)?landed\b.*"
        r"\b(?:completed\s+all\s+missions|all\s+missions\s+completed)\b.*"
        r"\bnext\b.*\bnone\b"
    ),
    re.compile(
        r"\bstatus\b.*\bdrone\b.*"
        r"\b(?:has\s+)?(?:completed\s+all\s+missions|all\s+missions\s+completed)\b.*"
        r"\blanded\b.*\bnext\b.*\bnone\b"
    ),
]


@dataclass(frozen=True)
class MissionSpec:
    mission_name: str
    json_path: str
    env_name: str
    env_id: str
    mission_type: str


class ReplayControlError(RuntimeError):
    """Raised when replay reports a mission-level failure via batch control."""


def _normalize_cli_args(args):
    args.json_dir = resolve_batch_path(args.json_dir)
    args.save_dir = resolve_batch_path(args.save_dir)
    args.photo_dir = resolve_batch_path(args.photo_dir)

    if args.action_stat:
        args.action_stat = resolve_batch_path(args.action_stat)
    else:
        args.action_stat = resolve_batch_path("action_stat.json")

    args.instructions_json = resolve_batch_path(args.instructions_json)
    if args.batch_control:
        args.batch_control = resolve_batch_path(args.batch_control)


def send_request_with_retry(method, url, max_retries=5, backoff_factor=1.0, **kwargs):
    """Send a request with exponential backoff retry logic."""
    from requests.exceptions import RequestException

    for attempt in range(max_retries):
        try:
            resp = requests.request(method, url, **kwargs)
            return resp
        except RequestException as e:
            logger.warning(f"Request failed (attempt {attempt+1}/{max_retries}): {e}")
            if attempt == max_retries - 1:
                raise
            time.sleep(backoff_factor * (2 ** attempt))


def reset_server_history(server_url):
    """Send request to reset server history."""
    try:
        reset_url = server_url.replace("/predict", "/reset_history")
        resp = send_request_with_retry("POST", reset_url, timeout=5)

        if resp.status_code == 200:
            logger.info("Server history reset successfully.")
        else:
            raise Exception(f"Server returned status {resp.status_code}: {resp.text}")

    except Exception as e:
        logger.error(f"Error resetting server history: {e}")
        raise


def _write_batch_control(control_file, mission_name, json_path, photo_dir, status, env_id=""):
    """Write status to batch control file for coordination with inference_replay_mode.py."""
    if not control_file:
        return

    try:
        data = {
            "mission_name": mission_name,
            "json_path": json_path,
            "photo_dir": photo_dir,
            "env_id": env_id or "",
            "status": status,
            "timestamp": time.time()
        }

        temp_file = control_file + ".tmp"
        with open(temp_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        if os.path.exists(temp_file):
            if os.path.exists(control_file):
                try:
                    os.remove(control_file)
                except Exception:
                    pass
            os.rename(temp_file, control_file)

        logger.info(f"Updated batch control: {mission_name} ({env_id or 'n/a'}) -> {status}")
    except Exception as e:
        logger.error(f"Failed to write batch control file: {e}")


def _read_batch_control(control_file):
    if not control_file or not os.path.exists(control_file):
        return None

    try:
        with open(control_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _raise_if_replay_failed(control_file, mission_name):
    data = _read_batch_control(control_file)
    if not data or data.get("status") != "failed":
        return

    control_mission = data.get("mission_name")
    if mission_name and control_mission and control_mission != mission_name:
        return

    error = data.get("error") or "replay reported a failure"
    env_id = data.get("env_id")
    details = f"Replay failed for mission {control_mission or mission_name}: {error}"
    if env_id:
        details += f" (env_id: {env_id})"
    raise ReplayControlError(details)


def _normalize_completion_text(text):
    normalized = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return re.sub(r"\s+", " ", normalized).strip()


def determine_completion(response_text):
    """Check if the response text indicates mission completion."""
    if not response_text:
        return False

    normalized_text = _normalize_completion_text(response_text)

    if re.search(r"(?<!not\s)\ball missions completed\b", normalized_text):
        return True

    return any(pattern.search(normalized_text) for pattern in COMPLETION_REGEX_PATTERNS)


def _extract_response_text(resp):
    """Extract completion text from mixed response payloads."""
    if not isinstance(resp, dict):
        return ""

    def _extract_from_value(value):
        if isinstance(value, str):
            return value
        if isinstance(value, dict):
            nested = value.get("response")
            if isinstance(nested, str):
                return nested
        return ""

    for key in ("response", "vlm_response", "vla_response"):
        text = _extract_from_value(resp.get(key))
        if text:
            return text
    return ""


def custom_send_images_remote(
    source_dir: str,
    server_url: str,
    save_json_path: str,
    target_json_path: str,
    action_stat_path: str,
    control_file: str = None,
    mission_name: str = None,
    batch_size: int = 2,
    initial_batch_size: int = 4,
    fps: float = 2.0,
    poll_interval: float = 0.3,
    images_per_chunk: int = 4,
    instructions: str = None,
    max_steps: int = 0,
):
    patterns = ["*.png", "*.jpg", "*.jpeg"]
    save_json_path = remote_connection._resolve_save_path(save_json_path, source_dir)
    positions_store = remote_connection._load_positions_store(save_json_path)

    action_stats = None
    if action_stat_path and os.path.exists(action_stat_path):
        try:
            with open(action_stat_path, 'r', encoding='utf-8') as f:
                action_stats = json.load(f)
            logger.info(f"Remote: loaded action stats from {action_stat_path}")
        except Exception as e:
            logger.error(f"Remote: failed to load action stats: {e}")

    def _list_images():
        chunk_dirs = glob.glob(os.path.join(source_dir, "chunk_*"))

        def get_chunk_idx(path):
            name = os.path.basename(path)
            parts = name.split('_')
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1])
            return 0

        chunk_dirs = sorted(chunk_dirs, key=get_chunk_idx)
        file_list = []
        for d in chunk_dirs:
            imgs = []
            for pat in patterns:
                imgs.extend(glob.glob(os.path.join(d, pat)))
            imgs.sort()
            file_list.extend(imgs)
        return file_list

    def _extract_idx(path):
        name = os.path.basename(path)
        stem, _ = os.path.splitext(name)

        parent_dir_path = os.path.dirname(path)
        parent_name = os.path.basename(parent_dir_path)
        if parent_name.startswith("chunk_") and stem.startswith("frame_"):
            try:
                chunk_part = parent_name.split('_')[1]
                frame_part = stem.split('_')[1]

                chunk_idx = int(chunk_part)
                frame_idx = int(frame_part)
                return chunk_idx * max(1, images_per_chunk) + frame_idx
            except (IndexError, ValueError):
                pass
        return None

    def _wait_for_first_image():
        while True:
            _raise_if_replay_failed(control_file, mission_name)
            current = _list_images()
            if current:
                return current
            logger.info(f"Waiting for images in {source_dir} ...")
            time.sleep(max(0.1, float(poll_interval)))

    files = _wait_for_first_image()
    files_with_idx = [(fp, _extract_idx(fp)) for fp in files]
    files_with_idx = [(fp, idx) for fp, idx in files_with_idx if idx is not None]
    files_sorted = [fp for fp, _ in sorted(files_with_idx, key=lambda x: x[1])] if files_with_idx else list(files)

    logger.info(f"Detected first {len(files_sorted)} images in {source_dir}")

    processed = set()
    pending = list(files_sorted)
    enqueued = set(files_sorted)

    batch_size = max(1, int(batch_size))
    initial_batch_size = max(1, int(initial_batch_size))
    fps = max(0.0001, float(fps))
    target_interval = batch_size / fps
    last_send_ts = time.monotonic() - target_interval
    first_batch = True
    step_count = 0
    max_steps = max(0, int(max_steps))

    mission_completed = False

    try:
        def _open_image_with_retry(fp: str, max_retries: int = 12, sleep_sec: float = 0.5) -> Image.Image:
            """
            Open image robustly during "writer not finished yet" situations.
            Fixes transient `broken data stream when reading image file` errors.
            """
            last_exc: Exception | None = None
            for attempt in range(1, max_retries + 1):
                try:
                    img = Image.open(fp)
                    # Force actual decode now (not lazily), so we can detect broken/truncated frames early.
                    img.load()
                    return img
                except Exception as e:
                    last_exc = e
                    msg = str(e).lower()
                    is_broken_stream = "broken data stream" in msg or "image file is truncated" in msg or "truncated" in msg
                    logger.warning(
                        f"Failed to open image (attempt {attempt}/{max_retries}): {fp} ; "
                        f"err={e} {'(broken-stream retry)' if is_broken_stream else '(retry)'}"
                    )
                    # Even if it's not the exact message, retry briefly: many times the writer finishes shortly after.
                    if attempt < max_retries:
                        time.sleep(sleep_sec)
                    else:
                        break
            # After exhausting retries, bubble up for outer batch logic.
            raise RuntimeError(f"Unable to open image after {max_retries} retries: {fp}") from last_exc

        last_progress_ts = time.monotonic()  # 最近一次成功发送 batch/完成 mission 的时间
        last_idle_log_ts = 0.0              # 控制“等待心跳”日志频率，避免刷屏
        idle_log_interval_sec = 5.0        # 每隔多久打印一次 pending 状态
        idle_warn_after_sec = 30.0        # 连续多久都没进展，提升到 warning

        while not mission_completed:
            _raise_if_replay_failed(control_file, mission_name)
            current_files = _list_images()
            new_files = [fp for fp in current_files if fp not in enqueued]
            new_files_count = len(new_files)

            if new_files:
                pending.extend(new_files)
                enqueued.update(new_files)
                logger.info(f"Detected {len(new_files)} new images")

            current_batch_size = initial_batch_size if first_batch else batch_size

            while len(pending) >= current_batch_size:
                batch_files = pending[:current_batch_size]
                imgs = []
                success = False

                try:
                    for fp in batch_files:
                        imgs.append(_open_image_with_retry(fp))

                    elapsed = time.monotonic() - last_send_ts
                    if elapsed < target_interval:
                        time.sleep(target_interval - elapsed)

                    resp = remote_connection.send_prediction_batch(
                        images=imgs,
                        server_url=server_url,
                        reset_history=first_batch,
                        instructions=instructions if first_batch else None,
                    )
                    response_text = _extract_response_text(resp)

                    logger.info(f"Replied: {response_text}")

                    if determine_completion(response_text):
                        logger.info(">>> MISSION COMPLETED <<<")
                        mission_completed = True

                    remote_connection._append_positions_safely(positions_store, resp, save_json_path)

                    if target_json_path:
                        remote_connection._append_to_start_positions_json(target_json_path, resp, action_stats)

                    processed.update(batch_files)
                    last_send_ts = time.monotonic()
                    success = True
                    first_batch = False
                    step_count += 1
                    last_progress_ts = time.monotonic()
                    if max_steps > 0 and step_count >= max_steps and not mission_completed:
                        logger.info(f">>> MISSION COMPLETED BY STEP LIMIT ({step_count}/{max_steps}) <<<")
                        mission_completed = True

                except Exception as e:
                    logger.error(f"Failed to process batch: {e}")
                    time.sleep(1.0)
                finally:
                    for img in imgs:
                        try:
                            img.close()
                        except Exception:
                            pass

                if success:
                    pending = pending[current_batch_size:]
                    current_batch_size = initial_batch_size if first_batch else batch_size

                if mission_completed:
                    break

            if not mission_completed and len(pending) < current_batch_size:
                _raise_if_replay_failed(control_file, mission_name)
                now = time.monotonic()
                if now - last_idle_log_ts >= idle_log_interval_sec:
                    if now - last_progress_ts >= idle_warn_after_sec:
                        logger.warning(
                            f"[IDLE] Waiting for images: pending {len(pending)}/{current_batch_size}, "
                            f"source_dir_files={len(current_files)}, last_new_images={new_files_count}, "
                            f"step_count={step_count}"
                        )
                    else:
                        logger.info(
                            f"[IDLE] Waiting for images: pending {len(pending)}/{current_batch_size}, "
                            f"source_dir_files={len(current_files)}, last_new_images={new_files_count}, "
                            f"step_count={step_count}"
                        )
                    last_idle_log_ts = now
                time.sleep(poll_interval)

    except KeyboardInterrupt:
        logger.info("Interrupted.")
    finally:
        remote_connection._write_positions_json(positions_store, save_json_path)


def _extract_mission_type(json_filename):
    basename = os.path.basename(json_filename)
    stem = os.path.splitext(basename)[0]

    prefix = "start_position_"
    if stem.startswith(prefix):
        return stem[len(prefix):]

    parts = stem.split('_')
    if parts:
        return parts[-1]
    return stem


def _load_mission_env_id(json_path):
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        raise ValueError(f"failed to read JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("mission JSON root must be a JSON object")

    env_id = data.get("env_id")
    if not isinstance(env_id, str) or not env_id.strip():
        raise ValueError("missing or invalid `env_id`")

    return env_id.strip()


def _resolve_mission_photo_dir(photo_dir, mission_name):
    mission_photo_dir = os.path.join(photo_dir, mission_name)

    if os.path.exists(mission_photo_dir):
        return mission_photo_dir

    base_name = re.sub(r'_\d+$', '', mission_name)
    if base_name != mission_name:
        base_photo_dir = os.path.join(photo_dir, base_name)
        if os.path.exists(base_photo_dir):
            logger.info(
                f"Photo dir {mission_photo_dir} not found, limiting fallback to base dir: {base_photo_dir}"
            )
            return base_photo_dir

    return mission_photo_dir


def _build_execution_plan(json_dir, supported_env_names):
    json_files = sorted(glob.glob(os.path.join(json_dir, "*.json")))
    if not json_files:
        logger.error(f"No JSON files found in {json_dir}")
        return [], []

    supported_env_set = set(supported_env_names)
    grouped_missions = {}
    skipped_missions = []

    for json_file in json_files:
        mission_name = os.path.basename(json_file).replace(".json", "")
        mission_type = _extract_mission_type(json_file)

        try:
            mission_env_ref = _load_mission_env_id(json_file)
            env_name, env_id = normalize_env_reference(mission_env_ref, supported_env_set)
        except ValueError as exc:
            skipped_missions.append((mission_name, str(exc)))
            logger.warning(f"Skipping mission {mission_name}: {exc}")
            continue

        mission = MissionSpec(
            mission_name=mission_name,
            json_path=json_file,
            env_name=env_name,
            env_id=env_id,
            mission_type=mission_type,
        )
        grouped_missions.setdefault(env_name, []).append(mission)

    execution_plan = []
    for env_name, missions in grouped_missions.items():
        execution_plan.extend(missions)

    return execution_plan, skipped_missions


def _log_execution_plan(registry_path, supported_env_names, execution_plan, skipped_missions):
    logger.info(f"Loaded {len(supported_env_names)} supported env_names from {registry_path}")
    logger.info(
        "Mission scan summary: %d valid, %d skipped",
        len(execution_plan),
        len(skipped_missions),
    )

    if execution_plan:
        grouped_counts = {}
        for mission in execution_plan:
            grouped_counts.setdefault(mission.env_name, 0)
            grouped_counts[mission.env_name] += 1

        summary = ", ".join(f"{env_name}={count}" for env_name, count in grouped_counts.items())
        logger.info(f"Grouped mission counts: {summary}")

        order = " -> ".join(f"{mission.mission_name}[{mission.env_name}]" for mission in execution_plan)
        logger.info(f"Execution order: {order}")

    if skipped_missions:
        skipped_summary = ", ".join(f"{name} ({reason})" for name, reason in skipped_missions)
        logger.warning(f"Skipped missions: {skipped_summary}")


def run_batch(json_dir, save_dir, photo_dir, server_host, server_port, args):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    try:
        supported_env_names, registry_path = load_registered_env_names()
    except EnvRegistryError as exc:
        raise SystemExit(str(exc)) from exc

    instructions_map = {}
    if args.instructions_json and os.path.exists(args.instructions_json):
        try:
            with open(args.instructions_json, 'r', encoding='utf-8') as f:
                instructions_map = json.load(f)
            logger.info(f"Loaded instructions for {len(instructions_map)} missions from {args.instructions_json}")
        except Exception as e:
            logger.error(f"Failed to load instructions: {e}")
    else:
        logger.warning("No instructions JSON provided, missions will run without task-specific instructions.")

    execution_plan, skipped_missions = _build_execution_plan(json_dir, supported_env_names)
    _log_execution_plan(registry_path, supported_env_names, execution_plan, skipped_missions)

    if not execution_plan:
        logger.warning("No valid missions found after env_id validation.")
        if args.batch_control:
            _write_batch_control(args.batch_control, "all_done", "", "", "all_done", "")
        return

    server_url = f"http://{server_host}:{server_port}/predict"

    for i, mission in enumerate(execution_plan):
        json_file = mission.json_path
        mission_name = mission.mission_name
        env_name = mission.env_name
        mission_type = mission.mission_type
        env_id = mission.env_id

        mission_instructions = instructions_map.get(mission_name)

        if not mission_instructions:
            base_name = re.sub(r'_\d+$', '', mission_name)
            if base_name != mission_name:
                mission_instructions = instructions_map.get(base_name)
                if mission_instructions:
                    logger.info(f"Using base instructions for {mission_name} -> {base_name}")

        if mission_instructions:
            full_prompt = GLOBAL_INSTRUCTION_TEMPLATE.format(instruction=mission_instructions)
            logger.info(
                f"Processing mission {i+1}/{len(execution_plan)}: {mission_name} "
                f"(type: {mission_type}, env_name: {env_name}, env_id: {env_id})"
            )
        else:
            full_prompt = GLOBAL_INSTRUCTION_TEMPLATE.format(instruction="")
            logger.warning(
                f"Processing mission {i+1}/{len(execution_plan)}: {mission_name} "
                f"(type: {mission_type}, env_name: {env_name}, env_id: {env_id}) - NO INSTRUCTIONS FOUND"
            )

        try:
            reset_server_history(server_url)
        except Exception as e:
            logger.error(f"Skipping mission {mission_name} due to reset failure: {e}")
            continue

        time.sleep(1)

        type_save_dir = os.path.join(save_dir, mission_name)
        os.makedirs(type_save_dir, exist_ok=True)

        save_path = os.path.join(type_save_dir, f"inference_results_{mission_name}.json")

        mission_photo_dir = _resolve_mission_photo_dir(photo_dir, mission_name)

        logger.info(
            f"Targeting JSON: {json_file}, env_name: {env_name}, env_id: {env_id}, "
            f"saving to: {type_save_dir}"
        )
        logger.info(f"Source Photo Dir: {mission_photo_dir}")

        if args.batch_control:
            _write_batch_control(
                args.batch_control,
                mission_name,
                json_file,
                mission_photo_dir,
                "active",
                env_id,
            )

        try:
            custom_send_images_remote(
                source_dir=mission_photo_dir,
                server_url=server_url,
                save_json_path=save_path,
                target_json_path=json_file,
                action_stat_path=args.action_stat,
                control_file=args.batch_control,
                mission_name=mission_name,
                batch_size=args.batch_size,
                initial_batch_size=args.initial_batch_size,
                images_per_chunk=args.images_per_chunk,
                instructions=full_prompt,
                max_steps=args.max_steps,
            )
        except ReplayControlError as exc:
            logger.error(f"Aborting mission {mission_name}: {exc}")
            continue

        if args.batch_control:
            _write_batch_control(
                args.batch_control,
                mission_name,
                json_file,
                mission_photo_dir,
                "done",
                env_id,
            )

        logger.info(f"Finished mission: {mission_name}")
        time.sleep(2)

    if args.batch_control:
        _write_batch_control(args.batch_control, "all_done", "", "", "all_done", "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json_dir", default=os.path.join("jsons", "default_run"))
    parser.add_argument("--save_dir", default=os.path.join("results", "default_run"))
    parser.add_argument("--photo_dir", default=os.path.join("tests", "default_run"))
    parser.add_argument("--action_stat", default=None, help="Path to action statistics JSON")
    parser.add_argument("--instructions_json", default="instructions.json", help="Path to instructions JSON (mission_name -> instruction text)")
    parser.add_argument("--server_host", default=None)
    parser.add_argument("--server_port", default=None)
    parser.add_argument("--batch_control", default=None, help="Path to batch control JSON file")
    parser.add_argument("--batch_size", type=int, default=2, help="Images per inference batch")
    parser.add_argument("--max_steps", type=int, default=0, help="Max successful inference steps per mission. 0 disables step-limit stopping.")
    parser.add_argument("--initial_batch_size", type=int, default=4, help="Initial batch size")
    parser.add_argument("--images_per_chunk", type=int, default=4, help="Frames per replay chunk")

    args = parser.parse_args()
    _normalize_cli_args(args)

    run_batch(args.json_dir, args.save_dir, args.photo_dir, args.server_host, args.server_port, args)
