import argparse
import glob
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime

import requests
from PIL import Image

import remote_connection
from bootstrap_paths import inject_project_root, resolve_batch_path


inject_project_root(__file__)

from env_registry import EnvRegistryError, load_registered_env_names, normalize_env_reference

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(asctime)s - %(name)s - %(message)s",
)
logger = logging.getLogger("BatchInfer")
RESUME_LOG_SAMPLE_LIMIT = 10
DEFAULT_HEARTBEAT_FILENAME = ".replay_guard.json"
DEFAULT_BATCH_LOG_DIRNAME = "_batch_logs"
DEFAULT_FIRST_IMAGE_TIMEOUT_SEC = 60.0
DEFAULT_IMAGE_PROGRESS_TIMEOUT_SEC = 60.0
DEFAULT_HEARTBEAT_STALE_TIMEOUT_SEC = 20.0
DEFAULT_ATOMIC_WRITE_RETRIES = 8
DEFAULT_ATOMIC_WRITE_RETRY_DELAY_SEC = 0.05
DEFAULT_PREDICTION_BATCH_MAX_RETRIES = 6
DEFAULT_REPLAY_RETRY_CHECK_INTERVAL_SEC = 0.25
ACTIVE_REPLAY_HEARTBEAT_STATES = {"starting", "recovering", "running"}
FAILED_TASKS_LOG_FILENAME = "failed_tasks.jsonl"
FAILED_TASKS_LATEST_FILENAME = "failed_tasks_latest.jsonl"
FAILED_SUMMARY_LATEST_FILENAME = "failed_summary_latest.json"
FAILURE_CATEGORY_DEFAULT_RETRIABLE = {
    "input_validation": False,
    "service": True,
    "replay_runtime": True,
    "pipeline_control": True,
    "unknown": True,
}

GLOBAL_INSTRUCTION_TEMPLATE = (
    "You are a professional drone flight assistant. Analyze the following inputs: "
    "Previous Modal inference results(History), the video frames, overall mission instruction. "
    "Based on the visual context from the video, provide a single, concise paragraph analyzing "
    "which mission should be executed next. Your analysis must ONLY address:\n"
    " Completion Status: Has the current mission been completed based on the visual evidence? \n"
    " Action Plan:\n"
    " - If YES: How to execute the next step? \n"
    " - If NO: How to proceed to finish the current mission. \n"
    " Constraint: Direct output only. Do not include introductory or concluding remarks."
    "The overall mission instruction is: \"{instruction}\""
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


class ReplaySupervisorLostError(RuntimeError):
    """Raised when replay supervisor heartbeat disappears while mission is active."""


class PipelineControlError(RuntimeError):
    """Raised when batch control state cannot be persisted."""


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
    if args.heartbeat_path:
        args.heartbeat_path = resolve_batch_path(args.heartbeat_path)
    elif args.batch_control:
        args.heartbeat_path = _default_heartbeat_path(args.batch_control)
    if args.failed_log_dir:
        args.failed_log_dir = resolve_batch_path(args.failed_log_dir)
    else:
        args.failed_log_dir = os.path.join(args.save_dir, DEFAULT_BATCH_LOG_DIRNAME)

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
    """Send request to reset server history"""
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


def _should_retry_atomic_write(exc):
    if isinstance(exc, PermissionError):
        return True

    if isinstance(exc, OSError) and getattr(exc, "winerror", None) in (5, 32):
        return True

    return False


def _unique_temp_json_path(path):
    return f"{path}.{os.getpid()}.{time.time_ns()}.tmp"


def _write_json_atomic(path, payload):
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

    raise last_exc


def _utc_now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _normalize_path_key(path):
    if not path:
        return ""
    return os.path.normcase(os.path.abspath(path))


def _failure_log_paths(failed_log_dir):
    return {
        "failed_stream": os.path.join(failed_log_dir, FAILED_TASKS_LOG_FILENAME),
        "failed_latest": os.path.join(failed_log_dir, FAILED_TASKS_LATEST_FILENAME),
        "failed_summary_latest": os.path.join(failed_log_dir, FAILED_SUMMARY_LATEST_FILENAME),
    }


def _append_jsonl(path, payload):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _write_jsonl(path, records):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _build_failed_summary(run_name, latest_failed_records):
    summary = {
        "run_name": run_name,
        "generated_at": _utc_now_iso(),
        "total_failed_tasks": len(latest_failed_records),
        "retriable_failed_tasks": 0,
        "non_retriable_failed_tasks": 0,
        "categories": {},
    }

    for record in latest_failed_records:
        category = record.get("failure_category") or "unknown"
        code = record.get("failure_code") or "unknown"
        retriable = bool(record.get("retriable", True))

        category_entry = summary["categories"].setdefault(
            category,
            {"count": 0, "retriable": 0, "non_retriable": 0, "failure_codes": {}},
        )
        category_entry["count"] += 1
        if retriable:
            category_entry["retriable"] += 1
            summary["retriable_failed_tasks"] += 1
        else:
            category_entry["non_retriable"] += 1
            summary["non_retriable_failed_tasks"] += 1
        category_entry["failure_codes"][code] = category_entry["failure_codes"].get(code, 0) + 1

    return summary


def _latest_failed_records(records):
    latest_by_key = {}
    for record in records:
        mission_name = (record.get("mission_name") or "").strip()
        json_path = (record.get("json_path") or "").strip()
        key = mission_name or json_path or f"__unknown__:{len(latest_by_key)}"
        latest_by_key[key] = record

    latest_records = list(latest_by_key.values())
    latest_records.sort(key=lambda item: ((item.get("mission_name") or ""), (item.get("json_path") or "")))
    return latest_records


def _persist_failed_artifacts(failed_log_dir, run_name, failed_records):
    paths = _failure_log_paths(failed_log_dir)
    latest_records = _latest_failed_records(failed_records)
    _write_jsonl(paths["failed_latest"], latest_records)
    _write_json_atomic(paths["failed_summary_latest"], _build_failed_summary(run_name, latest_records))


def _append_failed_record(
    failed_records,
    failed_log_dir,
    run_name,
    mission_name,
    json_path,
    env_id,
    failure_category,
    failure_code,
    message,
    source_stage,
    retriable=None,
):
    category = failure_category if failure_category in FAILURE_CATEGORY_DEFAULT_RETRIABLE else "unknown"
    record = {
        "run_name": run_name,
        "mission_name": mission_name or "",
        "json_path": json_path or "",
        "env_id": env_id or "",
        "timestamp": _utc_now_iso(),
        "failure_category": category,
        "failure_code": failure_code or "unknown",
        "message": str(message),
        "retriable": FAILURE_CATEGORY_DEFAULT_RETRIABLE[category] if retriable is None else bool(retriable),
        "source_stage": source_stage or "unknown",
    }
    failed_records.append(record)

    try:
        _append_jsonl(_failure_log_paths(failed_log_dir)["failed_stream"], record)
    except Exception as exc:
        logger.error("Failed to append failed task record: %s", exc)

    return record


def _load_latest_failed_retry_targets(failed_log_dir, retriable_only=True):
    latest_failed_path = os.path.join(failed_log_dir, FAILED_TASKS_LATEST_FILENAME)
    if not os.path.isfile(latest_failed_path):
        return set(), set(), latest_failed_path, 0, 0

    mission_names = set()
    json_path_keys = set()
    total_records = 0
    selected_records = 0

    with open(latest_failed_path, "r", encoding="utf-8-sig") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            if not isinstance(record, dict):
                continue

            total_records += 1

            retriable = bool(record.get("retriable", True))
            if retriable_only and not retriable:
                continue

            selected_records += 1
            mission_name = record.get("mission_name")
            json_path = record.get("json_path")

            if mission_name:
                mission_names.add(str(mission_name))
            if json_path:
                json_path_keys.add(_normalize_path_key(str(json_path)))

    return mission_names, json_path_keys, latest_failed_path, total_records, selected_records


def _filter_execution_plan_for_failed_retry(execution_plan, failed_mission_names, failed_json_path_keys):
    if not execution_plan:
        return [], []

    remaining_missions = []
    retry_skipped = []
    for mission in execution_plan:
        if mission.mission_name in failed_mission_names:
            remaining_missions.append(mission)
            continue
        if _normalize_path_key(mission.json_path) in failed_json_path_keys:
            remaining_missions.append(mission)
            continue
        retry_skipped.append(mission)

    return remaining_missions, retry_skipped


def _scan_failure_code(reason):
    reason_text = (reason or "").lower()
    if "missing or invalid `env_id`" in reason_text:
        return "env_id_invalid"
    if "failed to read json" in reason_text:
        return "json_read_error"
    if "json root must be a json object" in reason_text:
        return "json_schema_error"
    return "input_validation_failed"


def _write_batch_control(
    control_file,
    mission_name,
    json_path,
    photo_dir,
    status,
    env_id="",
    error=None,
    raise_on_error=False,
):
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
            "timestamp": time.time(),
        }
        if error:
            data["error"] = error

        _write_json_atomic(control_file, data)
        logger.info(f"Updated batch control: {mission_name} ({env_id or 'n/a'}) -> {status}")
    except Exception as e:
        logger.error(f"Failed to write batch control file: {e}")
        if raise_on_error:
            raise PipelineControlError(f"failed to write batch control {control_file}: {e}") from e


def _read_json_object(path):
    if not path or not os.path.exists(path):
        return None

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _read_batch_control(control_file):
    return _read_json_object(control_file)


def _read_replay_heartbeat(heartbeat_path):
    return _read_json_object(heartbeat_path)


def _default_heartbeat_path(control_file):
    if not control_file:
        return None
    return os.path.join(os.path.dirname(os.path.abspath(control_file)), DEFAULT_HEARTBEAT_FILENAME)


def _heartbeat_age_sec(heartbeat_data):
    if not isinstance(heartbeat_data, dict):
        return None

    last_seen_at = heartbeat_data.get("last_seen_at")
    if not isinstance(last_seen_at, (int, float)):
        return None
    return max(0.0, time.time() - float(last_seen_at))


def _heartbeat_progress_age_sec(heartbeat_data):
    if not isinstance(heartbeat_data, dict):
        return None

    last_progress_at = heartbeat_data.get("last_progress_at")
    if not isinstance(last_progress_at, (int, float)):
        return None
    return max(0.0, time.time() - float(last_progress_at))


def _heartbeat_is_fresh(heartbeat_data, stale_timeout_sec):
    age_sec = _heartbeat_age_sec(heartbeat_data)
    if age_sec is None:
        return False
    return age_sec <= max(0.0, float(stale_timeout_sec))


def _format_heartbeat_diag(heartbeat_data):
    if not isinstance(heartbeat_data, dict):
        return "missing"

    state = heartbeat_data.get("worker_state", "unknown")
    mission_name = heartbeat_data.get("mission_name") or "n/a"
    age_sec = _heartbeat_age_sec(heartbeat_data)
    progress_age_sec = _heartbeat_progress_age_sec(heartbeat_data)
    recovery_attempt = heartbeat_data.get("recovery_attempt", "n/a")
    processed_point = heartbeat_data.get("processed_point", "n/a")
    age_text = "n/a" if age_sec is None else f"{age_sec:.1f}s"
    progress_age_text = "n/a" if progress_age_sec is None else f"{progress_age_sec:.1f}s"
    return (
        f"state={state}, mission={mission_name}, age={age_text}, "
        f"progress_age={progress_age_text}, processed_point={processed_point}, "
        f"recovery_attempt={recovery_attempt}"
    )


def _format_control_diag(control_data):
    if not isinstance(control_data, dict):
        return "missing"
    return (
        f"status={control_data.get('status', 'n/a')}, "
        f"mission={control_data.get('mission_name') or 'n/a'}"
    )


def _control_is_active_for_mission(control_data, mission_name):
    if not isinstance(control_data, dict):
        return False
    return control_data.get("status") == "active" and control_data.get("mission_name") == mission_name


def _heartbeat_mission_name(heartbeat_data):
    if not isinstance(heartbeat_data, dict):
        return ""
    return heartbeat_data.get("mission_name") or ""


def _heartbeat_worker_state(heartbeat_data):
    if not isinstance(heartbeat_data, dict):
        return ""
    return heartbeat_data.get("worker_state") or ""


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


def _raise_if_replay_heartbeat_failed(heartbeat_data, mission_name, context):
    if _heartbeat_mission_name(heartbeat_data) != (mission_name or ""):
        return
    if _heartbeat_worker_state(heartbeat_data) != "failed":
        return

    error = heartbeat_data.get("error") if isinstance(heartbeat_data, dict) else None
    details = error or f"{context}: replay heartbeat entered failed state"
    raise ReplayControlError(f"Replay failed for mission {mission_name}: {details}")


def _ensure_replay_wait_can_continue(
    control_file,
    mission_name,
    heartbeat_path,
    heartbeat_stale_timeout_sec,
    context,
):
    _raise_if_replay_failed(control_file, mission_name)

    control_data = _read_batch_control(control_file)
    heartbeat_data = _read_replay_heartbeat(heartbeat_path)
    _raise_if_replay_heartbeat_failed(heartbeat_data, mission_name, context)

    control_diag = _format_control_diag(control_data)
    heartbeat_diag = _format_heartbeat_diag(heartbeat_data)
    if not _control_is_active_for_mission(control_data, mission_name):
        raise ReplaySupervisorLostError(
            f"{context}: replay control is no longer active for mission {mission_name}. "
            f"control=({control_diag}), heartbeat=({heartbeat_diag})"
        )

    if not _heartbeat_is_fresh(heartbeat_data, heartbeat_stale_timeout_sec):
        raise ReplaySupervisorLostError(
            f"{context}: replay supervisor heartbeat is missing/stale while control remains active. "
            f"control=({control_diag}), heartbeat=({heartbeat_diag})"
        )

    heartbeat_mission = _heartbeat_mission_name(heartbeat_data)
    if heartbeat_mission != (mission_name or ""):
        raise ReplaySupervisorLostError(
            f"{context}: replay heartbeat belongs to mission {heartbeat_mission or 'n/a'} "
            f"while control remains active for {mission_name}. "
            f"control=({control_diag}), heartbeat=({heartbeat_diag})"
        )

    heartbeat_state = _heartbeat_worker_state(heartbeat_data)
    if heartbeat_state not in ACTIVE_REPLAY_HEARTBEAT_STATES:
        raise ReplaySupervisorLostError(
            f"{context}: replay heartbeat state is non-active ({heartbeat_state or 'unknown'}) "
            f"while control remains active. control=({control_diag}), heartbeat=({heartbeat_diag})"
        )

    return control_data, heartbeat_data


def _sleep_with_replay_checks(
    sleep_sec,
    control_file,
    mission_name,
    heartbeat_path,
    heartbeat_stale_timeout_sec,
    context,
):
    deadline = time.monotonic() + max(0.0, float(sleep_sec))
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return

        time.sleep(min(DEFAULT_REPLAY_RETRY_CHECK_INTERVAL_SEC, remaining))
        _ensure_replay_wait_can_continue(
            control_file,
            mission_name,
            heartbeat_path,
            heartbeat_stale_timeout_sec,
            context,
        )


def _normalize_completion_text(text):
    """Normalize punctuation and whitespace before completion matching."""
    normalized = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return re.sub(r"\s+", " ", normalized).strip()


def determine_completion(response_text):
    """Check if the response text indicates mission completion"""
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
    mission_env_id: str = "",
    batch_size: int = 2,
    initial_batch_size: int = 4,
    fps: float = 2.0,
    poll_interval: float = 0.3,
    images_per_chunk: int = 4,
    instructions: str = None,
    max_steps: int = 0,
    heartbeat_path: str = None,
    enable_stall_protection: bool = True,
    first_image_timeout_sec: float = DEFAULT_FIRST_IMAGE_TIMEOUT_SEC,
    image_progress_timeout_sec: float = DEFAULT_IMAGE_PROGRESS_TIMEOUT_SEC,
    heartbeat_stale_timeout_sec: float = DEFAULT_HEARTBEAT_STALE_TIMEOUT_SEC,
):
    patterns = ["*.png", "*.jpg", "*.jpeg"]
    wait_log_interval = max(5.0, float(poll_interval) * 10.0)
    warning_log_interval = max(5.0, float(poll_interval) * 10.0)
    batch_retry_limit = max(1, int(DEFAULT_PREDICTION_BATCH_MAX_RETRIES))
    save_json_path = remote_connection._resolve_save_path(save_json_path, source_dir)
    positions_store = remote_connection._load_positions_store(save_json_path)

    action_stats = None
    if action_stat_path and os.path.exists(action_stat_path):
        try:
            with open(action_stat_path, "r", encoding="utf-8") as f:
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

        parent_name = os.path.basename(os.path.dirname(path))
        if parent_name.startswith("chunk_") and stem.startswith("frame_"):
            try:
                chunk_part = parent_name.split('_')[1]
                frame_part = stem.split('_')[1]
                chunk_idx = int(chunk_part)
                frame_idx = int(frame_part)
                return chunk_idx * max(1, images_per_chunk) + frame_idx
            except (IndexError, ValueError):
                return None
        return None

    def _sort_files(files):
        files_with_idx = [(fp, _extract_idx(fp)) for fp in files]
        indexed = [(fp, idx) for fp, idx in files_with_idx if idx is not None]
        if indexed:
            return [fp for fp, _ in sorted(indexed, key=lambda item: item[1])]
        return sorted(files)

    def _mark_mission_failed(reason):
        if not control_file:
            return

        _write_batch_control(
            control_file,
            mission_name or "",
            target_json_path or "",
            source_dir,
            "failed",
            mission_env_id or "",
            error=reason,
        )

    def _warn_or_abort_on_timeout(wait_label, wait_started_monotonic, timeout_sec, last_warning_monotonic):
        _raise_if_replay_failed(control_file, mission_name)

        if not enable_stall_protection or timeout_sec <= 0:
            return last_warning_monotonic

        elapsed = time.monotonic() - wait_started_monotonic
        if elapsed < float(timeout_sec):
            return last_warning_monotonic

        control_data, heartbeat_data = _ensure_replay_wait_can_continue(
            control_file,
            mission_name,
            heartbeat_path,
            heartbeat_stale_timeout_sec,
            f"{wait_label} timeout for mission {mission_name}",
        )

        now = time.monotonic()
        if last_warning_monotonic is None or (now - last_warning_monotonic) >= warning_log_interval:
            logger.warning(
                "%s timeout for mission %s (elapsed %.1fs, timeout %.1fs). "
                "Replay heartbeat is still active for the current mission, continuing to wait: %s",
                wait_label,
                mission_name,
                elapsed,
                float(timeout_sec),
                _format_heartbeat_diag(heartbeat_data),
            )
            return now

        return last_warning_monotonic

    def _wait_for_first_image():
        wait_started = time.monotonic()
        last_wait_log = None
        last_timeout_warning = None

        while True:
            _raise_if_replay_failed(control_file, mission_name)
            current = _list_images()
            if current:
                return _sort_files(current), time.monotonic()

            last_timeout_warning = _warn_or_abort_on_timeout(
                "First image wait",
                wait_started,
                first_image_timeout_sec,
                last_timeout_warning,
            )

            now = time.monotonic()
            if last_wait_log is None or (now - last_wait_log) >= wait_log_interval:
                logger.info(f"Waiting for images in {source_dir} ...")
                last_wait_log = now
            time.sleep(max(0.1, float(poll_interval)))

    files_sorted, last_image_progress_monotonic = _wait_for_first_image()

    logger.info(f"Detected first {len(files_sorted)} images in {source_dir}")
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
    last_progress_wait_log = None
    last_progress_timeout_warning = None

    try:
        while not mission_completed:
            _raise_if_replay_failed(control_file, mission_name)
            current_files = _sort_files(_list_images())
            new_files = [fp for fp in current_files if fp not in enqueued]

            if new_files:
                pending.extend(new_files)
                enqueued.update(new_files)
                last_image_progress_monotonic = time.monotonic()
                last_progress_timeout_warning = None
                logger.info(f"Detected {len(new_files)} new images")

            current_batch_size = initial_batch_size if first_batch else batch_size

            while len(pending) >= current_batch_size:
                batch_files = pending[:current_batch_size]
                batch_retry_count = 0
                success = False

                while not success:
                    imgs = []
                    try:
                        for fp in batch_files:
                            imgs.append(Image.open(fp))

                        elapsed = time.monotonic() - last_send_ts
                        if elapsed < target_interval:
                            if enable_stall_protection and control_file and heartbeat_path:
                                _sleep_with_replay_checks(
                                    target_interval - elapsed,
                                    control_file,
                                    mission_name,
                                    heartbeat_path,
                                    heartbeat_stale_timeout_sec,
                                    f"Prediction throttle wait for mission {mission_name}",
                                )
                            else:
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

                        last_send_ts = time.monotonic()
                        success = True
                        first_batch = False
                        step_count += 1
                        if max_steps > 0 and step_count >= max_steps and not mission_completed:
                            logger.info(f">>> MISSION COMPLETED BY STEP LIMIT ({step_count}/{max_steps}) <<<")
                            mission_completed = True
                    except (ReplayControlError, ReplaySupervisorLostError):
                        raise
                    except Exception as e:
                        batch_retry_count += 1
                        logger.error(
                            "Failed to process batch (attempt %d/%d): %s",
                            batch_retry_count,
                            batch_retry_limit,
                            e,
                        )

                        if enable_stall_protection and control_file and heartbeat_path:
                            _ensure_replay_wait_can_continue(
                                control_file,
                                mission_name,
                                heartbeat_path,
                                heartbeat_stale_timeout_sec,
                                f"Prediction batch retry for mission {mission_name}",
                            )

                        if batch_retry_count >= batch_retry_limit:
                            failure_reason = (
                                f"prediction batch failed {batch_retry_count} times for mission "
                                f"{mission_name}: {e}"
                            )
                            _mark_mission_failed(failure_reason)
                            raise ReplayControlError(
                                f"Replay failed for mission {mission_name}: {failure_reason}"
                            )

                        if enable_stall_protection and control_file and heartbeat_path:
                            _sleep_with_replay_checks(
                                1.0,
                                control_file,
                                mission_name,
                                heartbeat_path,
                                heartbeat_stale_timeout_sec,
                                f"Prediction batch retry wait for mission {mission_name}",
                            )
                        else:
                            time.sleep(1.0)
                    finally:
                        for img in imgs:
                            try:
                                img.close()
                            except Exception:
                                pass

                pending = pending[current_batch_size:]
                current_batch_size = initial_batch_size if first_batch else batch_size

                if mission_completed:
                    break

            if not mission_completed and len(pending) < current_batch_size:
                last_progress_timeout_warning = _warn_or_abort_on_timeout(
                    "Image progress wait",
                    last_image_progress_monotonic,
                    image_progress_timeout_sec,
                    last_progress_timeout_warning,
                )

                now = time.monotonic()
                if last_progress_wait_log is None or (now - last_progress_wait_log) >= wait_log_interval:
                    logger.info(f"Waiting for new images in {source_dir} ...")
                    last_progress_wait_log = now
                time.sleep(max(0.1, float(poll_interval)))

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
        with open(json_path, "r", encoding="utf-8-sig") as f:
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
            skipped_missions.append(
                {"mission_name": mission_name, "json_path": json_file, "reason": str(exc), "env_id": ""}
            )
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
        skipped_summary = ", ".join(
            f"{item.get('mission_name', 'unknown')} ({item.get('reason', 'unknown')})"
            for item in skipped_missions
        )
        logger.warning(f"Skipped missions: {skipped_summary}")


def _mission_result_path(save_dir, mission_name):
    return os.path.join(save_dir, mission_name, f"inference_results_{mission_name}.json")


def _filter_execution_plan_for_resume(execution_plan, save_dir, resume_missions):
    if not resume_missions:
        return execution_plan, []

    remaining_missions = []
    resume_skipped = []

    for mission in execution_plan:
        result_path = _mission_result_path(save_dir, mission.mission_name)
        if os.path.exists(result_path):
            resume_skipped.append((mission, result_path))
        else:
            remaining_missions.append(mission)

    return remaining_missions, resume_skipped


def _log_resume_summary(total_missions, remaining_missions, resume_skipped, resume_missions):
    if not resume_missions:
        logger.info("Mission-level resume disabled. Total missions to run: %d", total_missions)
        return

    logger.info(
        "Mission-level resume enabled: total=%d, skipped_by_existing_result=%d, to_run=%d",
        total_missions,
        len(resume_skipped),
        len(remaining_missions),
    )

    if resume_skipped:
        sample = ", ".join(mission.mission_name for mission, _ in resume_skipped[:RESUME_LOG_SAMPLE_LIMIT])
        logger.info("Resume-skipped missions (first %d): %s", min(len(resume_skipped), RESUME_LOG_SAMPLE_LIMIT), sample)
        if len(resume_skipped) > RESUME_LOG_SAMPLE_LIMIT:
            logger.info("... and %d more resume-skipped missions", len(resume_skipped) - RESUME_LOG_SAMPLE_LIMIT)

def run_batch(json_dir, save_dir, photo_dir, server_host, server_port, args):
    os.makedirs(save_dir, exist_ok=True)
    if not getattr(args, "failed_log_dir", None):
        args.failed_log_dir = os.path.join(save_dir, DEFAULT_BATCH_LOG_DIRNAME)
    os.makedirs(args.failed_log_dir, exist_ok=True)
    run_name = os.path.basename(os.path.normpath(save_dir)) or "default_run"
    failed_records = []

    def _record_failure(
        mission_name,
        json_path,
        env_id,
        failure_category,
        failure_code,
        message,
        source_stage,
        retriable=None,
    ):
        return _append_failed_record(
            failed_records=failed_records,
            failed_log_dir=args.failed_log_dir,
            run_name=run_name,
            mission_name=mission_name,
            json_path=json_path,
            env_id=env_id,
            failure_category=failure_category,
            failure_code=failure_code,
            message=message,
            source_stage=source_stage,
            retriable=retriable,
        )

    def _write_batch_control_or_abort(mission_name, json_path, mission_photo_dir, status, env_id):
        if not args.batch_control:
            return
        try:
            _write_batch_control(
                args.batch_control,
                mission_name,
                json_path,
                mission_photo_dir,
                status,
                env_id,
                raise_on_error=True,
            )
        except PipelineControlError as exc:
            _record_failure(
                mission_name=mission_name,
                json_path=json_path,
                env_id=env_id,
                failure_category="pipeline_control",
                failure_code="control_write_failed",
                message=f"failed to write batch control for status={status}: {exc}",
                source_stage="control",
                retriable=True,
            )
            raise SystemExit(1) from exc

    try:
        try:
            supported_env_names, registry_path = load_registered_env_names()
        except EnvRegistryError as exc:
            raise SystemExit(str(exc)) from exc

        instructions_map = {}
        if args.instructions_json and os.path.exists(args.instructions_json):
            try:
                with open(args.instructions_json, "r", encoding="utf-8") as f:
                    instructions_map = json.load(f)
                logger.info(f"Loaded instructions for {len(instructions_map)} missions from {args.instructions_json}")
            except Exception as e:
                logger.error(f"Failed to load instructions: {e}")
        else:
            logger.warning("No instructions JSON provided, missions will run without task-specific instructions.")

        execution_plan, skipped_missions = _build_execution_plan(json_dir, supported_env_names)
        _log_execution_plan(registry_path, supported_env_names, execution_plan, skipped_missions)

        for skipped in skipped_missions:
            _record_failure(
                mission_name=skipped.get("mission_name", ""),
                json_path=skipped.get("json_path", ""),
                env_id=skipped.get("env_id", ""),
                failure_category="input_validation",
                failure_code=_scan_failure_code(skipped.get("reason")),
                message=skipped.get("reason", "mission validation failed"),
                source_stage="scan",
                retriable=False,
            )

        if args.retry_failed_only:
            (
                failed_mission_names,
                failed_json_path_keys,
                latest_failed_path,
                total_failed_records,
                selected_failed_records,
            ) = _load_latest_failed_retry_targets(
                args.failed_log_dir,
                retriable_only=True,
            )

            logger.info(
                "Retry-failed-only enabled: source=%s, total_records=%d, retriable_records=%d",
                latest_failed_path,
                total_failed_records,
                selected_failed_records,
            )

            if not failed_mission_names and not failed_json_path_keys:
                logger.info("Retry-failed-only enabled but nothing to retry.")
                _write_batch_control_or_abort("all_done", "", "", "all_done", "")
                return

            scanned_count = len(execution_plan)
            execution_plan, retry_skipped = _filter_execution_plan_for_failed_retry(
                execution_plan,
                failed_mission_names,
                failed_json_path_keys,
            )
            logger.info(
                "Retry-failed-only filter applied: scanned=%d, selected=%d, filtered_out=%d",
                scanned_count,
                len(execution_plan),
                len(retry_skipped),
            )

            if not execution_plan:
                logger.info("Retry-failed-only enabled but no current missions matched the failed snapshot; nothing to retry.")
                _write_batch_control_or_abort("all_done", "", "", "all_done", "")
                return

        if not execution_plan:
            logger.warning("No valid missions found after env_id validation.")
            _write_batch_control_or_abort("all_done", "", "", "all_done", "")
            return

        total_missions = len(execution_plan)
        execution_plan, resume_skipped = _filter_execution_plan_for_resume(
            execution_plan,
            save_dir,
            args.resume_missions,
        )
        _log_resume_summary(total_missions, execution_plan, resume_skipped, args.resume_missions)

        if not execution_plan:
            logger.info("All missions already have inference result files. Nothing to run.")
            _write_batch_control_or_abort("all_done", "", "", "all_done", "")
            return

        logger.info(
            "Replay stall protection: enabled=%s, heartbeat=%s, first_image_timeout=%.1fs, "
            "image_progress_timeout=%.1fs, heartbeat_stale_timeout=%.1fs",
            args.enable_stall_protection,
            args.heartbeat_path or "disabled",
            float(args.first_image_timeout_sec),
            float(args.image_progress_timeout_sec),
            float(args.heartbeat_stale_timeout_sec),
        )

        server_url = f"http://{server_host}:{server_port}/predict"

        for i, mission in enumerate(execution_plan):
            json_file = mission.json_path
            mission_name = mission.mission_name
            env_name = mission.env_name
            mission_type = mission.mission_type
            env_id = mission.env_id

            mission_instructions = instructions_map.get(mission_name)

            if not mission_instructions:
                base_name = re.sub(r"_\d+$", "", mission_name)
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
                _record_failure(
                    mission_name=mission_name,
                    json_path=json_file,
                    env_id=env_id,
                    failure_category="service",
                    failure_code="reset_history_failed",
                    message=str(e),
                    source_stage="reset",
                    retriable=True,
                )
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

            _write_batch_control_or_abort(
                mission_name=mission_name,
                json_path=json_file,
                mission_photo_dir=mission_photo_dir,
                status="active",
                env_id=env_id,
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
                    mission_env_id=env_id,
                    batch_size=args.batch_size,
                    initial_batch_size=args.initial_batch_size,
                    images_per_chunk=args.images_per_chunk,
                    instructions=full_prompt,
                    max_steps=args.max_steps,
                    heartbeat_path=args.heartbeat_path,
                    enable_stall_protection=args.enable_stall_protection,
                    first_image_timeout_sec=args.first_image_timeout_sec,
                    image_progress_timeout_sec=args.image_progress_timeout_sec,
                    heartbeat_stale_timeout_sec=args.heartbeat_stale_timeout_sec,
                )
            except ReplayControlError as exc:
                logger.error(f"Mission {mission_name} failed via replay control: {exc}")
                _record_failure(
                    mission_name=mission_name,
                    json_path=json_file,
                    env_id=env_id,
                    failure_category="replay_runtime",
                    failure_code="replay_control_error",
                    message=str(exc),
                    source_stage="replay",
                    retriable=True,
                )
                continue
            except ReplaySupervisorLostError as exc:
                logger.error(f"Replay supervisor lost while mission {mission_name} was active: {exc}")
                _record_failure(
                    mission_name=mission_name,
                    json_path=json_file,
                    env_id=env_id,
                    failure_category="replay_runtime",
                    failure_code="replay_supervisor_lost",
                    message=str(exc),
                    source_stage="replay",
                    retriable=True,
                )
                raise SystemExit(1) from exc
            except Exception as exc:
                logger.exception("Mission %s failed with unexpected runtime error", mission_name)
                _record_failure(
                    mission_name=mission_name,
                    json_path=json_file,
                    env_id=env_id,
                    failure_category="unknown",
                    failure_code="unexpected_runtime_error",
                    message=str(exc),
                    source_stage="predict",
                    retriable=True,
                )
                continue

            _write_batch_control_or_abort(
                mission_name=mission_name,
                json_path=json_file,
                mission_photo_dir=mission_photo_dir,
                status="done",
                env_id=env_id,
            )

            logger.info(f"Finished mission: {mission_name}")
            time.sleep(2)

        _write_batch_control_or_abort("all_done", "", "", "all_done", "")
    finally:
        try:
            _persist_failed_artifacts(args.failed_log_dir, run_name, failed_records)
        except Exception as exc:
            logger.error("Failed to persist failure snapshot artifacts: %s", exc)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json_dir", default=os.path.join("jsons", "default_run"))
    parser.add_argument("--save_dir", default=os.path.join("results", "default_run"))
    parser.add_argument("--photo_dir", default=os.path.join("tests", "default_run"))
    parser.add_argument("--action_stat", default=None, help="Path to action statistics JSON.")
    parser.add_argument(
        "--instructions_json",
        default="instructions.json",
        help="Path to instructions JSON (mission_name -> task-specific instruction text).",
    )
    parser.add_argument("--server_host", default=None)
    parser.add_argument("--server_port", default=None)
    parser.add_argument("--batch_control", default=None, help="Path to batch control JSON file.")
    parser.add_argument(
        "--heartbeat_path",
        default=None,
        help="Replay guard heartbeat JSON path. Defaults to <results>/<run>/.replay_guard.json.",
    )
    parser.add_argument("--batch_size", type=int, default=2, help="Images per regular inference batch.")
    parser.add_argument(
        "--max_steps",
        type=int,
        default=0,
        help="Max successful inference steps per mission. 0 disables step-limit stopping.",
    )
    parser.add_argument(
        "--initial_batch_size",
        type=int,
        default=4,
        help="Images in the initial inference batch.",
    )
    parser.add_argument(
        "--images_per_chunk",
        type=int,
        default=4,
        help="Frames produced per replay chunk when computing global frame order.",
    )
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument(
        "--resume-missions",
        dest="resume_missions",
        action="store_true",
        help="Skip missions whose canonical inference result file already exists.",
    )
    resume_group.add_argument(
        "--no-resume-missions",
        dest="resume_missions",
        action="store_false",
        help="Disable mission-level resume and rerun all missions.",
    )
    parser.add_argument(
        "--retry-failed-only",
        action="store_true",
        help="Only run missions listed in failed_tasks_latest.jsonl (default: retriable failures only).",
    )
    parser.add_argument(
        "--failed-log-dir",
        default=None,
        help="Directory for failed_tasks.jsonl / failed_tasks_latest.jsonl / failed_summary_latest.json. "
        "Defaults to <save_dir>/_batch_logs.",
    )
    stall_group = parser.add_mutually_exclusive_group()
    stall_group.add_argument(
        "--enable-stall-protection",
        dest="enable_stall_protection",
        action="store_true",
        help="Enable replay heartbeat and image-wait timeout protections.",
    )
    stall_group.add_argument(
        "--disable-stall-protection",
        dest="enable_stall_protection",
        action="store_false",
        help="Disable replay heartbeat and image-wait timeout protections.",
    )
    parser.add_argument(
        "--first-image-timeout-sec",
        type=float,
        default=DEFAULT_FIRST_IMAGE_TIMEOUT_SEC,
        help="Timeout while waiting for the first replay image of a mission.",
    )
    parser.add_argument(
        "--image-progress-timeout-sec",
        type=float,
        default=DEFAULT_IMAGE_PROGRESS_TIMEOUT_SEC,
        help="Timeout while waiting for new replay images after initial progress.",
    )
    parser.add_argument(
        "--heartbeat-stale-timeout-sec",
        type=float,
        default=DEFAULT_HEARTBEAT_STALE_TIMEOUT_SEC,
        help="Maximum allowed replay guard heartbeat age before batch aborts.",
    )
    parser.set_defaults(resume_missions=True, enable_stall_protection=True)

    args = parser.parse_args()
    _normalize_cli_args(args)

    run_batch(args.json_dir, args.save_dir, args.photo_dir, args.server_host, args.server_port, args)
