from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from bootstrap_paths import resolve_batch_path


DEFAULT_HEARTBEAT_FILENAME = ".replay_guard.json"
DEFAULT_WORKER_HEARTBEAT_FILENAME = ".replay_worker.json"
DEFAULT_LOCK_FILENAME = ".replay_guard.lock.json"
DEFAULT_FIRST_PROGRESS_TIMEOUT_SEC = 60.0
DEFAULT_PROGRESS_STALL_TIMEOUT_SEC = 60.0
DEFAULT_HEARTBEAT_STALE_TIMEOUT_SEC = 20.0
DEFAULT_GUARD_POLL_INTERVAL = 0.5
DEFAULT_RESTART_DELAY_SEC = 1.0
DEFAULT_SIM_CLEANUP_SETTLE_SEC = 3.0
DEFAULT_WORKER_POLL_INTERVAL = 0.15
DEFAULT_WORKER_MOVE_INTERVAL = 0.15
DEFAULT_ATOMIC_WRITE_RETRIES = 8
DEFAULT_ATOMIC_WRITE_RETRY_DELAY_SEC = 0.05
GLOBAL_SIM_IMAGE_NAMES = ("Collection.exe", "UnrealZoo_UE5_5.exe")

if os.name == "nt":
    import ctypes


@dataclass
class TakeoverState:
    stale_guard_pid: int | None = None
    stale_worker_pid: int | None = None
    stale_reason: str = ""
    pending_sim_cleanup: bool = False


class GuardLockLostError(RuntimeError):
    """Raised when the current guard no longer owns the lock file."""


def _normalize_pid(value):
    try:
        pid = int(value)
    except (TypeError, ValueError):
        return None
    return pid if pid > 0 else None


def _read_json_object(path):
    if not path or not os.path.exists(path):
        return None

    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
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

    print(f"[Guard] Failed to write {label} {path}: {last_exc}")


def _write_json_exclusive(path, payload, label):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    fd_owned = True
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd_owned = False  # os.fdopen took ownership; handle's __exit__ will close it
            json.dump(payload, handle, indent=2, ensure_ascii=False)
    except Exception as exc:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass
        raise RuntimeError(f"failed to create {label} {path}: {exc}") from exc


def _run_command(command):
    return subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        check=False,
    )


def _write_batch_control(control_file, mission_name, json_path, photo_dir, status, env_id="", error=None):
    if not control_file:
        return

    payload = {
        "mission_name": mission_name,
        "json_path": json_path,
        "photo_dir": photo_dir,
        "env_id": env_id or "",
        "status": status,
        "timestamp": time.time(),
    }
    if error:
        payload["error"] = error
    _write_json_atomic(control_file, payload, "batch control")


def _write_guard_heartbeat(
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
    _write_json_atomic(heartbeat_path, payload, "replay heartbeat")


def _default_heartbeat_path(control_file):
    if not control_file:
        return None
    return os.path.join(os.path.dirname(os.path.abspath(control_file)), DEFAULT_HEARTBEAT_FILENAME)


def _default_worker_heartbeat_path(control_file):
    if not control_file:
        return None
    return os.path.join(os.path.dirname(os.path.abspath(control_file)), DEFAULT_WORKER_HEARTBEAT_FILENAME)


def _default_lock_path(control_file):
    if not control_file:
        return None
    return os.path.join(os.path.dirname(os.path.abspath(control_file)), DEFAULT_LOCK_FILENAME)


def _coerce_processed_point(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


def _heartbeat_matches_worker_ownership(heartbeat_data, worker_process, mission_name):
    if worker_process is None or not isinstance(heartbeat_data, dict):
        return False

    heartbeat_pid = _normalize_pid(heartbeat_data.get("worker_pid"))
    if heartbeat_pid != worker_process.pid:
        return False

    expected_mission = mission_name or ""
    heartbeat_mission = heartbeat_data.get("mission_name") or ""
    return heartbeat_mission == expected_mission


def _write_guard_runtime_heartbeat(
    args,
    mission_name,
    worker_process,
    recovery_attempt,
    worker_heartbeat=None,
    fallback_state="idle",
    fallback_env_id="",
    error=None,
):
    payload = worker_heartbeat if isinstance(worker_heartbeat, dict) else {}
    use_payload = _heartbeat_matches_worker_ownership(payload, worker_process, mission_name)

    effective_state = payload.get("worker_state") if use_payload else None
    effective_pid = _normalize_pid(payload.get("worker_pid")) if use_payload else None
    effective_last_progress_at = payload.get("last_progress_at") if use_payload else None
    effective_processed_point = (
        _coerce_processed_point(payload.get("processed_point")) if use_payload else -1
    )
    effective_recovery_attempt = (
        _coerce_processed_point(payload.get("recovery_attempt"))
        if use_payload and payload.get("recovery_attempt") is not None
        else int(recovery_attempt)
    )
    effective_env_id = (payload.get("env_id") if use_payload else None) or fallback_env_id or ""
    effective_error = error or (payload.get("error") if use_payload else None)

    _write_guard_heartbeat(
        args.heartbeat_path,
        mission_name or "",
        effective_state or fallback_state,
        effective_pid or (worker_process.pid if worker_process is not None else None),
        effective_recovery_attempt,
        last_progress_at=effective_last_progress_at,
        processed_point=effective_processed_point,
        env_id=effective_env_id,
        error=effective_error,
    )


def _heartbeat_age_sec(heartbeat_data):
    if not isinstance(heartbeat_data, dict):
        return None
    last_seen_at = heartbeat_data.get("last_seen_at")
    if not isinstance(last_seen_at, (int, float)):
        return None
    return max(0.0, time.time() - float(last_seen_at))


def _progress_age_sec(heartbeat_data):
    if not isinstance(heartbeat_data, dict):
        return None

    last_progress_at = heartbeat_data.get("last_progress_at")
    if not isinstance(last_progress_at, (int, float)):
        return None
    return max(0.0, time.time() - float(last_progress_at))


def _heartbeat_reports_failed(heartbeat_data, mission_name):
    if not isinstance(heartbeat_data, dict):
        return False
    return (
        heartbeat_data.get("worker_state") == "failed"
        and (heartbeat_data.get("mission_name") or "") == (mission_name or "")
    )


def _control_reports_failed(control_data, mission_name):
    if not isinstance(control_data, dict):
        return False
    return (
        control_data.get("status") == "failed"
        and (control_data.get("mission_name") or "") == (mission_name or "")
    )


def _verify_failure_state_persisted(args, mission_name):
    heartbeat_failed = _heartbeat_reports_failed(
        _read_json_object(args.heartbeat_path),
        mission_name,
    )
    control_failed = _control_reports_failed(
        _read_json_object(args.batch_control),
        mission_name,
    )

    if heartbeat_failed and control_failed:
        return

    if heartbeat_failed or control_failed:
        print(
            "[Guard] Warning: failure state was only partially persisted "
            f"for mission {mission_name} "
            f"(heartbeat_failed={heartbeat_failed}, control_failed={control_failed})"
        )
        return

    raise RuntimeError(
        f"failed to persist replay failure state for mission {mission_name}; "
        "neither heartbeat nor batch control reports failed"
    )


def _mission_result_path(control_file, mission_name):
    result_root = os.path.dirname(os.path.abspath(control_file))
    return os.path.join(result_root, mission_name, f"inference_results_{mission_name}.json")


def _canonical_photo_dir(photo_root, mission_name):
    return os.path.join(photo_root, mission_name)


def _unique_path(path):
    if not os.path.exists(path):
        return path

    stem, suffix = os.path.splitext(path)
    index = 1
    while True:
        candidate = f"{stem}_{index}{suffix}"
        if not os.path.exists(candidate):
            return candidate
        index += 1


def _archive_failed_artifacts(control_file, photo_root, mission_name):
    archived_paths = []

    result_path = _mission_result_path(control_file, mission_name)
    if os.path.exists(result_path):
        failed_dir = os.path.join(os.path.dirname(result_path), "failed")
        os.makedirs(failed_dir, exist_ok=True)
        destination = _unique_path(os.path.join(failed_dir, os.path.basename(result_path)))
        shutil.move(result_path, destination)
        archived_paths.append(destination)

    photo_dir = _canonical_photo_dir(photo_root, mission_name)
    if os.path.exists(photo_dir):
        failed_root = os.path.join(photo_root, "_failed")
        os.makedirs(failed_root, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        destination = _unique_path(os.path.join(failed_root, f"{mission_name}_{timestamp}"))
        shutil.move(photo_dir, destination)
        archived_paths.append(destination)

    return archived_paths


def _pid_is_running(pid):
    pid = _normalize_pid(pid)
    if pid is None:
        return False

    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    process_query_limited_information = 0x1000
    handle = ctypes.windll.kernel32.OpenProcess(process_query_limited_information, False, pid)
    if handle:
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    return False


def _terminate_pid(pid, label):
    pid = _normalize_pid(pid)
    if pid is None:
        return True, f"{label}: no PID to terminate"

    if pid == os.getpid():
        return True, f"{label}: skipping self PID {pid}"

    if not _pid_is_running(pid):
        return True, f"{label}: PID {pid} is not running"

    if os.name == "nt":
        result = _run_command(["taskkill", "/PID", str(pid), "/T", "/F"])
        if result.returncode == 0 or not _pid_is_running(pid):
            return True, f"{label}: terminated PID {pid}"
        message = (
            f"{label}: failed to terminate PID {pid} (rc={result.returncode}). "
            f"stdout={result.stdout.strip()} stderr={result.stderr.strip()}"
        )
        return False, message
    else:
        try:
            os.kill(pid, signal.SIGTERM)
            for _ in range(10):
                time.sleep(0.2)
                if not _pid_is_running(pid):
                    return True, f"{label}: terminated PID {pid} (SIGTERM)"
            os.kill(pid, signal.SIGKILL)
            return True, f"{label}: terminated PID {pid} (SIGKILL)"
        except ProcessLookupError:
            return True, f"{label}: PID {pid} already gone"
        except Exception as exc:
            return False, f"{label}: failed to terminate PID {pid}: {exc}"


def _image_process_exists(image_name):
    if os.name != "nt":
        return False
    result = _run_command(["tasklist", "/FI", f"IMAGENAME eq {image_name}", "/FO", "CSV", "/NH"])
    return image_name.lower() in (result.stdout or "").lower()


def _terminate_image(image_name):
    if os.name != "nt":
        return True, f"{image_name}: image-name termination is Windows-only, skipping"

    if not _image_process_exists(image_name):
        return True, f"{image_name}: no running process found"

    result = _run_command(["taskkill", "/IM", image_name, "/T", "/F"])
    if result.returncode == 0 or not _image_process_exists(image_name):
        return True, f"{image_name}: terminated all matching processes"

    message = (
        f"{image_name}: failed to terminate matching processes (rc={result.returncode}). "
        f"stdout={result.stdout.strip()} stderr={result.stderr.strip()}"
    )
    return False, message


def _cleanup_stale_owner_processes(stale_guard_pid, stale_worker_pid):
    failures = []
    print("[Guard] Cleaning up stale guard/worker ownership before takeover...")

    for label, pid in (
        ("stale replay guard", stale_guard_pid),
        ("stale replay worker", stale_worker_pid),
    ):
        ok, message = _terminate_pid(pid, label)
        print(f"[Guard] {message}")
        if not ok:
            failures.append(message)

    if failures:
        return False, " | ".join(failures)
    return True, "stale guard/worker cleanup completed"


def _cleanup_simulation_processes(args, reason):
    failures = []
    print(f"[Guard] Running simulation cleanup before worker launch: {reason}")

    for image_name in GLOBAL_SIM_IMAGE_NAMES:
        ok, message = _terminate_image(image_name)
        print(f"[Guard] {message}")
        if not ok:
            failures.append(message)

    if failures:
        return False, " | ".join(failures)

    settle_sec = max(0.0, float(args.sim_cleanup_settle_sec))
    if settle_sec > 0:
        print(f"[Guard] Waiting {settle_sec:.1f}s for simulation cleanup to settle...")
        time.sleep(settle_sec)
    return True, "simulation cleanup completed"


def _format_worker_exit(exit_code):
    if exit_code is None:
        return "worker terminated without an exit code"
    return f"worker exited with code {exit_code}"


def _clear_worker_heartbeat_file(worker_heartbeat_path, reason):
    if not worker_heartbeat_path:
        return

    try:
        os.remove(worker_heartbeat_path)
        print(f"[Guard] Cleared replay worker heartbeat before launch: {reason}")
    except FileNotFoundError:
        return
    except Exception as exc:
        print(
            f"[Guard] Warning: failed to clear replay worker heartbeat "
            f"{worker_heartbeat_path} before launch ({reason}): {exc}"
        )


def _lock_payload(args, guard_pid, acquired_at):
    return {
        "batch_control": args.batch_control,
        "guard_pid": int(guard_pid),
        "heartbeat_path": args.heartbeat_path,
        "worker_heartbeat_path": args.worker_heartbeat_path,
        "acquired_at": float(acquired_at),
        "last_seen_at": time.time(),
        "hostname": socket.gethostname(),
    }


def _format_lock_diagnostic(lock_data, lock_path):
    if not isinstance(lock_data, dict):
        return f"lock={lock_path} data=missing"

    owner_pid = _normalize_pid(lock_data.get("guard_pid"))
    heartbeat_path = lock_data.get("heartbeat_path") or "n/a"
    worker_heartbeat_path = lock_data.get("worker_heartbeat_path") or "n/a"
    hostname = lock_data.get("hostname") or "n/a"
    age_sec = _heartbeat_age_sec(lock_data)
    age_text = "n/a" if age_sec is None else f"{age_sec:.1f}s"
    return (
        f"lock={lock_path}, owner_pid={owner_pid or 'n/a'}, hostname={hostname}, "
        f"last_seen_age={age_text}, guard_heartbeat={heartbeat_path}, "
        f"worker_heartbeat={worker_heartbeat_path}"
    )


def _read_guard_lock(lock_path):
    return _read_json_object(lock_path)


def _refresh_guard_lock(args, guard_pid, acquired_at):
    current = _read_guard_lock(args.lock_path)
    owner_pid = _normalize_pid(current.get("guard_pid")) if isinstance(current, dict) else None
    if owner_pid != guard_pid:
        raise GuardLockLostError(
            f"lock ownership changed; expected guard_pid={guard_pid}, current={owner_pid}, lock={args.lock_path}"
        )

    _write_json_atomic(
        args.lock_path,
        _lock_payload(args, guard_pid, acquired_at),
        "replay guard lock",
    )


def _remove_guard_lock_if_owner(lock_path, guard_pid):
    current = _read_guard_lock(lock_path)
    owner_pid = _normalize_pid(current.get("guard_pid")) if isinstance(current, dict) else None
    if owner_pid != guard_pid:
        return

    try:
        os.remove(lock_path)
        print(f"[Guard] Released replay guard lock: {lock_path}")
    except FileNotFoundError:
        return
    except Exception as exc:
        print(f"[Guard] Failed to remove replay guard lock {lock_path}: {exc}")


def _acquire_guard_lock(args):
    guard_pid = os.getpid()
    acquired_at = time.time()

    while True:
        payload = _lock_payload(args, guard_pid, acquired_at)
        try:
            _write_json_exclusive(args.lock_path, payload, "replay guard lock")
            print(f"[Guard] Acquired replay guard lock: {args.lock_path}")
            return acquired_at, TakeoverState()
        except FileExistsError:
            existing_lock = _read_guard_lock(args.lock_path)
            owner_pid = _normalize_pid(existing_lock.get("guard_pid")) if isinstance(existing_lock, dict) else None
            age_sec = _heartbeat_age_sec(existing_lock)
            owner_alive = _pid_is_running(owner_pid)
            lock_is_healthy = (
                owner_alive
                and age_sec is not None
                and age_sec <= float(args.heartbeat_stale_timeout_sec)
            )

            if lock_is_healthy:
                print("[Guard] Another replay guard is already active. Refusing to start.")
                print(f"[Guard] {_format_lock_diagnostic(existing_lock, args.lock_path)}")
                raise SystemExit(1)

            stale_reason = (
                f"owner_pid={owner_pid or 'n/a'} owner_alive={owner_alive} "
                f"last_seen_age={'n/a' if age_sec is None else f'{age_sec:.1f}s'}"
            )
            stale_owner_pid = owner_pid
            stale_worker_pid = _normalize_pid(
                (_read_json_object(args.worker_heartbeat_path) or {}).get("worker_pid")
            )
            print("[Guard] Stale replay guard lock detected, taking ownership.")
            print(f"[Guard] {_format_lock_diagnostic(existing_lock, args.lock_path)}")

            try:
                os.remove(args.lock_path)
            except FileNotFoundError:
                continue
            except Exception as exc:
                print(f"[Guard] Failed to remove stale lock {args.lock_path}: {exc}")
                time.sleep(0.2)
                continue

            try:
                _write_json_exclusive(args.lock_path, payload, "replay guard lock")
            except FileExistsError:
                time.sleep(0.2)
                continue

            # Guard against concurrent takeover: two guards may both remove the
            # stale lock and both succeed at _write_json_exclusive (the second
            # deletes the first's freshly-written lock before writing its own).
            # Read back immediately; if the PID is no longer ours we lost the
            # race and must retry rather than proceeding as a false owner.
            verify = _read_guard_lock(args.lock_path)
            if not (isinstance(verify, dict) and _normalize_pid(verify.get("guard_pid")) == guard_pid):
                print(f"[Guard] Lock ownership lost immediately after takeover (concurrent race). Retrying...")
                time.sleep(0.2)
                continue

            print(f"[Guard] Takeover complete. New owner PID={guard_pid}, lock={args.lock_path}")
            ok, message = _cleanup_stale_owner_processes(stale_owner_pid, stale_worker_pid)
            if not ok:
                print(f"[Guard] Warning: stale owner cleanup reported failures: {message}")

            return acquired_at, TakeoverState(
                stale_guard_pid=owner_pid,
                stale_worker_pid=stale_worker_pid,
                stale_reason=stale_reason,
                pending_sim_cleanup=True,
            )


def _schedule_recovery_or_fail(args, mission_name, json_path, env_id, recovery_attempt, reason, heartbeat_data):
    last_progress_at = None
    processed_point = -1
    if isinstance(heartbeat_data, dict):
        last_progress_at = heartbeat_data.get("last_progress_at")
        processed_point = heartbeat_data.get("processed_point", -1)

    next_attempt = int(recovery_attempt) + 1
    if next_attempt > int(args.mission_recovery_max_attempts):
        final_error = (
            f"{reason}; exceeded recovery limit ({args.mission_recovery_max_attempts})"
        )
        archived_paths = _archive_failed_artifacts(args.batch_control, args.save_dir, mission_name)
        _write_guard_heartbeat(
            args.heartbeat_path,
            mission_name,
            "failed",
            None,
            recovery_attempt,
            last_progress_at=last_progress_at,
            processed_point=processed_point,
            env_id=env_id,
            error=final_error,
        )
        _write_batch_control(
            args.batch_control,
            mission_name,
            json_path,
            _canonical_photo_dir(args.save_dir, mission_name),
            "failed",
            env_id,
            error=final_error,
        )
        _verify_failure_state_persisted(args, mission_name)
        print(f"[Guard] Mission {mission_name} marked failed: {final_error}")
        for archived_path in archived_paths:
            print(f"[Guard] Archived failed artifact -> {archived_path}")
        return 0

    _write_guard_heartbeat(
        args.heartbeat_path,
        mission_name,
        "recovering",
        None,
        next_attempt,
        last_progress_at=last_progress_at,
        processed_point=processed_point,
        env_id=env_id,
        error=reason,
    )
    print(
        f"[Guard] Scheduled recovery {next_attempt}/{args.mission_recovery_max_attempts} "
        f"for mission {mission_name}: {reason}"
    )
    time.sleep(float(args.restart_delay_sec))
    return next_attempt


def _worker_command(args, recovery_attempt):
    command = [
        sys.executable,
        args.worker_script,
        "--save_dir",
        args.save_dir,
        "--batch_control",
        args.batch_control,
        "--images_per_chunk",
        str(args.images_per_chunk),
        "--chunk_duration",
        str(args.chunk_duration),
        "--heartbeat-path",
        args.worker_heartbeat_path,
        "--first-progress-timeout-sec",
        str(args.first_progress_timeout_sec),
        "--progress-stall-timeout-sec",
        str(args.progress_stall_timeout_sec),
        "--recovery-attempt",
        str(recovery_attempt),
        "--worker-mode",
        "--poll_interval",
        str(args.worker_poll_interval),
        "--move_interval",
        str(args.worker_move_interval),
        "-s",
        str(args.seed),
        "-t",
        str(args.time_dilation),
        "-d",
        str(args.early_done),
    ]
    if args.monitor:
        command.append("--monitor")
    if args.offscreen:
        command.append("--offscreen")
    return command


def _start_worker(args, recovery_attempt):
    command = _worker_command(args, recovery_attempt)
    creationflags = 0
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

    _clear_worker_heartbeat_file(
        args.worker_heartbeat_path,
        f"attempt={recovery_attempt}",
    )
    print(f"[Guard] Starting replay worker (attempt={recovery_attempt}): {' '.join(command)}")
    return subprocess.Popen(
        command,
        cwd=str(Path(args.worker_script).resolve().parent),
        creationflags=creationflags,
    )


def _stop_worker(worker_process):
    if worker_process is None:
        return

    if worker_process.poll() is not None:
        return

    try:
        worker_process.terminate()
        worker_process.wait(timeout=5)
        return
    except Exception:
        pass

    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(worker_process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        try:
            worker_process.kill()
        except Exception:
            pass

    try:
        worker_process.wait(timeout=5)
    except Exception:
        pass


def _start_idle_worker(args):
    try:
        worker_process = _start_worker(args, 0)
    except Exception as exc:
        print(f"[Guard] Failed to start idle replay worker: {exc}")
        time.sleep(float(args.restart_delay_sec))
        return None

    _write_guard_heartbeat(args.heartbeat_path, "", "starting", worker_process.pid, 0)
    return worker_process


def _start_active_worker(args, mission_name, json_path, env_id, recovery_attempt, takeover_state):
    cleanup_reason = "initial active mission start"
    if takeover_state.pending_sim_cleanup:
        cleanup_reason = f"post-takeover mission start ({takeover_state.stale_reason or 'stale previous owner'})"
    elif recovery_attempt > 0:
        cleanup_reason = f"mission recovery restart #{recovery_attempt}"

    cleanup_ok, cleanup_message = _cleanup_simulation_processes(args, cleanup_reason)
    if not cleanup_ok:
        reason = f"simulation cleanup failed before worker launch: {cleanup_message}"
        updated_attempt = _schedule_recovery_or_fail(
            args,
            mission_name,
            json_path,
            env_id,
            recovery_attempt,
            reason,
            _read_json_object(args.worker_heartbeat_path),
        )
        return updated_attempt, None, takeover_state

    worker_state = "recovering" if recovery_attempt > 0 else "starting"
    try:
        worker_process = _start_worker(args, recovery_attempt)
    except Exception as exc:
        reason = f"failed to spawn replay worker: {exc}"
        updated_attempt = _schedule_recovery_or_fail(
            args,
            mission_name,
            json_path,
            env_id,
            recovery_attempt,
            reason,
            _read_json_object(args.worker_heartbeat_path),
        )
        return updated_attempt, None, takeover_state

    _write_guard_heartbeat(
        args.heartbeat_path,
        mission_name,
        worker_state,
        worker_process.pid,
        recovery_attempt,
        env_id=env_id,
    )
    takeover_state.pending_sim_cleanup = False
    return recovery_attempt, worker_process, takeover_state


def _run_guard(args):
    guard_pid = os.getpid()
    acquired_at, takeover_state = _acquire_guard_lock(args)
    worker_process = None
    worker_started_monotonic = None
    current_mission_key = None
    recovery_attempt = 0
    needs_clean_active_launch = True

    try:
        while True:
            try:
                _refresh_guard_lock(args, guard_pid, acquired_at)
            except GuardLockLostError as exc:
                print(f"[Guard] Lost replay guard lock ownership: {exc}")
                return 1

            control_data = _read_json_object(args.batch_control) or {}
            status = control_data.get("status")
            mission_name = control_data.get("mission_name") or ""
            json_path = control_data.get("json_path") or ""
            env_id = control_data.get("env_id") or ""
            mission_key = (mission_name, json_path) if status == "active" and mission_name and json_path else None
            worker_heartbeat = _read_json_object(args.worker_heartbeat_path)

            if mission_key != current_mission_key:
                current_mission_key = mission_key
                recovery_attempt = 0
                if mission_key:
                    print(f"[Guard] Active mission changed to {mission_name}")

            if status == "all_done":
                print("[Guard] Received all_done. Stopping replay worker.")
                _stop_worker(worker_process)
                worker_started_monotonic = None
                _write_guard_heartbeat(args.heartbeat_path, "", "idle", None, 0)
                return 0

            if mission_key and worker_process is not None and needs_clean_active_launch:
                heartbeat_data = worker_heartbeat or {}
                heartbeat_mission = heartbeat_data.get("mission_name") or ""
                heartbeat_state = heartbeat_data.get("worker_state") or ""
                if heartbeat_mission != mission_name or heartbeat_state not in ("starting", "recovering", "running"):
                    print(
                        f"[Guard] Forcing a clean first active launch for mission {mission_name}. "
                        "Stopping idle worker before simulation cleanup."
                    )
                    _stop_worker(worker_process)
                    worker_process = None
                    worker_started_monotonic = None
                    time.sleep(float(args.poll_interval))
                    continue
                needs_clean_active_launch = False

            if worker_process is None:
                fallback_state = "recovering" if mission_key and recovery_attempt > 0 else ("starting" if mission_key else "idle")
                _write_guard_runtime_heartbeat(
                    args,
                    mission_name if mission_key else "",
                    None,
                    recovery_attempt,
                    worker_heartbeat=worker_heartbeat,
                    fallback_state=fallback_state,
                    fallback_env_id=env_id if mission_key else "",
                )
                if mission_key:
                    recovery_attempt, worker_process, takeover_state = _start_active_worker(
                        args,
                        mission_name,
                        json_path,
                        env_id,
                        recovery_attempt,
                        takeover_state,
                    )
                    if worker_process is not None:
                        worker_started_monotonic = time.monotonic()
                        needs_clean_active_launch = False
                else:
                    worker_process = _start_idle_worker(args)
                    if worker_process is not None:
                        worker_started_monotonic = time.monotonic()

                time.sleep(float(args.poll_interval))
                continue

            exit_code = worker_process.poll()
            if exit_code is not None:
                worker_process = None
                worker_started_monotonic = None
                if mission_key:
                    recovery_attempt = _schedule_recovery_or_fail(
                        args,
                        mission_name,
                        json_path,
                        env_id,
                        recovery_attempt,
                        _format_worker_exit(exit_code),
                        worker_heartbeat,
                    )
                else:
                    print(f"[Guard] Worker exited while idle: {_format_worker_exit(exit_code)}")

                time.sleep(float(args.poll_interval))
                continue

            fallback_state = "recovering" if mission_key and recovery_attempt > 0 else ("running" if mission_key else "idle")
            _write_guard_runtime_heartbeat(
                args,
                mission_name if mission_key else "",
                worker_process,
                recovery_attempt,
                worker_heartbeat=worker_heartbeat,
                fallback_state=fallback_state,
                fallback_env_id=env_id if mission_key else "",
            )

            heartbeat_data = (
                worker_heartbeat
                if _heartbeat_matches_worker_ownership(
                    worker_heartbeat,
                    worker_process,
                    mission_name if mission_key else "",
                )
                else None
            )
            heartbeat_age = _heartbeat_age_sec(heartbeat_data)
            startup_age = None
            if worker_started_monotonic is not None:
                startup_age = time.monotonic() - worker_started_monotonic
            if heartbeat_age is None and startup_age is not None and startup_age <= float(args.heartbeat_stale_timeout_sec):
                time.sleep(float(args.poll_interval))
                continue
            if heartbeat_age is None or heartbeat_age > float(args.heartbeat_stale_timeout_sec):
                reason = (
                    "worker heartbeat missing"
                    if heartbeat_age is None
                    else f"worker heartbeat stale for {heartbeat_age:.1f}s"
                )
                _stop_worker(worker_process)
                worker_process = None
                worker_started_monotonic = None
                if mission_key:
                    recovery_attempt = _schedule_recovery_or_fail(
                        args,
                        mission_name,
                        json_path,
                        env_id,
                        recovery_attempt,
                        reason,
                        heartbeat_data,
                    )
                else:
                    print(f"[Guard] Idle worker heartbeat stale. Restarting idle worker: {reason}")

                time.sleep(float(args.poll_interval))
                continue

            if mission_key:
                progress_recovery_reason = None
                heartbeat_mission = heartbeat_data.get("mission_name") or ""
                heartbeat_state = heartbeat_data.get("worker_state") or ""
                heartbeat_matches_mission = heartbeat_mission == mission_name
                heartbeat_can_report_progress = heartbeat_state in ("starting", "recovering", "running")

                if heartbeat_matches_mission and heartbeat_can_report_progress:
                    progress_age = _progress_age_sec(heartbeat_data)
                    if progress_age is None:
                        first_timeout = float(args.first_progress_timeout_sec)
                        if startup_age is not None and startup_age > first_timeout:
                            progress_recovery_reason = (
                                f"worker reported no replay progress within {first_timeout:.1f}s"
                            )
                    else:
                        progress_timeout = float(args.progress_stall_timeout_sec)
                        if progress_timeout > 0 and progress_age > progress_timeout:
                            processed_point = _coerce_processed_point(
                                heartbeat_data.get("processed_point")
                            )
                            progress_recovery_reason = (
                                f"worker replay progress stale for {progress_age:.1f}s "
                                f"after processed point {processed_point}"
                            )

                if progress_recovery_reason:
                    _stop_worker(worker_process)
                    worker_process = None
                    worker_started_monotonic = None
                    recovery_attempt = _schedule_recovery_or_fail(
                        args,
                        mission_name,
                        json_path,
                        env_id,
                        recovery_attempt,
                        progress_recovery_reason,
                        heartbeat_data,
                    )
                    time.sleep(float(args.poll_interval))
                    continue

            time.sleep(float(args.poll_interval))
    finally:
        _stop_worker(worker_process)
        _remove_guard_lock_if_owner(args.lock_path, guard_pid)


def _normalize_cli_args(args):
    args.save_dir = resolve_batch_path(args.save_dir)
    args.batch_control = resolve_batch_path(args.batch_control)
    if args.heartbeat_path:
        args.heartbeat_path = resolve_batch_path(args.heartbeat_path)
    else:
        args.heartbeat_path = _default_heartbeat_path(args.batch_control)

    if args.worker_heartbeat_path:
        args.worker_heartbeat_path = resolve_batch_path(args.worker_heartbeat_path)
    else:
        args.worker_heartbeat_path = _default_worker_heartbeat_path(args.batch_control)

    if args.lock_path:
        args.lock_path = resolve_batch_path(args.lock_path)
    else:
        args.lock_path = _default_lock_path(args.batch_control)

    if args.worker_script:
        args.worker_script = resolve_batch_path(args.worker_script)
    else:
        args.worker_script = str((Path(__file__).resolve().parent / "inference_replay_mode.py").resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_dir", default=os.path.join("tests", "default_run"))
    parser.add_argument("--batch_control", required=True, help="Path to batch control JSON file.")
    parser.add_argument("--heartbeat-path", default=None, help="Replay guard heartbeat JSON path.")
    parser.add_argument(
        "--worker-heartbeat-path",
        default=None,
        help="Replay worker heartbeat JSON path monitored by the guard.",
    )
    parser.add_argument("--lock-path", default=None, help="Replay guard single-instance lock JSON path.")
    parser.add_argument("--worker-script", default=None, help="Path to inference_replay_mode.py.")
    parser.add_argument("--images_per_chunk", type=int, default=4)
    parser.add_argument("--chunk_duration", type=float, default=2.0)
    parser.add_argument("--mission-recovery-max-attempts", type=int, default=3)
    parser.add_argument("--first-progress-timeout-sec", type=float, default=DEFAULT_FIRST_PROGRESS_TIMEOUT_SEC)
    parser.add_argument("--progress-stall-timeout-sec", type=float, default=DEFAULT_PROGRESS_STALL_TIMEOUT_SEC)
    parser.add_argument("--heartbeat-stale-timeout-sec", type=float, default=DEFAULT_HEARTBEAT_STALE_TIMEOUT_SEC)
    parser.add_argument("--poll-interval", type=float, default=DEFAULT_GUARD_POLL_INTERVAL)
    parser.add_argument("--restart-delay-sec", type=float, default=DEFAULT_RESTART_DELAY_SEC)
    parser.add_argument("--sim-cleanup-settle-sec", type=float, default=DEFAULT_SIM_CLEANUP_SETTLE_SEC)
    parser.add_argument("--worker-poll-interval", type=float, default=DEFAULT_WORKER_POLL_INTERVAL)
    parser.add_argument("--worker-move-interval", type=float, default=DEFAULT_WORKER_MOVE_INTERVAL)
    parser.add_argument("-s", "--seed", default=0)
    parser.add_argument("-t", "--time_dilation", default=10)
    parser.add_argument("-d", "--early_done", default=-1)
    parser.add_argument("-m", "--monitor", action="store_true")
    parser.add_argument("--offscreen", action="store_true", help="Launch the simulator in offscreen (headless) mode via -RenderOffScreen")
    args = parser.parse_args()

    _normalize_cli_args(args)

    print("[Guard] Replay guard started")
    print(f"[Guard] save_dir={args.save_dir}")
    print(f"[Guard] batch_control={args.batch_control}")
    print(f"[Guard] heartbeat_path={args.heartbeat_path}")
    print(f"[Guard] worker_heartbeat_path={args.worker_heartbeat_path}")
    print(f"[Guard] lock_path={args.lock_path}")
    print(f"[Guard] worker_script={args.worker_script}")
    print(
        "[Guard] recovery_max=%s first_progress_timeout=%.1fs progress_stall_timeout=%.1fs "
        "heartbeat_stale_timeout=%.1fs sim_cleanup_settle=%.1fs"
        % (
            args.mission_recovery_max_attempts,
            float(args.first_progress_timeout_sec),
            float(args.progress_stall_timeout_sec),
            float(args.heartbeat_stale_timeout_sec),
            float(args.sim_cleanup_settle_sec),
        )
    )

    raise SystemExit(_run_guard(args))
