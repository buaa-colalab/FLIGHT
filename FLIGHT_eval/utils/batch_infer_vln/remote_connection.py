import base64
import glob
import json
import os
import time
import logging
from io import BytesIO
from pathlib import Path
from typing import List, Optional, Set, Dict, Tuple

import requests
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

IMG_INPUT_SIZE = (640, 480)
DEFAULT_SERVER_HOST = "127.0.0.1"
DEFAULT_SERVER_PORT = 5007
DY_FILTER_THRESHOLD = 2.74
DYAW_FILTER_THRESHOLD = 1.21
BATCH_INFER_DIR = Path(__file__).resolve().parent
DEFAULT_PHOTO_DIR = str((BATCH_INFER_DIR / "tests" / "default_run" / "land").resolve())
DEFAULT_TARGET_JSON = str((BATCH_INFER_DIR / "jsons" / "default_run" / "land.json").resolve())
DEFAULT_ACTION_STAT_JSON = str((BATCH_INFER_DIR / "action_stat.json").resolve())
DEFAULT_SAVE_JSON_DIR = str((BATCH_INFER_DIR / "results" / "default_run").resolve())

def _encode_image_to_base64(image: Image.Image) -> str:
    if image.size != IMG_INPUT_SIZE:
        image = image.resize(IMG_INPUT_SIZE)
    img_io = BytesIO()
    image.save(img_io, format='PNG')
    img_data = img_io.getvalue()
    return base64.b64encode(img_data).decode('utf-8')

def send_prediction_batch(
    images: List[Image.Image],
    server_url: str,
    reset_history: bool = False,
    instructions: Optional[str] = None,
):
    encoded_images = [_encode_image_to_base64(img) for img in images]
    payload = {
        "images": encoded_images,
        "reset_history": reset_history,
    }
    if instructions is not None:
        payload["instructions"] = instructions
    headers = {"Content-Type": "application/json"}
    resp = requests.post(server_url, data=json.dumps(payload), headers=headers, timeout=25)
    resp.raise_for_status()
    return resp.json()


def send_images_remote(
    source_dir: str,
    server_url: str,
    save_json_path: Optional[str] = None,
    target_json_path: Optional[str] = None,
    action_stat_path: Optional[str] = None,
    batch_size: int = 2,
    initial_batch_size: int = 4,
    fps: float = 4.0,
    poll_interval: float = 0.5,
    images_per_chunk: int = 4,
    instructions: Optional[str] = None,
) -> None:
    patterns = ["*.png", "*.jpg", "*.jpeg"]
    save_json_path = _resolve_save_path(save_json_path, source_dir)
    positions_store: List[dict] = _load_positions_store(save_json_path)

    # Load action stats for denormalization
    action_stats = None
    if action_stat_path and os.path.exists(action_stat_path):
        try:
            with open(action_stat_path, 'r') as f:
                action_stats = json.load(f)
            logger.info(f"Remote: loaded action stats from {action_stat_path}")
        except Exception as e:
            logger.error(f"Remote: failed to load action stats: {e}")

    def _list_images() -> List[str]:
        chunk_dirs = glob.glob(os.path.join(source_dir, "chunk_*"))
        def get_chunk_idx(path: str) -> int:
            name = os.path.basename(path)
            parts = name.split('_')
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1])
            return 0

        chunk_dirs = sorted(chunk_dirs, key=get_chunk_idx)
        file_list: List[str] = []
        for d in chunk_dirs:
            imgs = []
            for pat in patterns:
                imgs.extend(glob.glob(os.path.join(d, pat)))
            imgs.sort()  
            file_list.extend(imgs)
        return file_list

    def _extract_idx(path: str) -> Optional[int]:
        name = os.path.basename(path)
        stem, _ = os.path.splitext(name)
        
        parent_dir = os.path.dirname(path)
        parent_name = os.path.basename(parent_dir)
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

    def _wait_for_first_image() -> List[str]:
        while True:
            current = _list_images()
            if current:
                return current
            logger.info(f"Remote: waiting for images in {source_dir} ...")
            time.sleep(max(0.1, float(poll_interval)))

    files = _wait_for_first_image()
    files_with_idx = [(fp, _extract_idx(fp)) for fp in files]
    files_with_idx = [(fp, idx) for fp, idx in files_with_idx if idx is not None]
    files_sorted = [fp for fp, _ in sorted(files_with_idx, key=lambda x: x[1])] if files_with_idx else list(files)

    logger.info(f"Remote: detected first {len(files_sorted)} images in {source_dir}")

    try:
        # Probe without sending image data first to check connectivity
        try:
            
            probe_payload = {
                "images": [], 
                "reset_history": False, 
                "instructions": "probe"
            }
            probe_headers = {"Content-Type": "application/json"}
            requests.post(server_url, data=json.dumps(probe_payload), headers=probe_headers, timeout=5)
            pass
        except requests.exceptions.ConnectionError:
            raise Exception("Connection refused")
        except Exception:
            pass
            
        logger.info("Remote: server reachable (probe)")
    except Exception as e:
        logger.error(f"Remote: server unreachable, aborting. Error: {e}")
        _write_positions_json(positions_store, save_json_path)
        return

    processed: Set[str] = set()
    pending: List[str] = list(files_sorted)
    enqueued: Set[str] = set(files_sorted)

    batch_size = max(1, int(batch_size))
    initial_batch_size = max(1, int(initial_batch_size))
    fps = max(0.0001, float(fps))
    target_interval = batch_size / fps 
    last_send_ts = time.monotonic() - target_interval
    first_batch = True

    try:
        while True:
            new_files: List[str] = []
            current_files = _list_images()
            new_files = [fp for fp in current_files if fp not in enqueued]

            if new_files:
                pending.extend(new_files)
                enqueued.update(new_files)
                logger.info(f"Remote: detected {len(new_files)} new images (chunk mode)")

            # 动态决定当前批次大小：第一次使用initial_batch_size，后续使用batch_size
            current_batch_size = initial_batch_size if first_batch else batch_size

            while len(pending) >= current_batch_size:
                batch_files = pending[:current_batch_size]
                imgs: List[Image.Image] = []
                success = False
                
                try:
                    for fp in batch_files:
                        imgs.append(Image.open(fp))

                    elapsed = time.monotonic() - last_send_ts
                    if elapsed < target_interval:
                        sleep_sec = target_interval - elapsed
                        logger.debug(f"Mock mode: throttling {sleep_sec:.3f}s to match {fps} fps (batch {current_batch_size})")
                        time.sleep(sleep_sec)

                    resp = send_prediction_batch(
                        images=imgs,
                        server_url=server_url,
                        reset_history=first_batch,
                        instructions=instructions if first_batch else None,
                    )
                    
                    _append_positions_safely(positions_store, resp, save_json_path)
                    
                    if target_json_path:
                        _append_to_start_positions_json(target_json_path, resp, action_stats)

                    processed.update(batch_files)
                    logger.info(f"Remote: batch sent ({len(processed)} total, batch_size={current_batch_size}): {batch_files}")
                    last_send_ts = time.monotonic()
                    success = True
                    first_batch = False
                    
                except Exception as e:
                    logger.error(f"Remote: failed to send batch {batch_files}: {e}. Retrying...")
                    time.sleep(1.0) 
                finally:
                    for img in imgs:
                        try:
                            img.close()
                        except Exception:
                            pass
                
                if success:
                    pending = pending[current_batch_size:]
                    # 更新current_batch_size，因为first_batch可能已经改变
                    current_batch_size = initial_batch_size if first_batch else batch_size

            if len(pending) < current_batch_size:
                logger.debug(f"Remote: waiting for more images (pending {len(pending)}/{current_batch_size})")
                time.sleep(max(0.1, float(poll_interval)))
    except KeyboardInterrupt:
        logger.info("Remote: interrupted, saving results and exiting.")
    finally:
        _write_positions_json(positions_store, save_json_path)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Mock send images to /predict without simulation.")
    parser.add_argument("--photo_dir", default=DEFAULT_PHOTO_DIR, help="pictures dir")
    parser.add_argument("--server_host", default=DEFAULT_SERVER_HOST, help="server host/IP")
    parser.add_argument("--server_port", type=int, default=DEFAULT_SERVER_PORT, help="PORT")
    parser.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    parser.add_argument("--save_json", default=DEFAULT_SAVE_JSON_DIR, help="save results")
    parser.add_argument("--target_json", default=DEFAULT_TARGET_JSON, help="target json to append converted actions")
    parser.add_argument("--action_stat", default=DEFAULT_ACTION_STAT_JSON, help="action stat json for denormalization")
    parser.add_argument("--batch_size", type=int, default=2, help="每批发送的图片数量（影响速率）")
    parser.add_argument("--initial_batch_size", type=int, default=4, help="首批发送的图片数量")
    parser.add_argument("--fps", type=float, default=2, help="期望的发送帧率（配合batch_size节流）")
    parser.add_argument("--poll_interval", type=float, default=0.4, help="poll interval seconds for new images")
    parser.add_argument("--images_per_chunk", type=int, default=4, help="chunk模式下每个chunk的帧数，用于计算全局索引")
    parser.add_argument("--instructions", default=None, help="Optional mission instructions to send on first batch only")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format='[%(levelname)s] %(asctime)s - %(name)s - %(message)s'
    )

    server_url = f"http://{args.server_host}:{args.server_port}/predict"
    send_images_remote(
        args.photo_dir,
        server_url,
        save_json_path=args.save_json,
        target_json_path=args.target_json,
        action_stat_path=args.action_stat,
        batch_size=args.batch_size,
        initial_batch_size=args.initial_batch_size,
        fps=args.fps,
        poll_interval=args.poll_interval,
        images_per_chunk=args.images_per_chunk,
        instructions=args.instructions,
    )


def _resolve_save_path(save_json_path: Optional[str], source_dir: str) -> str:
    if save_json_path is None:
        return os.path.join(source_dir, "inference_results.json")
    if os.path.isdir(save_json_path):
        ts = int(time.time())
        return os.path.join(save_json_path, f"inference_results_{ts}.json")
    if save_json_path.endswith(os.sep):
        os.makedirs(save_json_path, exist_ok=True)
        ts = int(time.time())
        return os.path.join(save_json_path, f"inference_results_{ts}.json")
    parent = os.path.dirname(save_json_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return save_json_path


def _load_positions_store(path: str) -> List[dict]:
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return data
            if isinstance(data, dict):
                logger.warning(f"Remote: existing {path} is dict (old format), backing up and starting new list.")
                try:
                    os.rename(path, path + ".bak")
                except:
                    pass
                return []
            logger.warning(f"Remote: existing {path} unexpected format, will reinitialize.")
        except Exception as e:
            logger.warning(f"Remote: failed to load {path}, will reinitialize. Error: {e}")
    return []


def _append_positions_safely(store: List[dict], resp: dict, path: str) -> None:
    if not isinstance(resp, dict):
        logger.warning("Remote: server returned non-dict, skipping save.")
        return
    
    store.append(resp)
    _write_positions_json(store, path)


def _write_positions_json(store: List[dict], path: str) -> None:
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(store, f, ensure_ascii=False, indent=2)
        logger.info(f"Remote: positions saved to {path}")
    except Exception as e:
        logger.error(f"Remote: failed to save positions to {path}: {e}")


def euler_to_rotation_matrix(pitch: float, yaw: float, roll: float) -> np.ndarray:
    """
    将欧拉角（pitch, yaw, roll）转换为旋转矩阵
    使用 ZYX 顺序（先绕 Z 轴旋转 yaw，再绕 Y 轴旋转 pitch，最后绕 X 轴旋转 roll）
    Args:
        pitch: 俯仰角（度）
        yaw: 偏航角（度）
        roll: 翻滚角（度）
    Returns:
        3x3 旋转矩阵
    """
    # 转换为弧度
    pitch_rad = np.deg2rad(pitch)
    yaw_rad = np.deg2rad(yaw)
    roll_rad = np.deg2rad(roll)
    
    # 计算各轴的旋转矩阵
    cos_p, sin_p = np.cos(pitch_rad), np.sin(pitch_rad)
    cos_y, sin_y = np.cos(yaw_rad), np.sin(yaw_rad)
    cos_r, sin_r = np.cos(roll_rad), np.sin(roll_rad)
    
    # ZYX 顺序的旋转矩阵
    R_z = np.array([
        [cos_y, -sin_y, 0],
        [sin_y, cos_y, 0],
        [0, 0, 1]
    ])
    
    R_y = np.array([
        [cos_p, 0, sin_p],
        [0, 1, 0],
        [-sin_p, 0, cos_p]
    ])
    
    R_x = np.array([
        [1, 0, 0],
        [0, cos_r, -sin_r],
        [0, sin_r, cos_r]
    ])
    
    # 组合旋转：R = R_z * R_y * R_x
    R = R_z @ R_y @ R_x
    return R


def _append_to_start_positions_json(target_path: str, resp: dict, action_stats: Optional[Dict] = None) -> None:
    # 尝试多种可能的键名：actions, vla_actions
    actions = resp.get("actions")
    if actions is None:
        actions = resp.get("vla_actions")  # 添加对 vla_actions 的支持
    if actions is None:
        inner = resp.get("response", {})
        if isinstance(inner, dict):
            actions = inner.get("actions")
            if actions is None:
                actions = inner.get("vla_actions")  # 也检查 response 内部的 vla_actions
    
    if not actions or not isinstance(actions, list):
        return

    half_len = len(actions) // 2
    actions_to_add = actions[:half_len]
    if not actions_to_add:
        return

    data = {"positions": []}
    if os.path.exists(target_path):
        try:
            with open(target_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if not isinstance(data, dict):
                     data = {"positions": []}
        except Exception as e:
            logger.error(f"Remote: failed to load {target_path}: {e}")
            pass
    
    if "positions" not in data:
        data["positions"] = []
    
    max_frame = -1
    last_pos = [0.0, 0.0, 0.0]
    last_yaw = 0.0

    # Find the last frame to base calculations on
    for p in data["positions"]:
        f_id = p.get("frame")
        if isinstance(f_id, int):
            if f_id > max_frame:
                max_frame = f_id
                # Extract state if available
                state = p.get("state", [])
                if isinstance(state, list) and len(state) >= 2:
                    pos = state[0]
                    rot = state[1]
                    if isinstance(pos, list) and len(pos) >= 3:
                        last_pos = [float(x) for x in pos]
                    if isinstance(rot, list) and len(rot) >= 2:
                        last_yaw = float(rot[1])
            
    current_frame = max_frame + 1
    current_time = time.time()
    
    new_entries = []
    for action in actions_to_add:
        if not isinstance(action, list) or len(action) < 4:
            continue
        
        dx, dy, dz, dyaw = action[0], action[1], action[2], action[3]

        if action_stats:
            try:

                s0 = action_stats["dim_0"]
                s1 = action_stats["dim_1"]
                s2 = action_stats["dim_2"]
                s3 = action_stats["dim_3"]
                
                dx = (dx + 1.0) / 2.0 * (s0["percentile_99"] - s0["percentile_1"]) + s0["percentile_1"]
                dy = (dy + 1.0) / 2.0 * (s1["percentile_99"] - s1["percentile_1"]) + s1["percentile_1"]
                dz = (dz + 1.0) / 2.0 * (s2["percentile_99"] - s2["percentile_1"]) + s2["percentile_1"]
                dyaw = (dyaw + 1.0) / 2.0 * (s3["percentile_99"] - s3["percentile_1"]) + s3["percentile_1"]
            except KeyError as e:
                logger.warning(f"Remote: action stats key missing {e}, skipping denorm")

        # Suppress small lateral / yaw adjustments before integrating them.
        if abs(dy) <= DY_FILTER_THRESHOLD:
            dy = 0.0
        if abs(dyaw) <= DYAW_FILTER_THRESHOLD:
            dyaw = 0.0
        
        # Transform relative position (local frame) to world frame
        # Pitch and Roll are assumed 0 for the previous state in this context
        R_prev = euler_to_rotation_matrix(0.0, last_yaw, 0.0) 
        local_pos_diff = np.array([dx, dy, dz])
        world_pos_diff = R_prev @ local_pos_diff
        
        # Accumulate
        new_x = last_pos[0] + world_pos_diff[0]
        new_y = last_pos[1] + world_pos_diff[1]
        new_z = last_pos[2] + world_pos_diff[2]
        new_yaw = last_yaw + dyaw
        
        # Update for next iteration
        last_pos = [new_x, new_y, new_z]
        last_yaw = new_yaw

        # Construct new position entry
        new_entry = {
            "state": [
                [new_x, new_y, new_z],
                [0.0, new_yaw, 0.0] 
            ],
            "time": current_time,
            "frame": current_frame,
            "image_path": f"{current_frame:06d}.png",
            "info": {
                "source": "manual"
            }
        }
        new_entries.append(new_entry)
        current_frame += 1
        current_time += 0.25

    data["positions"].extend(new_entries)
    
    try:
        parent = os.path.dirname(target_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"Remote: appended {len(new_entries)} positions to {target_path}")
    except Exception as e:
        logger.error(f"Remote: failed to write to {target_path}: {e}")


if __name__ == "__main__":
    main()
