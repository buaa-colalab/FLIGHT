import argparse
from dataclasses import dataclass
import json
import re
import time
from pathlib import Path
from typing import Any, List, Sequence

from env_registry import build_env_id, extract_env_name


PROJECT_ROOT = Path(__file__).parent.resolve()

INPUT_PATH = PROJECT_ROOT / "vln_data_testset" / "eval_unseen"
OUTPUT_DIR = PROJECT_ROOT / "jsons" / "new_full_data_filter"
INSTRUCTIONS_PATH = PROJECT_ROOT / "instructions.json"
DEFAULT_FPS = 4.0
MISSION_INSTRUCTION_PATTERNS = (
    re.compile(
        r"which mission should be executed next\..*?The overall mission instruction is:\s*\"([^\"]+)\"",
        re.DOTALL,
    ),
    re.compile(r'The overall mission instruction is:\s*"([^"]+)"'),
)


@dataclass(frozen=True)
class GenerationResult:
    mission_name: str
    env_id: str
    instruction_text: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate start_position JSON files from a source JSON file or a directory "
            "containing JSON files."
        )
    )
    parser.add_argument(
        "--input",
        "--stream",
        dest="input_path",
        default=INPUT_PATH,
        help=(
            "Input JSON file, directory, or JSONL file. Directory mode scans all '*.json' "
            "files recursively. JSONL mode reads one mission per line; the mission name is "
            "recovered from the first user message's video reference."
        ),
    )
    parser.add_argument(
        "--output-dir",
        "--output",
        dest="output_dir",
        default=OUTPUT_DIR,
        help="Directory where generated JSON files will be written.",
    )
    parser.add_argument(
        "--env-id",
        default=None,
        help="Optional env_id override. If omitted, env_id is generated from the streaming scene field.",
    )
    parser.add_argument(
        "--gt-jsonl",
        dest="gt_jsonl",
        default=None,
        help=(
            "Optional GT JSONL (lines starting with a 'mission' field). When a streaming "
            "mission lacks init_state or scene, the first GT position state and env_id are "
            "copied from the matching GT row."
        ),
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_FPS,
        help="Sampling FPS used for generated timestamps.",
    )
    parser.add_argument(
        "--num-positions",
        type=int,
        default=6,
        help="Number of positions to generate.",
    )
    return parser.parse_args()


def build_positions(
    base_pos: Sequence[float],
    base_yaw: float,
    fps: float,
    num_positions: int,
) -> List[dict]:
    interval = 1.0 / fps
    t0 = time.time()
    positions = []

    x, y, z = (float(base_pos[0]), float(base_pos[1]), float(base_pos[2]))
    yaw = float(base_yaw)

    for idx in range(num_positions):
        positions.append(
            {
                "state": [
                    [x, y, z],
                    [0.0, yaw, 0.0],
                ],
                "time": t0 + idx * interval,
                "frame": idx,
                "image_path": f"{idx:06d}.png",
                "info": {"mode": "manual"},
            }
        )
    return positions


def extract_scene(data: Any) -> str:
    if not isinstance(data, list):
        raise ValueError("streaming.json root must be a JSON array")

    for item in data:
        if isinstance(item, dict) and "scene" in item:
            scene = item.get("scene")
            if not isinstance(scene, str) or not scene.strip():
                raise ValueError("streaming.json contains an invalid `scene` field")
            return scene.strip()

    raise ValueError("streaming.json does not contain a `scene` field")


def extract_init_state(data: Any) -> Sequence[Any]:
    if not isinstance(data, list):
        raise ValueError("streaming.json root must be a JSON array")

    for item in data:
        if isinstance(item, dict) and "init_state" in item:
            init = item.get("init_state")
            if not isinstance(init, Sequence) or len(init) < 2:
                raise ValueError("streaming.json contains an invalid `init_state` field")
            return init

    raise ValueError("streaming.json does not contain an `init_state` field")


def load_gt_map(gt_jsonl: Path) -> dict[str, dict]:
    """Load a GT JSONL into {mission_stem: gt_row} pairs (mission field stripped)."""
    rows: dict[str, dict] = {}
    for line_no, line in enumerate(gt_jsonl.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        mission = row.get("mission")
        if not mission:
            raise ValueError(f"{gt_jsonl} line {line_no} is missing the 'mission' field")
        rows[mission] = {key: value for key, value in row.items() if key != "mission"}
    if not rows:
        raise ValueError(f"No GT missions found in {gt_jsonl}")
    return rows


def gt_mission_stem(mission_name: str) -> str:
    """Normalize a mission name to the GT key by stripping the _streaming suffix."""
    suffix = "_streaming"
    if mission_name.endswith(suffix):
        return mission_name[: -len(suffix)]
    return mission_name


def fallback_init_state(gt_row: dict, mission_name: str) -> Sequence[Any]:
    """init_state copied from the first GT position state ([pos, [roll, yaw, pitch]])."""
    positions = gt_row.get("positions") or []
    if not positions:
        raise ValueError(f"GT row for {mission_name} has no positions for init_state fallback")
    first_state = positions[0].get("state")
    if not isinstance(first_state, Sequence) or len(first_state) < 2:
        raise ValueError(f"GT row for {mission_name} has an invalid first state")
    return [first_state[0], first_state[1]]


def resolve_env_id(data: Any, explicit_env_id: str | None) -> str:
    if explicit_env_id:
        return explicit_env_id.strip()

    scene = extract_scene(data)
    env_name = extract_env_name(scene)
    return build_env_id(env_name)


def resolve_input_files(input_path: Path, excluded_dir: Path | None = None) -> List[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() != ".json":
            raise ValueError(f"Input file must be a JSON file: {input_path}")
        return [input_path]

    if input_path.is_dir():
        excluded_dir = excluded_dir.resolve() if excluded_dir else None
        files = []
        for file_path in sorted(input_path.rglob("*.json")):
            if excluded_dir and excluded_dir in file_path.resolve().parents:
                continue
            files.append(file_path)
        if not files:
            raise ValueError(f"No '*.json' files found in {input_path}")
        return files

    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def extract_mission_stem(data: Any) -> str:
    """Recover the mission stem from the first user message's video reference."""
    if not isinstance(data, list):
        raise ValueError("streaming.json root must be a JSON array")

    for item in data:
        if not isinstance(item, dict) or item.get("role") != "user":
            continue
        for content in item.get("content", []):
            if isinstance(content, dict) and content.get("type") == "video":
                video = content.get("video", "")
                if video:
                    return video[:-4] if video.endswith(".mp4") else video

    raise ValueError("no video reference found in mission messages")


def load_jsonl_missions(jsonl_path: Path) -> List[tuple[str, Any]]:
    """Load a JSONL file into (mission_name, data) pairs, one mission per line.

    The mission name matches what directory mode would produce: the video stem
    plus the '_streaming' suffix.
    """
    missions: List[tuple[str, Any]] = []
    for line_no, line in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{jsonl_path} line {line_no} is not valid JSON: {exc}") from exc
        stem = extract_mission_stem(data)
        missions.append((f"{stem}_streaming", data))
    if not missions:
        raise ValueError(f"No missions found in {jsonl_path}")
    return missions


def build_output_path(output_dir: Path, input_file: Path, input_root: Path | None) -> Path:
    output_name = input_file.name
    if input_root and input_root.is_dir():
        relative_parent = input_file.relative_to(input_root).parent
        return output_dir / relative_parent / output_name
    return output_dir / output_name


def extract_mission_instruction_from_text(text: str) -> str | None:
    for pattern in MISSION_INSTRUCTION_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue

        instruction_text = match.group(1).strip()
        if instruction_text:
            return instruction_text

    return None


def extract_mission_instruction(data: Any) -> str | None:
    if not isinstance(data, list):
        raise ValueError("streaming.json root must be a JSON array")

    for item in data:
        if not isinstance(item, dict) or item.get("role") != "user":
            continue

        content_list = item.get("content")
        if not isinstance(content_list, list):
            continue

        for content in content_list:
            if not isinstance(content, dict) or content.get("type") != "text":
                continue

            text = content.get("text")
            if not isinstance(text, str):
                continue

            instruction_text = extract_mission_instruction_from_text(text)
            if instruction_text:
                return instruction_text

    return None


def load_instructions_map(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse instructions JSON at {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Instructions JSON root must be a JSON object: {path}")

    return dict(data)


def write_instructions_map(path: Path, mapping: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(mapping, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def generate_output(
    data: Any,
    mission_name: str,
    output_file: Path,
    explicit_env_id: str | None,
    fps: float,
    num_positions: int,
    gt_row: dict | None = None,
) -> GenerationResult:
    if not isinstance(data, list):
        raise ValueError(f"{mission_name} root must be a JSON array.")

    try:
        init = extract_init_state(data)
    except ValueError:
        if gt_row is None:
            raise
        init = fallback_init_state(gt_row, mission_name)
        print(f"Note: init_state copied from GT for {mission_name}")

    base_pos = init[0]
    base_rot = init[1]
    if len(base_pos) < 3 or len(base_rot) < 2:
        raise ValueError(f"{mission_name} has an incomplete init_state position/rotation.")

    base_yaw = base_rot[1]
    try:
        env_id = resolve_env_id(data, explicit_env_id)
    except ValueError:
        if explicit_env_id or gt_row is None or not gt_row.get("env_id"):
            raise
        env_id = gt_row["env_id"]
        print(f"Note: env_id copied from GT for {mission_name}")

    positions = build_positions(
        base_pos=base_pos,
        base_yaw=base_yaw,
        fps=fps,
        num_positions=num_positions,
    )

    output = {
        "positions": positions,
        "keyframes": [],
        "env_id": env_id,
    }

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return GenerationResult(
        mission_name=mission_name,
        env_id=env_id,
        instruction_text=extract_mission_instruction(data),
    )


def main() -> None:
    args = parse_args()

    input_path = Path(args.input_path)
    output_dir = Path(args.output_dir)

    if input_path.is_file() and input_path.suffix.lower() == ".jsonl":
        entries = [
            (mission_name, data, output_dir / f"{mission_name}.json")
            for mission_name, data in load_jsonl_missions(input_path)
        ]
    else:
        input_root = input_path if input_path.is_dir() else None
        input_files = resolve_input_files(
            input_path, excluded_dir=output_dir if input_root else None
        )
        entries = [
            (
                input_file.stem,
                json.loads(input_file.read_text(encoding="utf-8")),
                build_output_path(output_dir, input_file, input_root=input_root),
            )
            for input_file in input_files
        ]

    output_dir.mkdir(parents=True, exist_ok=True)
    gt_map = load_gt_map(Path(args.gt_jsonl)) if args.gt_jsonl else {}
    instructions_file_exists = INSTRUCTIONS_PATH.exists()
    instructions_map = load_instructions_map(INSTRUCTIONS_PATH)
    pending_instruction_updates: dict[str, str] = {}
    generated_count = 0
    parsed_instruction_count = 0
    overwritten_count = 0
    skipped_instruction_count = 0

    for mission_name, data, output_file in entries:
        gt_row = gt_map.get(gt_mission_stem(mission_name))
        result = generate_output(
            data=data,
            mission_name=mission_name,
            output_file=output_file,
            explicit_env_id=args.env_id,
            fps=args.fps,
            num_positions=args.num_positions,
            gt_row=gt_row,
        )
        generated_count += 1

        if result.instruction_text:
            parsed_instruction_count += 1

            existing_value = pending_instruction_updates.get(result.mission_name)
            if existing_value is None:
                existing_value = instructions_map.get(result.mission_name)

            if existing_value is not None and existing_value != result.instruction_text:
                overwritten_count += 1

            pending_instruction_updates[result.mission_name] = result.instruction_text
        else:
            skipped_instruction_count += 1
            print(f"Warning: no mission instruction parsed from {mission_name}")

        print(f"Generated {output_file}")
        print(f"Resolved env_id: {result.env_id}")

    if pending_instruction_updates:
        instructions_map.update(pending_instruction_updates)

    if pending_instruction_updates or not instructions_file_exists:
        write_instructions_map(INSTRUCTIONS_PATH, instructions_map)

    print(
        "Summary: "
        f"generated {generated_count} mission JSON files, "
        f"parsed {parsed_instruction_count} instructions, "
        f"overwrote {overwritten_count} existing keys, "
        f"skipped {skipped_instruction_count} files without instructions."
    )


if __name__ == "__main__":
    main()
