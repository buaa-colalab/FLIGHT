from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Iterable, Sequence


Point3D = tuple[float, float, float]
PREDICTION_SUFFIX = "_streaming.json"
DEFAULT_ETA = 300.0


@dataclass(frozen=True)
class TrajectoryData:
    path: Path
    raw_points: list[Point3D]
    points: list[Point3D]


@dataclass(frozen=True)
class SampleResult:
    sample_id: str
    pred_path: Path
    gt_path: Path
    pred_points_raw: int
    pred_points_used: int
    gt_points_raw: int
    gt_points_used: int
    dtw_distance: float
    ndtw: float

    def to_dict(self) -> dict[str, str | int | float]:
        return {
            "sample_id": self.sample_id,
            "pred_path": str(self.pred_path.resolve()),
            "gt_path": str(self.gt_path.resolve()),
            "pred_points_raw": self.pred_points_raw,
            "pred_points_used": self.pred_points_used,
            "gt_points_raw": self.gt_points_raw,
            "gt_points_used": self.gt_points_used,
            "dtw_distance": self.dtw_distance,
            "ndtw": self.ndtw,
        }


@dataclass(frozen=True)
class DatasetResult:
    sample_results: list[SampleResult]
    eta: float
    dedupe_consecutive: bool
    sample_count: int
    mean_ndtw: float
    median_ndtw: float
    min_ndtw: float
    max_ndtw: float

    def to_summary_dict(self) -> dict[str, float | int | bool]:
        return {
            "sample_count": self.sample_count,
            "eta": self.eta,
            "dedupe_consecutive": self.dedupe_consecutive,
            "mean_ndtw": self.mean_ndtw,
            "median_ndtw": self.median_ndtw,
            "min_ndtw": self.min_ndtw,
            "max_ndtw": self.max_ndtw,
        }


def collapse_consecutive_duplicates(points: Sequence[Point3D]) -> list[Point3D]:
    collapsed: list[Point3D] = []
    for point in points:
        if not collapsed or point != collapsed[-1]:
            collapsed.append(point)
    return collapsed


def load_trajectory(path: Path) -> list[Point3D]:
    try:
        raw_data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Missing trajectory file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Could not parse {path}: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Could not read trajectory file {path}: {exc}") from exc

    if isinstance(raw_data, dict) and "mission" in raw_data:
        # JSONL GT row: strip the leading 'mission' name field before scoring.
        raw_data = {key: value for key, value in raw_data.items() if key != "mission"}

    if not isinstance(raw_data, dict):
        raise ValueError(f"{path} must contain a JSON object.")

    positions = raw_data.get("positions")
    if not isinstance(positions, list):
        raise ValueError(f"{path} must contain a 'positions' list.")
    if not positions:
        raise ValueError(f"{path} contains an empty trajectory.")

    points: list[Point3D] = []
    for index, item in enumerate(positions):
        if not isinstance(item, dict):
            raise ValueError(f"{path} positions[{index}] must be a JSON object.")

        state = item.get("state")
        if not isinstance(state, list) or not state:
            raise ValueError(f"{path} positions[{index}] is missing state[0].")

        coords = state[0]
        if not isinstance(coords, list) or len(coords) < 3:
            raise ValueError(f"{path} positions[{index}] state[0] must contain at least x, y, z.")

        try:
            point = (float(coords[0]), float(coords[1]), float(coords[2]))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path} positions[{index}] has non-numeric coordinates.") from exc
        points.append(point)

    return points


def load_trajectory_data(path: Path, *, dedupe: bool = True) -> TrajectoryData:
    raw_points = load_trajectory(path)
    points = collapse_consecutive_duplicates(raw_points) if dedupe else list(raw_points)
    if not points:
        raise ValueError(f"{path} does not contain any usable trajectory points.")
    return TrajectoryData(path=path, raw_points=raw_points, points=points)


def euclidean_distance(point_a: Point3D, point_b: Point3D) -> float:
    return math.sqrt(sum((value_a - value_b) ** 2 for value_a, value_b in zip(point_a, point_b)))


def dtw_distance(reference: Sequence[Point3D], prediction: Sequence[Point3D]) -> float:
    if not reference:
        raise ValueError("Reference trajectory must not be empty.")
    if not prediction:
        raise ValueError("Prediction trajectory must not be empty.")

    prev_row = [math.inf] * (len(prediction) + 1)
    prev_row[0] = 0.0

    for ref_point in reference:
        current_row = [math.inf] * (len(prediction) + 1)
        for pred_index, pred_point in enumerate(prediction, start=1):
            cost = euclidean_distance(ref_point, pred_point)
            current_row[pred_index] = cost + min(
                prev_row[pred_index],
                current_row[pred_index - 1],
                prev_row[pred_index - 1],
            )
        prev_row = current_row

    return prev_row[-1]


def compute_ndtw_from_distance(distance: float, reference_length: int, eta: float) -> float:
    if reference_length <= 0:
        raise ValueError("Reference trajectory length must be positive.")
    if eta <= 0:
        raise ValueError("eta must be positive.")
    return math.exp(-distance / (eta * reference_length))


def compute_ndtw(reference: Sequence[Point3D], prediction: Sequence[Point3D], eta: float) -> float:
    return compute_ndtw_from_distance(dtw_distance(reference, prediction), len(reference), eta)


def sample_id_from_prediction_path(path: Path) -> str:
    if not path.name.endswith(PREDICTION_SUFFIX):
        raise ValueError(
            f"Prediction file {path.name} does not match the expected '*{PREDICTION_SUFFIX}' naming scheme."
        )
    return path.name[: -len(PREDICTION_SUFFIX)]


def collect_sample_pairs(pred_dir: Path, gt_dir: Path) -> list[tuple[str, Path, Path]]:
    if not pred_dir.is_dir():
        raise ValueError(f"Prediction directory does not exist: {pred_dir}")

    pred_files = sorted(pred_dir.glob(f"*{PREDICTION_SUFFIX}"))

    if not pred_files:
        raise ValueError(f"No prediction files matching '*{PREDICTION_SUFFIX}' were found in {pred_dir}.")

    pred_by_id: dict[str, Path] = {}
    for pred_path in pred_files:
        sample_id = sample_id_from_prediction_path(pred_path)
        if sample_id in pred_by_id:
            raise ValueError(f"Duplicate prediction sample id detected: {sample_id}")
        pred_by_id[sample_id] = pred_path

    if gt_dir.is_file() and gt_dir.suffix.lower() == ".jsonl":
        # GT JSONL mode: split one file into per-sample temp JSON files so the
        # rest of the pipeline (paths, per-sample reports) keeps working.
        import tempfile

        lines = [line for line in gt_dir.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            raise ValueError(f"No ground-truth rows were found in {gt_dir}.")

        gt_by_id: dict[str, Path] = {}
        temp_dir = Path(tempfile.mkdtemp(prefix="ndtw_gt_"))
        for line in lines:
            row = json.loads(line)
            mission = row.get("mission")
            if not mission:
                raise ValueError(f"A ground-truth row in {gt_dir} is missing the 'mission' field.")
            temp_path = temp_dir / f"{mission}.json"
            temp_path.write_text(json.dumps(row), encoding="utf-8")
            gt_by_id[mission] = temp_path
    else:
        if not gt_dir.is_dir():
            raise ValueError(f"Ground-truth directory does not exist: {gt_dir}")

        gt_files = sorted(gt_dir.glob("*.json"))
        if not gt_files:
            raise ValueError(f"No ground-truth JSON files were found in {gt_dir}.")

        gt_by_id = {gt_path.stem: gt_path for gt_path in gt_files}

    missing_gt = sorted(set(pred_by_id) - set(gt_by_id))
    missing_pred = sorted(set(gt_by_id) - set(pred_by_id))
    if missing_gt or missing_pred:
        details: list[str] = []
        if missing_gt:
            details.append(f"Missing ground truth for sample ids: {', '.join(missing_gt[:10])}")
        if missing_pred:
            details.append(f"Missing predictions for sample ids: {', '.join(missing_pred[:10])}")
        raise ValueError("Sample pairing failed. " + " ".join(details))

    return [(sample_id, pred_by_id[sample_id], gt_by_id[sample_id]) for sample_id in sorted(pred_by_id)]


def evaluate_dataset(pred_dir: Path, gt_dir: Path, *, eta: float = DEFAULT_ETA, dedupe: bool = True) -> DatasetResult:
    if eta <= 0:
        raise ValueError("eta must be positive.")

    sample_results: list[SampleResult] = []
    for sample_id, pred_path, gt_path in collect_sample_pairs(pred_dir, gt_dir):
        pred = load_trajectory_data(pred_path, dedupe=dedupe)
        gt = load_trajectory_data(gt_path, dedupe=dedupe)

        distance = dtw_distance(gt.points, pred.points)
        ndtw_score = compute_ndtw_from_distance(distance, len(gt.points), eta)
        sample_results.append(
            SampleResult(
                sample_id=sample_id,
                pred_path=pred_path,
                gt_path=gt_path,
                pred_points_raw=len(pred.raw_points),
                pred_points_used=len(pred.points),
                gt_points_raw=len(gt.raw_points),
                gt_points_used=len(gt.points),
                dtw_distance=distance,
                ndtw=ndtw_score,
            )
        )

    scores = [result.ndtw for result in sample_results]
    return DatasetResult(
        sample_results=sample_results,
        eta=eta,
        dedupe_consecutive=dedupe,
        sample_count=len(sample_results),
        mean_ndtw=sum(scores) / len(scores),
        median_ndtw=float(median(scores)),
        min_ndtw=min(scores),
        max_ndtw=max(scores),
    )


def write_summary_json(result: DatasetResult, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result.to_summary_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_per_sample_json(result: DatasetResult, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps([sample_result.to_dict() for sample_result in result.sample_results], indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )


def format_console_summary(
    result: DatasetResult,
    *,
    pred_dir: Path,
    gt_dir: Path,
    summary_path: Path,
    per_sample_path: Path,
) -> str:
    lines: Iterable[str] = (
        f"Prediction dir: {pred_dir.resolve()}",
        f"Ground truth dir: {gt_dir.resolve()}",
        f"Samples: {result.sample_count}",
        f"eta: {result.eta}",
        f"Dedupe consecutive: {result.dedupe_consecutive}",
        f"Mean nDTW: {result.mean_ndtw:.6f}",
        f"Median nDTW: {result.median_ndtw:.6f}",
        f"Min nDTW: {result.min_ndtw:.6f}",
        f"Max nDTW: {result.max_ndtw:.6f}",
        f"Summary JSON: {summary_path.resolve()}",
        f"Per-sample JSON: {per_sample_path.resolve()}",
    )
    return "\n".join(lines)

