"""
VLN Evaluation Script
Computes SR, OSR, SPL, NE metrics by comparing predicted trajectories with GT trajectories.

Coordinate system: UE4/5 (cm units by default, converted to meters internally)
GT  path format : {positions: [{state: [[x,y,z],[r,p,y]], ...}, ...], env_id: ...}
Pred path format: same structure, filename ends with '_streaming.json'

Usage:
    python evaluate_vln.py
    python evaluate_vln.py --gt_dir /path/to/gt --pred_dir /path/to/pred --threshold 5.0
    python evaluate_vln.py --no_unit_convert   # if coords are already in metres
    python evaluate_vln.py --plot_dir D:/plots  # override path-figure output folder
    python evaluate_vln.py --no_plots           # skip trajectory figures
"""

import os
import re
import json
import math
import hashlib
import argparse
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────────────────────────────────────
# Geometry helpers
# ─────────────────────────────────────────────────────────────────────────────

def euclidean_dist(p1, p2):
    """3-D Euclidean distance between two [x, y, z] points."""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))


def path_length(positions):
    """Total length of a trajectory (list of [x,y,z] points)."""
    total = 0.0
    for i in range(1, len(positions)):
        total += euclidean_dist(positions[i], positions[i - 1])
    return total


def wrap_angle_deg(angle):
    """Wrap an angle in degrees to [-180, 180)."""
    return ((angle + 180.0) % 360.0) - 180.0


def angular_error_deg(a, b):
    """Smallest absolute angular difference in degrees."""
    return abs(wrap_angle_deg(a - b))


def unwrap_angle_series_deg(angles):
    """Unwrap a degree series so the plotted curve stays continuous."""
    if not angles:
        return []

    wrapped = [math.radians(wrap_angle_deg(float(angle))) for angle in angles]
    unwrapped = [wrapped[0]]
    for angle in wrapped[1:]:
        prev = unwrapped[-1]
        while angle - prev <= -math.pi:
            angle += 2.0 * math.pi
        while angle - prev > math.pi:
            angle -= 2.0 * math.pi
        unwrapped.append(angle)
    return [math.degrees(angle) for angle in unwrapped]


def infer_yaw_index(raw_positions):
    """
    Infer which orientation component stores yaw for the current trajectory.

    The current AirVLN data usually stores heading in state[1][0], even though
    older comments describe the layout differently. Prefer the component that
    best matches XY motion direction, then fall back to the one with the
    largest angular span, and finally default to index 0.
    """
    xy_points = []
    angle_rows = []

    for entry in raw_positions:
        state = entry.get("state", [])
        if len(state) < 2 or len(state[0]) < 2 or len(state[1]) < 3:
            continue
        try:
            xy_points.append((float(state[0][0]), float(state[0][1])))
            angle_rows.append([float(state[1][0]), float(state[1][1]), float(state[1][2])])
        except (TypeError, ValueError):
            continue

    if not angle_rows:
        return None

    error_buckets = {0: [], 1: [], 2: []}
    for i in range(1, len(angle_rows)):
        dx = xy_points[i][0] - xy_points[i - 1][0]
        dy = xy_points[i][1] - xy_points[i - 1][1]
        if abs(dx) < 1e-8 and abs(dy) < 1e-8:
            continue

        heading_deg = math.degrees(math.atan2(dy, dx))
        for idx in range(3):
            error_buckets[idx].append(angular_error_deg(angle_rows[i][idx], heading_deg))

    mean_errors = {
        idx: sum(errors) / len(errors)
        for idx, errors in error_buckets.items()
        if errors
    }
    if mean_errors:
        best_idx = min(mean_errors, key=mean_errors.get)
        if mean_errors[best_idx] <= 60.0:
            return best_idx

    spans = {}
    for idx in range(3):
        series = unwrap_angle_series_deg([row[idx] for row in angle_rows])
        spans[idx] = (max(series) - min(series)) if series else -1.0

    best_span_idx = max(spans, key=spans.get)
    if spans[best_span_idx] > 1e-3:
        return best_span_idx

    return 0


def prepare_angle_series_for_plot(angle_values):
    """Return finite step indices and an unwrapped degree series for plotting."""
    indexed = []
    for idx, value in enumerate(angle_values):
        try:
            angle = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(angle):
            indexed.append((idx, angle))

    if not indexed:
        return [], []

    steps = [idx for idx, _ in indexed]
    values = [angle for _, angle in indexed]
    return steps, unwrap_angle_series_deg(values)


# ─────────────────────────────────────────────────────────────────────────────
# Path comparison figures
# ─────────────────────────────────────────────────────────────────────────────

def _safe_plot_filename_stem(episode_key, max_len=100):
    """Episode id may contain path/host characters; make a Windows-safe short stem."""
    stem = re.sub(r'[<>:"/\\|?*]', "_", episode_key).strip()
    stem = stem.replace(" ", "_")
    if not stem:
        stem = "episode"
    if len(stem) > max_len:
        h = hashlib.md5(episode_key.encode("utf-8")).hexdigest()[:8]
        stem = f"{stem[: max_len - 9]}_{h}"
    return stem


def save_episode_path_figure(
    gt_xyz,
    pred_xyz,
    gt_yaw_deg,
    pred_yaw_deg,
    out_png_path,
    episode,
    env_id,
    metrics,
    threshold,
):
    """
    Save GT vs prediction path comparison: XY top view, XZ profile, and yaw profile.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.8))

    # --- XY ---
    ax0 = axes[0]
    if gt_xyz:
        gx, gy = [p[0] for p in gt_xyz], [p[1] for p in gt_xyz]
        ax0.plot(gx, gy, color="#2ca02c", linewidth=2.0, label="GT", alpha=0.9)
        ax0.scatter(gx[0], gy[0], c="#1f77b4", s=45, zorder=5, label="start")
        ax0.scatter(gx[-1], gy[-1], c="gold", s=140, zorder=5, marker="*", edgecolors="k", linewidths=0.5, label="GT goal")
    if pred_xyz:
        px, py = [p[0] for p in pred_xyz], [p[1] for p in pred_xyz]
        ax0.plot(px, py, color="#1f77b4", linewidth=1.4, label="Pred", alpha=0.85)
        ax0.scatter(px[-1], py[-1], c="#d62728", s=75, zorder=5, marker="X", linewidths=1.0, label="pred end")
    if gt_xyz:
        g = gt_xyz[-1]
        circ = plt.Circle((g[0], g[1]), threshold, fill=False, color="#ff7f0e", linestyle="--", linewidth=1.0, label=f"success {threshold:g} m")
        ax0.add_patch(circ)
    ax0.set_xlabel("X (m)")
    ax0.set_ylabel("Y (m)")
    ax0.set_title("Top view (XY)")
    ax0.grid(True, alpha=0.35)
    ax0.legend(loc="best", fontsize=7)
    ax0.set_aspect("equal", adjustable="datalim")

    # --- XZ ---
    ax1 = axes[1]
    if gt_xyz:
        gx, gz = [p[0] for p in gt_xyz], [p[2] for p in gt_xyz]
        ax1.plot(gx, gz, color="#2ca02c", linewidth=2.0, label="GT", alpha=0.9)
        ax1.scatter(gx[0], gz[0], c="#1f77b4", s=45, zorder=5)
        ax1.scatter(gx[-1], gz[-1], c="gold", s=140, zorder=5, marker="*", edgecolors="k", linewidths=0.5)
    if pred_xyz:
        px, pz = [p[0] for p in pred_xyz], [p[2] for p in pred_xyz]
        ax1.plot(px, pz, color="#1f77b4", linewidth=1.4, label="Pred", alpha=0.85)
        ax1.scatter(px[-1], pz[-1], c="#d62728", s=75, zorder=5, marker="X", linewidths=1.0)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Z (m)")
    ax1.set_title("Side profile (XZ)")
    ax1.grid(True, alpha=0.35)
    ax1.legend(loc="best", fontsize=7)

    # --- Yaw ---
    ax2 = axes[2]
    gt_steps, gt_yaw_plot = prepare_angle_series_for_plot(gt_yaw_deg)
    pred_steps, pred_yaw_plot = prepare_angle_series_for_plot(pred_yaw_deg)

    if gt_steps:
        ax2.plot(gt_steps, gt_yaw_plot, color="#2ca02c", linewidth=2.0, label="GT yaw", alpha=0.9)
        ax2.scatter(gt_steps[0], gt_yaw_plot[0], c="#1f77b4", s=45, zorder=5, label="start yaw")
        ax2.scatter(
            gt_steps[-1],
            gt_yaw_plot[-1],
            c="gold",
            s=140,
            zorder=5,
            marker="*",
            edgecolors="k",
            linewidths=0.5,
            label="GT final yaw",
        )
    if pred_steps:
        ax2.plot(pred_steps, pred_yaw_plot, color="#1f77b4", linewidth=1.4, label="Pred yaw", alpha=0.85)
        ax2.scatter(
            pred_steps[-1],
            pred_yaw_plot[-1],
            c="#d62728",
            s=75,
            zorder=5,
            marker="X",
            linewidths=1.0,
            label="pred final yaw",
        )
    if not gt_steps and not pred_steps:
        ax2.text(0.5, 0.5, "No yaw data", ha="center", va="center", transform=ax2.transAxes, fontsize=9)
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Yaw (deg)")
    ax2.set_title("Yaw profile")
    ax2.grid(True, alpha=0.35)
    if gt_steps or pred_steps:
        ax2.legend(loc="best", fontsize=7)

    ne_s = f"{metrics['NE']:.3f}" if math.isfinite(metrics["NE"]) else "inf"
    title = (
        f"{episode}\n"
        f"env={env_id}   NE={ne_s} m   SR={int(metrics['SR'])}   "
        f"OSR={int(metrics['OSR'])}   SPL={metrics['SPL']:.3f}"
    )
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def extract_xyz(data, unit_scale=0.01):
    """
    Extract positions plus a yaw series from an already-loaded trajectory JSON.
    unit_scale: multiply raw coords by this factor (default 0.01 converts cm→m).
    """
    raw_positions = data.get("positions", [])
    yaw_index = infer_yaw_index(raw_positions)
    xyz_list = []
    yaw_list = []
    for entry in raw_positions:
        state = entry.get("state", [])
        if state and len(state[0]) >= 3:
            x, y, z = state[0][0], state[0][1], state[0][2]
            xyz_list.append([x * unit_scale, y * unit_scale, z * unit_scale])
            yaw = float("nan")
            if yaw_index is not None and len(state) > 1 and len(state[1]) > yaw_index:
                try:
                    yaw = float(state[1][yaw_index])
                except (TypeError, ValueError):
                    yaw = float("nan")
            yaw_list.append(yaw)
    return xyz_list, yaw_list, data.get("env_id", "unknown")


def load_xyz_list(filepath, unit_scale=0.01):
    """Load a trajectory JSON file and return positions plus a yaw series."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return extract_xyz(data, unit_scale)


def load_gt_entries(gt_path):
    """
    Load GT trajectories into {episode_key: data} pairs.

    gt_path may be a directory of GT JSON files (one trajectory per file) or a
    JSONL file where each line starts with a 'mission' name field followed by
    the trajectory content.
    """
    if os.path.isfile(gt_path) and gt_path.lower().endswith(".jsonl"):
        entries = {}
        with open(gt_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                mission = row.get("mission")
                if not mission:
                    raise ValueError(
                        f"{gt_path} line {line_no} is missing the 'mission' field"
                    )
                entries[mission] = {key: value for key, value in row.items() if key != "mission"}
        if not entries:
            raise ValueError(f"No GT missions found in {gt_path}")
        return entries

    entries = {}
    for f in os.listdir(gt_path):
        if f.endswith(".json") and not f.endswith("_streaming.json"):
            with open(os.path.join(gt_path, f), "r", encoding="utf-8") as fh:
                entries[f.replace(".json", "")] = json.load(fh)
    return entries


# ─────────────────────────────────────────────────────────────────────────────
# Per-episode metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_episode_metrics(gt_xyz, pred_xyz, threshold):
    """
    Returns a dict with NE, SR, OSR, SPL for one episode.

    Args:
        gt_xyz   : list of [x,y,z] – ground-truth trajectory
        pred_xyz : list of [x,y,z] – predicted trajectory
        threshold: success distance threshold (same unit as coords, default metres)
    """
    if not gt_xyz or not pred_xyz:
        return {"NE": float("inf"), "SR": 0.0, "OSR": 0.0, "SPL": 0.0,
                "gt_len": 0.0, "pred_len": 0.0}

    goal = gt_xyz[-1]          # GT goal = last GT waypoint
    pred_end = pred_xyz[-1]    # Agent's final position

    # Navigation Error
    ne = euclidean_dist(pred_end, goal)

    # Success Rate
    sr = 1.0 if ne <= threshold else 0.0

    # Oracle Success Rate – does the agent ever get close enough to the goal?
    min_dist_to_goal = min(euclidean_dist(p, goal) for p in pred_xyz)
    osr = 1.0 if min_dist_to_goal <= threshold else 0.0

    # Path lengths
    gt_len = path_length(gt_xyz)
    pred_len = path_length(pred_xyz)

    # SPL
    if sr > 0:
        spl = gt_len / max(pred_len, gt_len)
    else:
        spl = 0.0

    return {"NE": ne, "SR": sr, "OSR": osr, "SPL": spl,
            "gt_len": gt_len, "pred_len": pred_len}


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation loop
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(gt_dir, pred_dir, threshold, unit_scale, plot_dir=None, save_plots=True):
    if save_plots:
        plot_dir = plot_dir or os.path.join(pred_dir, "path_compare_plots")
        os.makedirs(plot_dir, exist_ok=True)
    else:
        plot_dir = None

    gt_entries = load_gt_entries(gt_dir)
    pred_files = {
        f.replace("_streaming.json", ""): os.path.join(pred_dir, f)
        for f in os.listdir(pred_dir) if f.endswith("_streaming.json")
    }

    common_keys = sorted(set(gt_entries) & set(pred_files))
    only_gt = set(gt_entries) - set(pred_files)
    only_pred = set(pred_files) - set(gt_entries)

    if only_gt:
        print(f"[WARN] {len(only_gt)} GT file(s) have no matching prediction – skipped.")
    if only_pred:
        print(f"[WARN] {len(only_pred)} prediction file(s) have no matching GT – skipped.")

    print(f"Evaluating {len(common_keys)} episodes  |  threshold = {threshold} m")
    if save_plots and plot_dir:
        print(f"Path figures → {plot_dir}\n")
    else:
        print()

    all_metrics = []
    per_env = defaultdict(list)
    failed = []

    for key in common_keys:
        try:
            gt_xyz, gt_yaw_deg, env_id = extract_xyz(gt_entries[key], unit_scale)
            pred_xyz, pred_yaw_deg, _ = load_xyz_list(pred_files[key], unit_scale)
            metrics = compute_episode_metrics(gt_xyz, pred_xyz, threshold)
            metrics["episode"] = key
            metrics["env_id"] = env_id
            all_metrics.append(metrics)
            per_env[env_id].append(metrics)
            if save_plots and plot_dir:
                png_path = os.path.join(plot_dir, f"{_safe_plot_filename_stem(key)}.png")
                try:
                    save_episode_path_figure(
                        gt_xyz,
                        pred_xyz,
                        gt_yaw_deg,
                        pred_yaw_deg,
                        png_path,
                        key,
                        env_id,
                        metrics,
                        threshold,
                    )
                except Exception as pe:
                    print(f"[WARN] plot failed for {key}: {pe}")
        except Exception as e:
            print(f"[ERROR] {key}: {e}")
            failed.append(key)

    if not all_metrics:
        print("No valid episodes found.")
        return

    # ── Aggregate ──────────────────────────────────────────────────────────
    def aggregate(mlist):
        n = len(mlist)
        ne_vals  = [m["NE"]  for m in mlist if math.isfinite(m["NE"])]
        sr_vals  = [m["SR"]  for m in mlist]
        osr_vals = [m["OSR"] for m in mlist]
        spl_vals = [m["SPL"] for m in mlist]
        return {
            "n":   n,
            "NE":  sum(ne_vals)  / len(ne_vals)  if ne_vals  else float("inf"),
            "SR":  sum(sr_vals)  / n,
            "OSR": sum(osr_vals) / n,
            "SPL": sum(spl_vals) / n,
        }

    overall = aggregate(all_metrics)

    # ── Print results ──────────────────────────────────────────────────────
    print("=" * 60)
    print("OVERALL RESULTS")
    print("=" * 60)
    print(f"  Episodes : {overall['n']}  (failed: {len(failed)})")
    print(f"  NE  (↓)  : {overall['NE']:.4f} m")
    print(f"  SR  (↑)  : {overall['SR'] * 100:.2f} %")
    print(f"  OSR (↑)  : {overall['OSR'] * 100:.2f} %")
    print(f"  SPL (↑)  : {overall['SPL'] * 100:.2f} %")

    if len(per_env) > 1:
        print("\n" + "=" * 60)
        print("PER-ENVIRONMENT RESULTS")
        print("=" * 60)
        for env_id, mlist in sorted(per_env.items()):
            agg = aggregate(mlist)
            print(f"\n  [{env_id}]  n={agg['n']}")
            print(f"    NE={agg['NE']:.4f}m  SR={agg['SR']*100:.2f}%  "
                  f"OSR={agg['OSR']*100:.2f}%  SPL={agg['SPL']*100:.2f}%")

    # ── Per-episode detail ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("PER-EPISODE DETAIL")
    print("=" * 60)
    header = f"{'Episode':<40} {'NE(m)':>8} {'SR':>5} {'OSR':>5} {'SPL':>6} {'GT_len':>8} {'Pred_len':>9}"
    print(header)
    print("-" * len(header))
    for m in all_metrics:
        print(
            f"{m['episode']:<40} "
            f"{m['NE']:>8.3f} "
            f"{int(m['SR']):>5} "
            f"{int(m['OSR']):>5} "
            f"{m['SPL']:>6.3f} "
            f"{m['gt_len']:>8.2f} "
            f"{m['pred_len']:>9.2f}"
        )

    # ── Save JSON summary ─────────────────────────────────────────────────
    out_path = os.path.join(pred_dir, "eval_results.json")
    summary = {
        "overall": overall,
        "threshold_m": threshold,
        "path_plot_dir": plot_dir if save_plots else None,
        "per_env": {k: aggregate(v) for k, v in per_env.items()},
        "episodes": all_metrics,
        "failed": failed,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RUN_DIR = os.path.join(SCRIPT_DIR, "results", "new_full_data_filter")


def parse_args():
    parser = argparse.ArgumentParser(description="VLN Evaluation: SR, OSR, SPL, NE")
    parser.add_argument(
        "--gt_dir",
        default=os.path.join(SCRIPT_DIR, "..", "..", "jsonl", "eval_gt_vln.jsonl"),
        help="Directory of GT trajectory JSON files, or a JSONL file whose lines start with a 'mission' field",
    )
    parser.add_argument(
        "--pred_dir",
        default=os.path.join(DEFAULT_RUN_DIR, "evaluation", "predictions"),
        help="Directory containing predicted trajectory JSON files (*_streaming.json)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=10.0,
        help="Success distance threshold in metres (default: 5.0)",
    )
    parser.add_argument(
        "--no_unit_convert",
        action="store_true",
        help="Disable cm→m conversion (use when coords are already in metres)",
    )
    parser.add_argument(
        "--plot_dir",
        default=os.path.join(DEFAULT_RUN_DIR, "evaluation", "plots"),
        help="Folder for per-episode GT vs pred path PNGs (default: <pred_dir>/path_compare_plots)",
    )
    parser.add_argument(
        "--no_plots",
        action="store_true",
        help="Do not render trajectory comparison figures",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    unit_scale = 1.0 if args.no_unit_convert else 0.01
    evaluate(
        gt_dir=args.gt_dir,
        pred_dir=args.pred_dir,
        threshold=args.threshold,
        unit_scale=unit_scale,
        plot_dir=args.plot_dir,
        save_plots=not args.no_plots,
    )
