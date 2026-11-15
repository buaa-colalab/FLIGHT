import argparse
import json
import os

import matplotlib
import matplotlib.cm as cm
import numpy as np
from matplotlib.ticker import MultipleLocator

from bootstrap_paths import resolve_batch_path

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MAX_HEADING_ARROWS = 24
HEADING_ARROW_LENGTH_RATIO = 0.05
Z_AXIS_MAJOR_TICK = 150


def load_trajectory_data(json_path: str) -> dict:
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_trajectory_data(data: dict) -> dict:
    positions = data.get("positions", [])

    world_positions = []
    pitch_angles = []
    yaw_angles = []
    roll_angles = []
    frames = []
    times = []

    for index, pos in enumerate(positions):
        state = pos.get("state", [])
        position = state[0] if len(state) > 0 else [0.0, 0.0, 0.0]
        rotation = state[1] if len(state) > 1 else [0.0, 0.0, 0.0]

        position = list(position) if isinstance(position, (list, tuple)) else [0.0, 0.0, 0.0]
        rotation = list(rotation) if isinstance(rotation, (list, tuple)) else [0.0, 0.0, 0.0]

        while len(position) < 3:
            position.append(0.0)
        while len(rotation) < 3:
            rotation.append(0.0)

        world_positions.append([float(position[0]), float(position[1]), float(position[2])])
        pitch_angles.append(float(rotation[0]))
        yaw_angles.append(float(rotation[1]))
        roll_angles.append(float(rotation[2]))
        frames.append(int(pos.get("frame", index)))
        times.append(float(pos.get("time", 0.0)))

    frames_array = np.array(frames, dtype=int)
    times_array = np.array(times, dtype=float)
    yaw_array = np.array(yaw_angles, dtype=float)

    if not world_positions:
        return {
            "forward": np.array([], dtype=float),
            "right": np.array([], dtype=float),
            "up": np.array([], dtype=float),
            "yaw": np.array([], dtype=float),
            "frames": frames_array,
            "times": times_array,
        }

    world_positions_array = np.array(world_positions, dtype=float)
    pitch_array = np.array(pitch_angles, dtype=float)
    roll_array = np.array(roll_angles, dtype=float)
    start_position = world_positions_array[0]
    start_rotation = euler_to_rotation_matrix(
        pitch_array[0],
        yaw_array[0],
        roll_array[0],
    )

    local_positions = np.zeros_like(world_positions_array, dtype=float)
    for idx, world_position in enumerate(world_positions_array):
        relative_world = world_position - start_position
        local_positions[idx] = start_rotation.T @ relative_world

    return {
        "forward": local_positions[:, 0],
        "right": local_positions[:, 1],
        "up": local_positions[:, 2],
        "yaw": normalize_yaw_array(yaw_array - yaw_array[0]),
        "frames": frames_array,
        "times": times_array,
    }


def euler_to_rotation_matrix(pitch: float, yaw: float, roll: float) -> np.ndarray:
    pitch_rad = np.deg2rad(pitch)
    yaw_rad = np.deg2rad(yaw)
    roll_rad = np.deg2rad(roll)

    cos_p, sin_p = np.cos(pitch_rad), np.sin(pitch_rad)
    cos_y, sin_y = np.cos(yaw_rad), np.sin(yaw_rad)
    cos_r, sin_r = np.cos(roll_rad), np.sin(roll_rad)

    r_z = np.array(
        [
            [cos_y, -sin_y, 0.0],
            [sin_y, cos_y, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    r_y = np.array(
        [
            [cos_p, 0.0, sin_p],
            [0.0, 1.0, 0.0],
            [-sin_p, 0.0, cos_p],
        ]
    )
    r_x = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cos_r, -sin_r],
            [0.0, sin_r, cos_r],
        ]
    )
    return r_z @ r_y @ r_x


def is_trajectory_empty(data_dict: dict) -> bool:
    return len(data_dict["forward"]) == 0


def compute_total_distance(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0

    distances = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2 + np.diff(z) ** 2)
    return float(np.sum(distances))


def format_range(label: str, values: np.ndarray) -> str:
    if len(values) == 0:
        return f"  {label}: []"
    return f"  {label}: [{values.min():.2f}, {values.max():.2f}], Range: {values.max() - values.min():.2f}"


def normalize_yaw_diff(diff: float) -> float:
    while diff > 360:
        diff -= 360
    while diff < -360:
        diff += 360

    if diff > 180:
        diff -= 360
    elif diff < -180:
        diff += 360

    return diff


def normalize_yaw_array(yaw_angles: np.ndarray) -> np.ndarray:
    return np.array([normalize_yaw_diff(y) for y in yaw_angles])


def get_heading_arrow_indices(num_points: int, max_arrows: int = MAX_HEADING_ARROWS) -> np.ndarray:
    if num_points <= 0:
        return np.array([], dtype=int)
    if num_points <= max_arrows:
        return np.arange(num_points, dtype=int)

    stride = max(1, int(np.ceil(num_points / max_arrows)))
    indices = np.arange(0, num_points, stride, dtype=int)
    if indices[-1] != num_points - 1:
        indices = np.append(indices, num_points - 1)
    return indices


def get_heading_arrow_length(
    horizontal_limits: tuple[float, float],
    vertical_limits: tuple[float, float],
) -> float:
    horizontal_span = max(1e-6, float(horizontal_limits[1] - horizontal_limits[0]))
    vertical_span = max(1e-6, float(vertical_limits[1] - vertical_limits[0]))
    view_diagonal = float(np.hypot(horizontal_span, vertical_span))
    return max(1.0, view_diagonal * HEADING_ARROW_LENGTH_RATIO)


def compute_axis_limits(values: np.ndarray, include_zero: bool = True) -> tuple[float, float]:
    if len(values) == 0:
        return -1.0, 1.0

    lower = float(np.min(values))
    upper = float(np.max(values))

    if include_zero:
        lower = min(lower, 0.0)
        upper = max(upper, 0.0)

    span = upper - lower
    if span <= 0:
        span = 1.0

    padding = max(1.0, span * 0.1)
    return lower - padding, upper + padding


def draw_heading_arrows_2d(
    ax,
    right: np.ndarray,
    forward: np.ndarray,
    yaw_angles: np.ndarray,
    colors: np.ndarray,
    right_limits: tuple[float, float],
    forward_limits: tuple[float, float],
):
    arrow_indices = get_heading_arrow_indices(len(right))
    if len(arrow_indices) == 0:
        return

    arrow_length = get_heading_arrow_length(right_limits, forward_limits)
    yaw_rad = np.deg2rad(yaw_angles[arrow_indices])
    right_component = arrow_length * np.sin(yaw_rad)
    forward_component = arrow_length * np.cos(yaw_rad)

    ax.quiver(
        right[arrow_indices],
        forward[arrow_indices],
        right_component,
        forward_component,
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.004,
        color=colors[arrow_indices],
        alpha=0.9,
        zorder=6,
    )


def draw_heading_arrows_3d(
    ax,
    right: np.ndarray,
    forward: np.ndarray,
    up: np.ndarray,
    yaw_angles: np.ndarray,
    colors: np.ndarray,
    right_limits: tuple[float, float],
    forward_limits: tuple[float, float],
):
    arrow_indices = get_heading_arrow_indices(len(right))
    if len(arrow_indices) == 0:
        return

    arrow_length = get_heading_arrow_length(right_limits, forward_limits)
    yaw_rad = np.deg2rad(yaw_angles[arrow_indices])
    right_component = arrow_length * np.sin(yaw_rad)
    forward_component = arrow_length * np.cos(yaw_rad)
    up_component = np.zeros_like(right_component)

    ax.quiver(
        right[arrow_indices],
        forward[arrow_indices],
        up[arrow_indices],
        right_component,
        forward_component,
        up_component,
        length=1.0,
        normalize=False,
        arrow_length_ratio=0.25,
        colors=colors[arrow_indices],
        linewidths=1.2,
        alpha=0.75,
    )


def print_statistics(data_dict: dict):
    right = data_dict["right"]
    forward = data_dict["forward"]
    up = data_dict["up"]
    yaw = data_dict["yaw"]

    print("=" * 50)
    print("Trajectory Statistics")
    print("=" * 50)
    print(f"Frames: {len(forward)}")

    if is_trajectory_empty(data_dict):
        print("No trajectory points found.")
        print("=" * 50)
        return

    print("\nLocal Position Range:")
    print(format_range("Right", right))
    print(format_range("Forward", forward))
    print(format_range("Up", up))

    print("\nLocal Heading Yaw:")
    print(f"  Range: [{yaw.min():.2f} deg, {yaw.max():.2f} deg]")
    print(f"  Total Rotation: {yaw[-1] - yaw[0]:.2f} deg")

    total_distance = compute_total_distance(forward, right, up)
    print(f"\nTotal Travel Distance: {total_distance:.2f} Unreal Units")
    print("=" * 50)


def visualize_trajectory(
    data_dict: dict,
    save_path: str = None,
):
    if is_trajectory_empty(data_dict):
        raise ValueError("Trajectory JSON does not contain any positions.")

    right = data_dict["right"]
    forward = data_dict["forward"]
    up = data_dict["up"]
    plot_yaw = data_dict["yaw"]
    frames = data_dict["frames"]

    range_right = np.ptp(right) if np.ptp(right) > 0 else 1.0
    range_forward = np.ptp(forward) if np.ptp(forward) > 0 else 1.0
    range_up = np.ptp(up) if np.ptp(up) > 0 else 1.0

    z_compress_factor = 0.8
    right_limits = compute_axis_limits(right)
    aspect = (range_right, range_forward, range_up * z_compress_factor)
    forward_limits = compute_axis_limits(forward)
    up_limits = compute_axis_limits(up)

    fig = plt.figure(figsize=(18, 14))
    colors = cm.viridis(np.linspace(0, 1, len(right)))

    def plot_3d_on_ax(ax, title, elev=None, azim=None, projection="persp", show_legend=True):
        ax.set_proj_type(projection)

        for i in range(len(right) - 1):
            ax.plot(
                right[i : i + 2],
                forward[i : i + 2],
                up[i : i + 2],
                color=colors[i],
                linewidth=2,
            )

        ax.scatter(right[0], forward[0], up[0], color="green", s=100, marker="o", label="Start")
        ax.scatter(right[-1], forward[-1], up[-1], color="red", s=100, marker="s", label="End")
        draw_heading_arrows_3d(
            ax,
            right,
            forward,
            up,
            plot_yaw,
            colors,
            right_limits,
            forward_limits,
        )

        ax.set_xlabel("Right Axis")
        ax.set_ylabel("Forward Axis")
        ax.set_zlabel("Up Axis")
        ax.zaxis.set_major_locator(MultipleLocator(Z_AXIS_MAJOR_TICK))
        ax.set_title(title)
        ax.set_box_aspect(aspect)
        ax.set_xlim(*right_limits)
        ax.set_ylim(*forward_limits)
        ax.set_zlim(*up_limits)
        ax.tick_params(axis="both", labelsize=8)
        ax.tick_params(axis="z", labelsize=8)

        if elev is not None or azim is not None:
            ax.view_init(elev=elev, azim=azim)
        if show_legend:
            ax.legend()

    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    plot_3d_on_ax(ax1, "3D View 1 (Right-Forward-Up Isometric)", elev=24, azim=-48, projection="persp")

    ax2 = fig.add_subplot(2, 2, 2)
    scatter = ax2.scatter(right, forward, c=frames, cmap="viridis", s=30, alpha=0.7)
    ax2.plot(right, forward, "b-", alpha=0.3, linewidth=1)
    ax2.scatter(right[0], forward[0], color="green", s=150, marker="o", label="Start", zorder=5)
    ax2.scatter(right[-1], forward[-1], color="red", s=150, marker="s", label="End", zorder=5)
    draw_heading_arrows_2d(
        ax2,
        right,
        forward,
        plot_yaw,
        colors,
        right_limits,
        forward_limits,
    )
    ax2.set_xlabel("Right Axis")
    ax2.set_ylabel("Forward Axis")
    ax2.set_title("Top View (Right-Forward Plane)")
    ax2.legend()
    ax2.set_aspect("equal", adjustable="box")
    plt.colorbar(scatter, ax=ax2, label="Frame")

    ax3 = fig.add_subplot(2, 2, 3, projection="3d")
    plot_3d_on_ax(
        ax3,
        "3D View 2 (Forward-Up Oblique)",
        elev=18,
        azim=14,
        projection="persp",
        show_legend=False,
    )

    ax4 = fig.add_subplot(2, 2, 4, projection="3d")
    plot_3d_on_ax(
        ax4,
        "3D View 3 (Right-Up Oblique)",
        elev=18,
        azim=-76,
        projection="persp",
        show_legend=False,
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved plot to: {save_path}")

    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize UAV trajectory from JSON files.")
    parser.add_argument(
        "--target_dir",
        type=str,
        default=resolve_batch_path(os.path.join("jsons", "default_run")),
        help="Directory containing JSON files to visualize",
    )
    args = parser.parse_args()

    target_dir = resolve_batch_path(args.target_dir)

    if os.path.exists(target_dir):
        json_files = [f for f in os.listdir(target_dir) if f.endswith(".json")]

        if not json_files:
            print(f"No JSON files found in {target_dir}")
        else:
            print(f"Found {len(json_files)} JSON files. Preparing visualization...")

            base_output_dir = os.path.join(target_dir, "trajectory_plots")
            if not os.path.exists(base_output_dir):
                os.makedirs(base_output_dir)

            existing_batches = [
                d
                for d in os.listdir(base_output_dir)
                if os.path.isdir(os.path.join(base_output_dir, d)) and d.startswith("batch_")
            ]
            indices = []
            for directory_name in existing_batches:
                try:
                    indices.append(int(directory_name.split("_")[1]))
                except ValueError:
                    pass

            next_index = max(indices) + 1 if indices else 0
            current_output_dir = os.path.join(base_output_dir, f"batch_{next_index}")
            os.makedirs(current_output_dir)

            print(f"Created output directory: {current_output_dir}")
            print("Coordinate mode: local frame")

            for json_file in json_files:
                json_path = os.path.join(target_dir, json_file)
                save_path = os.path.join(current_output_dir, os.path.splitext(json_file)[0] + ".png")

                print(f"\n{'=' * 20} Processing: {json_file} {'=' * 20}")

                try:
                    data = load_trajectory_data(json_path)
                    trajectory_data = extract_trajectory_data(data)
                    print_statistics(trajectory_data)
                    visualize_trajectory(trajectory_data, save_path=save_path)
                except Exception as exc:
                    print(f"Failed to process {json_file}: {exc}")
    else:
        print(f"Error: directory does not exist: {target_dir}")
