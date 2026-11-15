
import cv2
import os
import glob
import re
import shutil
import argparse

from bootstrap_paths import resolve_batch_path


def sort_key_chunk(folder_name):
    """Extract chunk index from folder name, e.g. chunk_0000_0.0s-2.0s."""
    match = re.search(r'chunk_(\d+)_', folder_name)
    if match:
        return int(match.group(1))
    return -1


def sort_key_frame(file_name):
    """Extract frame index from frame filename, e.g. frame_0000.png."""
    match = re.search(r'frame_(\d+)', file_name)
    if match:
        return int(match.group(1))
    return -1


def compose_video(source_dir, output_file, fps=4):
    """
    Compose all chunk frames in one task folder into a video.
    
    Args:
        source_dir: Task folder path (e.g. .../checkpoint-21000/land)
        output_file: Output video path
        fps: Frame rate
    """
    # Find all chunk directories
    chunk_pattern = os.path.join(source_dir, "chunk_*")
    chunk_dirs = glob.glob(chunk_pattern)
    
    # Sort chunks to ensure correct order
    chunk_dirs.sort(key=lambda x: sort_key_chunk(os.path.basename(x)))
    
    if not chunk_dirs:
        print(f"  [SKIP] No chunk directories found in {source_dir}")
        return False

    # Collect all image paths in order
    image_paths = []
    for chunk_dir in chunk_dirs:
        if not os.path.isdir(chunk_dir):
            continue
            
        frame_pattern = os.path.join(chunk_dir, "*.png")
        frames = glob.glob(frame_pattern)
        # Sort frames within the chunk
        frames.sort(key=lambda x: sort_key_frame(os.path.basename(x)))
        image_paths.extend(frames)

    if not image_paths:
        print(f"  [SKIP] No images found in {source_dir}")
        return False

    # Read the first image to get dimensions
    first_image = cv2.imread(image_paths[0])
    if first_image is None:
        print(f"  [ERROR] Failed to read first image: {image_paths[0]}")
        return False
    
    height, width, layers = first_image.shape
    size = (width, height)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Initialize VideoWriter
    out = cv2.VideoWriter(output_file, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    
    count = 0
    for img_path in image_paths:
        img = cv2.imread(img_path)
        if img is None:
            print(f"  [WARN] Could not read image {img_path}, skipping.")
            continue
        out.write(img)
        count += 1

    out.release()
    print(f"  [OK] {count} frames ({len(chunk_dirs)} chunks) -> {output_file}")
    return True


def batch_compose(source_dir, output_dir=None, fps=4, clean=False):
    """
    Batch compose videos for all task folders under one checkpoint source dir.
    
    Args:
        source_dir: Checkpoint test dir (e.g. .../tests/checkpoint-21000)
        output_dir: Video output dir, default auto-infers to videos/<run_name>
        fps: Frame rate
        clean: Delete source image folders after successful composition
    """
    source_dir = resolve_batch_path(source_dir)
    if output_dir is not None:
        output_dir = resolve_batch_path(output_dir)

    if not os.path.isdir(source_dir):
        print(f"[ERROR] Source directory does not exist: {source_dir}")
        return
    
    # Auto-detect output directory if not specified
    if output_dir is None:
        # source_dir: .../tests/checkpoint-21000
        # output_dir: .../videos/checkpoint-21000
        parent = os.path.dirname(os.path.dirname(source_dir))  # .../gym-unrealcv-for-dj
        checkpoint_name = os.path.basename(source_dir)          # checkpoint-21000
        output_dir = os.path.join(parent, "videos", checkpoint_name)
    
    # Find all task subdirectories (those containing chunk_* subdirs)
    task_dirs = []
    for item in sorted(os.listdir(source_dir)):
        item_path = os.path.join(source_dir, item)
        if os.path.isdir(item_path):
            # Check if it contains chunk directories
            chunks = glob.glob(os.path.join(item_path, "chunk_*"))
            if chunks:
                task_dirs.append((item, item_path))
    
    if not task_dirs:
        print(f"[ERROR] No task directories with chunks found in {source_dir}")
        return
    
    print(f"{'='*60}")
    print(f"Batch Video Composition")
    print(f"{'='*60}")
    print(f"Source:  {source_dir}")
    print(f"Output:  {output_dir}")
    print(f"FPS:     {fps}")
    print(f"Tasks:   {len(task_dirs)} -> {[t[0] for t in task_dirs]}")
    print(f"{'='*60}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    success_count = 0
    for task_name, task_path in task_dirs:
        output_file = os.path.join(output_dir, f"{task_name}.mp4")
        print(f"\n[{task_name}]")
        if compose_video(task_path, output_file, fps=fps):
            success_count += 1
    
    print(f"\n{'='*60}")
    print(f"Done: {success_count}/{len(task_dirs)} videos created in {output_dir}")
    print(f"{'='*60}")
    
    # Clean source image folders
    if clean and success_count > 0:
        print(f"\nCleaning up source image directories...")
        cleaned = 0
        for task_name, task_path in task_dirs:
            try:
                shutil.rmtree(task_path)
                cleaned += 1
                print(f"  [DEL] {task_path}")
            except Exception as e:
                print(f"  [ERR] Failed to delete {task_path}: {e}")
        print(f"Cleaned {cleaned}/{len(task_dirs)} task directories.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Batch compose videos from chunk image folders.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python composed_videos.py --source_dir "tests/default_run"
  python composed_videos.py --source_dir "tests/default_run" --output_dir "videos/default_run" --fps 4
        """
    )
    parser.add_argument(
        '--source_dir',
        type=str,
        default=os.path.join("tests", "default_run"),
        help='Checkpoint test directory containing task subfolders.'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='Output directory for composed videos (default: auto infer to videos/<run_name>).'
    )
    parser.add_argument('--fps', type=int, default=2, help='Video FPS (default: 2)')
    parser.add_argument('--clean', action='store_true', help='Delete source image folders after successful composition.')

    args = parser.parse_args()
    batch_compose(args.source_dir, args.output_dir, args.fps, args.clean)
