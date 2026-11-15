from __future__ import annotations

import argparse
from pathlib import Path

from ndtw_metric import DEFAULT_ETA, evaluate_dataset, format_console_summary, write_per_sample_json, write_summary_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute average nDTW between predicted and ground-truth trajectories.")
    parser.add_argument("--pred-dir", default="jsons", help="Prediction trajectory directory. Defaults to ./jsons.")
    parser.add_argument("--gt-dir", default="gt", help="Ground-truth trajectory directory. Defaults to ./gt.")
    parser.add_argument("--eta", type=float, default=DEFAULT_ETA, help="nDTW normalization threshold. Defaults to 300.0.")
    parser.add_argument(
        "--output-json",
        default="results/ndtw/summary.json",
        help="Path for the summary JSON report. Defaults to results/ndtw/summary.json.",
    )
    parser.add_argument(
        "--output-per-sample",
        "--output-csv",
        dest="output_per_sample",
        default="results/ndtw/per_sample.json",
        help="Path for the per-sample JSON report. Defaults to results/ndtw/per_sample.json.",
    )
    parser.add_argument(
        "--no-dedupe",
        action="store_true",
        help="Keep consecutive duplicate points instead of collapsing them before scoring.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    pred_dir = Path(args.pred_dir).expanduser()
    gt_dir = Path(args.gt_dir).expanduser()
    summary_path = Path(args.output_json).expanduser()
    per_sample_path = Path(args.output_per_sample).expanduser()

    try:
        result = evaluate_dataset(pred_dir, gt_dir, eta=args.eta, dedupe=not args.no_dedupe)
        write_summary_json(result, summary_path)
        write_per_sample_json(result, per_sample_path)
    except ValueError as exc:
        print(f"nDTW evaluation failed: {exc}")
        return 1
    except OSError as exc:
        print(f"Could not write output reports: {exc}")
        return 1

    print(
        format_console_summary(
            result,
            pred_dir=pred_dir,
            gt_dir=gt_dir,
            summary_path=summary_path,
            per_sample_path=per_sample_path,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
