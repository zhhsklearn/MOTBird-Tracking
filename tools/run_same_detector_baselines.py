import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.run_stage3_experiments import read_trackeval_summary


def parse_args():
    parser = argparse.ArgumentParser("Export same-detector dumps, run SORT/ByteTrack/DeepSORT-query, and evaluate.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--config-path", default="./configs/stage2_test_12ep_rerun.yaml")
    parser.add_argument("--checkpoint", default="./outputs/motbird_runs_stage2_12ep_704_rerun/checkpoint_11.pth")
    parser.add_argument("--dataset-root", default="./datasets/BIRD_DARKLABEL")
    parser.add_argument("--data-root", default="./datasets")
    parser.add_argument("--dataset", default="BIRD_DARKLABEL")
    parser.add_argument("--split", default="test")
    parser.add_argument("--dump-dir", default="./outputs/motbird_same_detector_baselines/detection_dump")
    parser.add_argument("--output-root", default="./outputs/motbird_same_detector_baselines/tracker_outputs")
    parser.add_argument("--eval-root", default="./outputs/motbird_same_detector_baselines/eval")
    parser.add_argument("--methods", nargs="+", default=["sort", "bytetrack", "deepsort_query"])
    parser.add_argument("--dump-min-score", type=float, help="Optional detector dump score threshold.")
    parser.add_argument("--skip-dump", action="store_true")
    parser.add_argument("--skip-trackeval", action="store_true")
    return parser.parse_args()


def run(command: list[str], cwd: Path):
    env = os.environ.copy()
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("MKL_SERVICE_FORCE_INTEL", "1")
    print("[RUN] " + " ".join(command), flush=True)
    subprocess.run(command, cwd=str(cwd), env=env, check=True)


def read_local_summary(eval_dir: Path) -> dict:
    path = eval_dir / "tracking_summary.json"
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    return {
        "local_mota": summary.get("mota"),
        "local_idf1": summary.get("idf1"),
        "local_hota": summary.get("hota"),
        "local_id_switches": summary.get("id_switches"),
        "local_fragments": summary.get("fragments"),
        "local_precision": summary.get("precision"),
        "local_recall": summary.get("recall"),
        "local_f1": summary.get("f1"),
    }


def main():
    args = parse_args()
    repo = Path(args.repo_root)
    dump_dir = Path(args.dump_dir)
    output_root = Path(args.output_root)
    eval_root = Path(args.eval_root)

    if not args.skip_dump:
        if args.dump_min_score is not None:
            command = [
                sys.executable,
                "export_detector_dump.py",
                "--config-path", args.config_path,
                "--data-root", args.data_root,
                "--inference-model", args.checkpoint,
                "--inference-dataset", args.dataset,
                "--inference-split", args.split,
                "--dump-output-dir", str(dump_dir),
                "--dump-include-features", "True",
                "--skip-existing-dump", "True",
                "--dump-min-score", str(args.dump_min_score),
            ]
        else:
            command = [
                sys.executable,
                "export_detector_dump.py",
                "--config-path", args.config_path,
                "--data-root", args.data_root,
                "--inference-model", args.checkpoint,
                "--inference-dataset", args.dataset,
                "--inference-split", args.split,
                "--dump-output-dir", str(dump_dir),
                "--dump-include-features", "True",
                "--skip-existing-dump", "True",
            ]
        run(command, cwd=repo)

    run([
        sys.executable,
        "tools/run_tracking_baselines.py",
        "--dump-dir", str(dump_dir),
        "--output-root", str(output_root),
        "--methods", *args.methods,
    ], cwd=repo)

    rows = []
    for method in args.methods:
        tracker_dir = output_root / method / "tracker"
        local_eval_dir = eval_root / method / "local"
        run([
            sys.executable,
            "evaluate_tracking.py",
            "--dataset-root", args.dataset_root,
            "--split", args.split,
            "--tracker-dir", str(tracker_dir),
            "--output-dir", str(local_eval_dir),
            "--iou-thresh", "0.5",
        ], cwd=repo)
        row = {"method": method}
        row.update(read_local_summary(local_eval_dir))

        if not args.skip_trackeval:
            trackeval_dir = eval_root / method / "trackeval"
            run([
                sys.executable,
                "tools/run_trackeval_motchallenge.py",
                "--dataset-root", args.dataset_root,
                "--split", args.split,
                "--tracker-dir", str(tracker_dir),
                "--output-dir", str(trackeval_dir),
                "--tracker-name", method,
            ], cwd=repo)
            row.update(read_trackeval_summary(trackeval_dir))

        rows.append(row)

    eval_root.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row.keys()})
    with open(eval_root / "same_detector_baseline_summary.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    with open(eval_root / "same_detector_baseline_summary.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(json.dumps(rows, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
