import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser("Run Stage3 training, tracking evaluation, TrackEval, and ablations.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--dataset-root", default="./datasets/BIRD_DARKLABEL")
    parser.add_argument("--train-config", default="./configs/stage3_reid_motion_memory.yaml")
    parser.add_argument("--test-config", default="./configs/stage3_test_reid_motion_memory.yaml")
    parser.add_argument("--checkpoint", default="./outputs/motbird_runs_stage3_reid_motion_memory/checkpoint_7.pth")
    parser.add_argument("--tracker-root", default="./outputs/motbird_runs_stage3_reid_motion_memory_test")
    parser.add_argument("--eval-root", default="./outputs/motbird_runs_stage3_reid_motion_memory_eval")
    parser.add_argument("--dataset", default="BIRD_DARKLABEL")
    parser.add_argument("--split", default="test")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-submit", action="store_true")
    parser.add_argument("--skip-local-eval", action="store_true")
    parser.add_argument("--skip-trackeval", action="store_true")
    parser.add_argument("--run-ablations", action="store_true")
    return parser.parse_args()


def run(command: list[str], cwd: Path):
    env = os.environ.copy()
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("MKL_SERVICE_FORCE_INTEL", "1")
    print("[RUN] " + " ".join(command), flush=True)
    subprocess.run(command, cwd=str(cwd), env=env, check=True)


def run_one_eval(args, config_path: str, checkpoint: str, tracker_root: str, group: str) -> dict:
    repo = Path(args.repo_root)
    model_name = Path(checkpoint).stem
    tracker_dir = Path(tracker_root) / "submit" / group / args.dataset / args.split / model_name / "tracker"
    eval_dir = Path(args.eval_root) / group

    if not args.skip_submit:
        run([
            sys.executable,
            "submit_and_evaluate.py",
            "--config-path", config_path,
            "--inference-model", checkpoint,
            "--outputs-dir", tracker_root,
            "--inference-dataset", args.dataset,
            "--inference-split", args.split,
            "--inference-group", group,
        ], cwd=repo)

    if not args.skip_local_eval:
        local_eval_dir = eval_dir / "local"
        run([
            sys.executable,
            "evaluate_tracking.py",
            "--dataset-root", args.dataset_root,
            "--split", args.split,
            "--tracker-dir", str(tracker_dir),
            "--output-dir", str(local_eval_dir),
            "--iou-thresh", "0.5",
        ], cwd=repo)

    if not args.skip_trackeval:
        run([
            sys.executable,
            "tools/run_trackeval_motchallenge.py",
            "--dataset-root", args.dataset_root,
            "--split", args.split,
            "--tracker-dir", str(tracker_dir),
            "--output-dir", str(eval_dir / "trackeval"),
            "--tracker-name", group,
        ], cwd=repo)

    return collect_summary(group=group, eval_dir=eval_dir)


def read_trackeval_summary(path: Path) -> dict:
    summary_files = list(path.rglob("*_summary.txt"))
    if not summary_files:
        return {}
    with open(summary_files[0], "r", encoding="utf-8", errors="ignore") as f:
        lines = [line.strip() for line in f if line.strip()]
    if len(lines) < 2:
        return {}
    header = lines[0].split()
    values = lines[1].split()
    output = {}
    for key, value in zip(header, values):
        try:
            output[f"trackeval_{key.lower()}"] = float(value)
        except ValueError:
            output[f"trackeval_{key.lower()}"] = value
    return output


def collect_summary(group: str, eval_dir: Path) -> dict:
    row = {"group": group}
    local_summary = eval_dir / "local" / "tracking_summary.json"
    if local_summary.is_file():
        with open(local_summary, "r", encoding="utf-8") as f:
            summary = json.load(f)
        for key in ["mota", "idf1", "hota", "motp", "id_switches", "fragments", "precision", "recall", "f1"]:
            row[f"local_{key}"] = summary.get(key)
    row.update(read_trackeval_summary(eval_dir / "trackeval"))
    return row


def write_table(rows: list[dict], output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row.keys()})
    csv_path = output_dir / "stage3_experiment_summary.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    with open(output_dir / "stage3_experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(json.dumps(rows, ensure_ascii=False, indent=2), flush=True)


def main():
    args = parse_args()
    repo = Path(args.repo_root)
    if not args.skip_train:
        run([sys.executable, "train.py", "--config-path", args.train_config], cwd=repo)

    rows = [
        run_one_eval(
            args=args,
            config_path=args.test_config,
            checkpoint=args.checkpoint,
            tracker_root=args.tracker_root,
            group="full",
        )
    ]
    if args.run_ablations:
        ablations = [
            (
                "./configs/stage3_test_reid_only.yaml",
                "reid_only",
                "./outputs/motbird_runs_stage3_ablation_reid_only_test",
                args.checkpoint,
            ),
            (
                "./configs/stage3_test_reid_motion.yaml",
                "reid_motion",
                "./outputs/motbird_runs_stage3_ablation_reid_motion_test",
                args.checkpoint,
            ),
            (
                "./configs/stage3_test_memory_only_from_stage2.yaml",
                "motion_memory_no_reid",
                "./outputs/motbird_runs_stage2_memory_ablation_test",
                "./outputs/motbird_runs_stage2_12ep_704_rerun/checkpoint_11.pth",
            ),
        ]
        for config_path, group, tracker_root, checkpoint in ablations:
            rows.append(
                run_one_eval(
                    args=args,
                    config_path=config_path,
                    checkpoint=checkpoint,
                    tracker_root=tracker_root,
                    group=group,
                )
            )

    write_table(rows=rows, output_dir=Path(args.eval_root))


if __name__ == "__main__":
    main()
