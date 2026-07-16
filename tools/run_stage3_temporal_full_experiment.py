import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser("Run full Stage3+Temporal training, validation selection, and optional test.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--train-config", default="./configs/stage3_temporal_reid_motion.yaml")
    parser.add_argument("--val-config", default="./configs/stage3_temporal_val_reid_motion.yaml")
    parser.add_argument("--train-output-dir", default="./outputs/motbird_runs_stage3_temporal_reid_motion")
    parser.add_argument("--val-output-root", default="./outputs/motbird_runs_stage3_temporal_val_selection")
    parser.add_argument("--test-output-root", default="./outputs/motbird_runs_stage3_temporal_test_bestval")
    parser.add_argument("--dataset-root", default="./datasets/BIRD_DARKLABEL")
    parser.add_argument("--checkpoints", nargs="+", type=int, default=[7])
    parser.add_argument("--det-thresh", type=float, default=0.30)
    parser.add_argument("--newborn-thresh", type=float, default=0.40)
    parser.add_argument("--id-thresh", type=float, default=0.15)
    parser.add_argument("--reid-weight", type=float, default=0.60)
    parser.add_argument("--motion-weight", type=float, default=0.50)
    parser.add_argument("--temporal-blend", type=float, default=0.50)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-val", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--force-test-checkpoint", type=int,
                        help="Bypass validation selection and test a specific checkpoint id.")
    return parser.parse_args()


def run(command: list[str], cwd: Path):
    env = os.environ.copy()
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("MKL_SERVICE_FORCE_INTEL", "1")
    print("[RUN] " + " ".join(command), flush=True)
    subprocess.run(command, cwd=str(cwd), env=env, check=True)


def checkpoint_path(output_dir: str, checkpoint: int) -> Path:
    return Path(output_dir) / f"checkpoint_{checkpoint}.pth"


def run_val_for_checkpoint(args, checkpoint: int):
    ckpt_path = checkpoint_path(args.train_output_dir, checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint for validation: {ckpt_path}")
    run([
        sys.executable,
        "tools/sweep_stage3_temporal_tracking_params.py",
        "--config-path", args.val_config,
        "--checkpoint", str(ckpt_path),
        "--outputs-root", args.val_output_root,
        "--dataset-root", args.dataset_root,
        "--det-thresh-values", str(args.det_thresh),
        "--newborn-thresh-values", str(args.newborn_thresh),
        "--id-thresh-values", str(args.id_thresh),
        "--reid-weight-values", str(args.reid_weight),
        "--motion-weight-values", str(args.motion_weight),
        "--temporal-blend-values", str(args.temporal_blend),
        "--skip-existing",
        "--continue-on-error",
    ], cwd=Path(args.repo_root))


def collect_val_rows(args) -> list[dict]:
    rows = []
    for checkpoint in args.checkpoints:
        summary_path = (
            Path(args.val_output_root)
            / "val_no_unreadable"
            / f"checkpoint_{checkpoint}"
            / "temporal_tracking_param_sweep.json"
        )
        if not summary_path.is_file():
            continue
        with open(summary_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        best = payload.get("best_hota")
        if best is None:
            continue
        best = dict(best)
        best["checkpoint"] = checkpoint
        best["checkpoint_path"] = str(checkpoint_path(args.train_output_dir, checkpoint))
        rows.append(best)
    return rows


def write_selection(args, rows: list[dict]) -> dict:
    if args.force_test_checkpoint is not None:
        selected = {
            "checkpoint": args.force_test_checkpoint,
            "checkpoint_path": str(checkpoint_path(args.train_output_dir, args.force_test_checkpoint)),
            "selection_rule": "forced",
        }
    else:
        if not rows:
            raise RuntimeError("No validation rows available for checkpoint selection.")
        selected = max(rows, key=lambda row: (row.get("hota", 0.0), row.get("idf1", 0.0)))
        selected["selection_rule"] = "max validation HOTA, tie-break IDF1"

    output_dir = Path(args.val_output_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    selection_path = output_dir / "stage3_temporal_val_selection.json"
    with open(selection_path, "w", encoding="utf-8") as f:
        json.dump({
            "rows": rows,
            "selected": selected,
            "fixed_params": {
                "det_thresh": args.det_thresh,
                "newborn_thresh": args.newborn_thresh,
                "id_thresh": args.id_thresh,
                "reid_weight": args.reid_weight,
                "motion_weight": args.motion_weight,
                "temporal_blend": args.temporal_blend,
            },
        }, f, ensure_ascii=False, indent=2)
    print(f"[SELECT] {json.dumps(selected, ensure_ascii=False)}", flush=True)
    print(f"[SELECT] Saved to {selection_path}", flush=True)
    return selected


def run_test(args, selected: dict):
    checkpoint = selected["checkpoint_path"]
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"Missing selected checkpoint for test: {checkpoint}")
    run([
        sys.executable,
        "tools/sweep_stage3_temporal_tracking_params.py",
        "--config-path", args.val_config,
        "--checkpoint", checkpoint,
        "--outputs-root", args.test_output_root,
        "--dataset-root", args.dataset_root,
        "--split", "test",
        "--det-thresh-values", str(args.det_thresh),
        "--newborn-thresh-values", str(args.newborn_thresh),
        "--id-thresh-values", str(args.id_thresh),
        "--reid-weight-values", str(args.reid_weight),
        "--motion-weight-values", str(args.motion_weight),
        "--temporal-blend-values", str(args.temporal_blend),
        "--skip-existing",
        "--continue-on-error",
    ], cwd=Path(args.repo_root))


def main():
    args = parse_args()
    repo_root = Path(args.repo_root)
    if not args.skip_train:
        run([sys.executable, "train.py", "--config-path", args.train_config], cwd=repo_root)

    if not args.skip_val:
        for checkpoint in args.checkpoints:
            run_val_for_checkpoint(args=args, checkpoint=checkpoint)

    rows = collect_val_rows(args)
    selected = write_selection(args=args, rows=rows)

    if not args.skip_test:
        run_test(args=args, selected=selected)


if __name__ == "__main__":
    main()
