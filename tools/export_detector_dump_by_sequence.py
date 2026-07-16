import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser("Robust per-sequence detector dump exporter.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--config-path", default="./configs/stage2_test_12ep_rerun.yaml")
    parser.add_argument("--checkpoint", default="./outputs/motbird_runs_stage2_12ep_704_rerun/checkpoint_11.pth")
    parser.add_argument("--dataset-root", default="./datasets/BIRD_DARKLABEL")
    parser.add_argument("--data-root", default="./datasets")
    parser.add_argument("--dataset", default="BIRD_DARKLABEL")
    parser.add_argument("--split", default="test")
    parser.add_argument("--dump-dir", required=True)
    parser.add_argument("--dump-min-score", type=float, default=0.1)
    parser.add_argument("--dump-include-features", default="False")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--sequence-name", action="append")
    return parser.parse_args()


def sequence_names(args) -> list[str]:
    if args.sequence_name:
        return args.sequence_name
    seqmap = Path(args.dataset_root) / f"{args.split}_seqmap.txt"
    return [line.strip() for line in seqmap.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_one(args, sequence_name: str) -> tuple[bool, str]:
    repo = Path(args.repo_root)
    command = [
        sys.executable,
        "export_detector_dump.py",
        "--config-path", args.config_path,
        "--data-root", args.data_root,
        "--inference-model", args.checkpoint,
        "--inference-dataset", args.dataset,
        "--inference-split", args.split,
        "--sequence-name", sequence_name,
        "--dump-output-dir", args.dump_dir,
        "--dump-include-features", args.dump_include_features,
        "--skip-existing-dump", "True",
        "--dump-min-score", str(args.dump_min_score),
    ]
    env = os.environ.copy()
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("MKL_SERVICE_FORCE_INTEL", "1")
    proc = subprocess.run(
        command,
        cwd=str(repo),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    combined = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode == 0, combined


def write_metadata(args, sequence_names: list[str]):
    dump_dir = Path(args.dump_dir)
    rows = []
    for path in sorted(dump_dir.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            detections = data["detections"]
            features = data["features"]
            image_hw = data["image_hw"]
        rows.append({
            "sequence": path.stem,
            "detections": int(len(detections)),
            "feature_dim": int(features.shape[1]) if features.ndim == 2 else 0,
            "height": int(image_hw[0]),
            "width": int(image_hw[1]),
            "path": str(path),
        })
    metadata = {
        "inference_model": args.checkpoint,
        "dataset": args.dataset,
        "split": args.split,
        "det_thresh": args.dump_min_score,
        "include_features": str(args.dump_include_features).lower() in {"1", "true", "yes", "y"},
        "num_sequences": len(rows),
        "expected_sequences": len(sequence_names),
        "num_detections": int(sum(row["detections"] for row in rows)),
        "columns": ["frame", "x", "y", "w", "h", "score", "category", "query_index"],
        "sequences": rows,
    }
    (dump_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    args = parse_args()
    dump_dir = Path(args.dump_dir)
    dump_dir.mkdir(parents=True, exist_ok=True)
    names = sequence_names(args)
    failures = []
    for index, name in enumerate(names, 1):
        output_path = dump_dir / f"{name}.npz"
        if output_path.is_file():
            print(f"[{index}/{len(names)}] SKIP {name}", flush=True)
            continue
        success = False
        last_output = ""
        for attempt in range(1, args.max_retries + 2):
            print(f"[{index}/{len(names)}] RUN {name} attempt={attempt}", flush=True)
            success, last_output = run_one(args, name)
            if success and output_path.is_file():
                print(f"[{index}/{len(names)}] DONE {name}", flush=True)
                break
            print(f"[{index}/{len(names)}] FAIL {name} attempt={attempt}", flush=True)
        if not success:
            failures.append({"sequence": name, "output": last_output[-4000:]})
            (dump_dir / "failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
    write_metadata(args, names)
    print(json.dumps({"expected": len(names), "done": len(list(dump_dir.glob("*.npz"))), "failures": failures}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
