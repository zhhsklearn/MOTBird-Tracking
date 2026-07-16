import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from itertools import product
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser("Sweep Stage3 temporal tracking parameters on validation tracking metrics.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--config-path", default="./configs/stage3_temporal_val_reid_motion.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root", default="./datasets/BIRD_DARKLABEL")
    parser.add_argument("--dataset", default="BIRD_DARKLABEL")
    parser.add_argument("--split", default="val_no_unreadable")
    parser.add_argument("--outputs-root", default="./outputs/motbird_runs_stage3_temporal_param_sweep")
    parser.add_argument("--group-prefix", default="ts")
    parser.add_argument("--det-thresh-values", nargs="+", type=float, default=[0.20, 0.25, 0.30])
    parser.add_argument("--newborn-thresh-values", nargs="+", type=float, default=[0.35, 0.40, 0.45])
    parser.add_argument("--id-thresh-values", nargs="+", type=float, default=[0.15, 0.20])
    parser.add_argument("--reid-weight-values", nargs="+", type=float, default=[0.45, 0.60, 0.75])
    parser.add_argument("--motion-weight-values", nargs="+", type=float, default=[0.35, 0.50])
    parser.add_argument("--iou-weight", type=float, default=0.2)
    parser.add_argument("--temporal-blend-values", nargs="+", type=float, default=[0.35, 0.50, 0.65])
    parser.add_argument("--temporal-k-values", nargs="+", type=int, default=[5])
    parser.add_argument(
        "--temporal-aggregation-values",
        nargs="+",
        default=["gru_attention"],
        choices=["gru_attention", "mean", "ema"],
    )
    parser.add_argument("--max-sequences", type=int,
                        help="Run a quick subset sweep by copying the first N validation sequences into a temp split.")
    parser.add_argument("--top-k", type=int, default=8,
                        help="Number of best rows to print for HOTA and IDF1.")
    parser.add_argument("--iou-thresh", type=float, default=0.5)
    parser.add_argument(
        "--combo-grid-json",
        help=(
            "Optional JSON file containing an explicit list of combo rows. "
            "Missing fields fall back to the first value/default from the CLI grids."
        ),
    )
    parser.add_argument("--run-trackeval", action="store_true",
                        help="Also run official TrackEval MOTChallenge metrics for each combo.")
    parser.add_argument("--trackeval-benchmark", default="MOT17")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Reuse an existing tracking_summary.json when present.")
    parser.add_argument("--continue-on-error", action="store_true",
                        help="Record failed combos and continue the sweep.")
    return parser.parse_args()


def write_subset_split(dataset_root: Path, split: str, max_sequences: int) -> tuple[str, Path | None]:
    if max_sequences is None or max_sequences <= 0:
        return split, None
    seqmap_path = dataset_root / f"{split}_seqmap.txt"
    with open(seqmap_path, "r", encoding="utf-8") as f:
        sequence_names = [line.strip() for line in f if line.strip()]
    subset_names = sequence_names[:max_sequences]
    subset_split = f"{split}_subset_{max_sequences}"
    subset_seqmap = dataset_root / f"{subset_split}_seqmap.txt"
    with open(subset_seqmap, "w", encoding="utf-8") as f:
        f.write("\n".join(subset_names) + "\n")

    subset_dir = dataset_root / subset_split
    subset_dir.mkdir(parents=True, exist_ok=True)
    for sequence_name in subset_names:
        source = dataset_root / split / sequence_name
        target = subset_dir / sequence_name
        if target.exists():
            continue
        try:
            os.symlink(source, target, target_is_directory=True)
        except OSError:
            shutil.copytree(source, target)
    return subset_split, subset_seqmap


def run(command: list[str], cwd: Path):
    env = os.environ.copy()
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("MKL_SERVICE_FORCE_INTEL", "1")
    print("[RUN] " + " ".join(command), flush=True)
    subprocess.run(command, cwd=str(cwd), env=env, check=True)


def combo_tag(row: dict) -> str:
    if row.get("combo_id") is not None:
        return str(row["combo_id"])
    parts = [
        f"det{row['det_thresh']:.2f}",
        f"new{row['newborn_thresh']:.2f}",
        f"id{row['id_thresh']:.2f}",
        f"rw{row['reid_weight']:.2f}",
        f"mw{row['motion_weight']:.2f}",
        f"tb{row['temporal_blend']:.2f}",
        f"k{row['temporal_k']}",
        f"agg{row['temporal_aggregation']}",
    ]
    return "_".join(parts).replace(".", "p")


def read_summary(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_trackeval_summary(output_dir: Path) -> dict:
    summary_files = sorted(output_dir.rglob("*_summary.txt"))
    if not summary_files:
        return {}
    summary_path = summary_files[0]
    with open(summary_path, "r", encoding="utf-8", errors="ignore") as f:
        header = f.readline().strip().split()
        values = f.readline().strip().split()
    metrics = {}
    for key, value in zip(header, values):
        try:
            number = float(value)
            if number.is_integer():
                number = int(number)
            metrics[key] = number
        except ValueError:
            metrics[key] = value
    return {
        "trackeval_hota": metrics.get("HOTA"),
        "trackeval_mota": metrics.get("MOTA"),
        "trackeval_idf1": metrics.get("IDF1"),
        "trackeval_idsw": metrics.get("IDSW"),
        "trackeval_frag": metrics.get("Frag"),
        "trackeval_dets": metrics.get("Dets"),
        "trackeval_gt_dets": metrics.get("GT_Dets"),
        "trackeval_summary": str(summary_path),
    }


def run_one_combo(args, split: str, row: dict) -> dict:
    repo_root = Path(args.repo_root)
    checkpoint = Path(args.checkpoint)
    outputs_root = Path(args.outputs_root)
    checkpoint_name = checkpoint.stem
    tag = combo_tag(row)
    group = f"{args.group_prefix}_{tag}"
    combo_root = outputs_root / split / checkpoint_name / tag
    eval_dir = combo_root / "eval"
    summary_path = eval_dir / "tracking_summary.json"
    trackeval_dir = eval_dir / "trackeval"
    inference_root = combo_root / "submit_outputs"
    tracker_dir = inference_root / "submit" / group / args.dataset / split / checkpoint_name / "tracker"
    if args.skip_existing and summary_path.is_file():
        summary = read_summary(summary_path)
        payload = {**row, **summary, "tag": tag, "group": group}
        if args.run_trackeval:
            existing_trackeval = read_trackeval_summary(trackeval_dir)
            if existing_trackeval:
                payload.update(existing_trackeval)
            else:
                run([
                    sys.executable,
                    "tools/run_trackeval_motchallenge.py",
                    "--dataset-root", args.dataset_root,
                    "--split", split,
                    "--tracker-dir", str(tracker_dir),
                    "--output-dir", str(trackeval_dir),
                    "--tracker-name", group,
                    "--benchmark", args.trackeval_benchmark,
                ], cwd=repo_root)
                payload.update(read_trackeval_summary(trackeval_dir))
        return payload

    command = [
        sys.executable,
        "submit_and_evaluate.py",
        "--config-path", args.config_path,
        "--inference-model", str(checkpoint),
        "--outputs-dir", str(inference_root),
        "--inference-dataset", args.dataset,
        "--inference-split", split,
        "--inference-group", group,
        "--det-thresh", str(row["det_thresh"]),
        "--newborn-thresh", str(row["newborn_thresh"]),
        "--id-thresh", str(row["id_thresh"]),
    ]
    run(command, cwd=repo_root)

    run([
        sys.executable,
        "evaluate_tracking.py",
        "--dataset-root", args.dataset_root,
        "--split", split,
        "--tracker-dir", str(tracker_dir),
        "--output-dir", str(eval_dir),
        "--iou-thresh", str(args.iou_thresh),
    ], cwd=repo_root)

    summary = read_summary(summary_path)
    payload = {**row, **summary, "tag": tag, "group": group}

    if args.run_trackeval:
        existing_trackeval = read_trackeval_summary(trackeval_dir)
        if args.skip_existing and existing_trackeval:
            payload.update(existing_trackeval)
        else:
            run([
                sys.executable,
                "tools/run_trackeval_motchallenge.py",
                "--dataset-root", args.dataset_root,
                "--split", split,
                "--tracker-dir", str(tracker_dir),
                "--output-dir", str(trackeval_dir),
                "--tracker-name", group,
                "--benchmark", args.trackeval_benchmark,
            ], cwd=repo_root)
            payload.update(read_trackeval_summary(trackeval_dir))
    return payload


def default_value(values):
    return values[0] if isinstance(values, list) else values


def normalize_combo_row(args, row: dict, combo_idx: int) -> dict:
    normalized = {
        "combo_id": row.get("combo_id", f"c{combo_idx:03d}"),
        "det_thresh": float(row.get("det_thresh", default_value(args.det_thresh_values))),
        "newborn_thresh": float(row.get("newborn_thresh", default_value(args.newborn_thresh_values))),
        "id_thresh": float(row.get("id_thresh", default_value(args.id_thresh_values))),
        "reid_weight": float(row.get("reid_weight", default_value(args.reid_weight_values))),
        "motion_weight": float(row.get("motion_weight", default_value(args.motion_weight_values))),
        "iou_weight": float(row.get("iou_weight", args.iou_weight)),
        "temporal_blend": float(row.get("temporal_blend", default_value(args.temporal_blend_values))),
        "temporal_k": int(row.get("temporal_k", default_value(args.temporal_k_values))),
        "temporal_aggregation": str(
            row.get("temporal_aggregation", default_value(args.temporal_aggregation_values))
        ),
    }
    return normalized


def build_combo_rows(args) -> list[dict]:
    if args.combo_grid_json:
        with open(args.combo_grid_json, "r", encoding="utf-8") as f:
            rows = json.load(f)
        if not isinstance(rows, list):
            raise ValueError("--combo-grid-json must contain a JSON list of combo objects.")
        return [normalize_combo_row(args, row, idx) for idx, row in enumerate(rows)]

    combos = list(product(
        args.det_thresh_values,
        args.newborn_thresh_values,
        args.id_thresh_values,
        args.reid_weight_values,
        args.motion_weight_values,
        args.temporal_blend_values,
        args.temporal_k_values,
        args.temporal_aggregation_values,
    ))
    rows = []
    for combo_idx, (
        det_thresh,
        newborn_thresh,
        id_thresh,
        reid_weight,
        motion_weight,
        temporal_blend,
        temporal_k,
        temporal_aggregation,
    ) in enumerate(combos):
        rows.append({
            "combo_id": f"c{combo_idx:03d}",
            "det_thresh": det_thresh,
            "newborn_thresh": newborn_thresh,
            "id_thresh": id_thresh,
            "reid_weight": reid_weight,
            "motion_weight": motion_weight,
            "iou_weight": args.iou_weight,
            "temporal_blend": temporal_blend,
            "temporal_k": temporal_k,
            "temporal_aggregation": temporal_aggregation,
        })
    return rows


def write_runtime_config(base_config: str, row: dict) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", prefix="stage3_temporal_sweep_", delete=False) as f:
        f.write(f"SUPER_CONFIG_PATH: {base_config}\n\n")
        f.write(f"ASSOC_REID_WEIGHT: {row['reid_weight']}\n")
        f.write(f"ASSOC_MOTION_WEIGHT: {row['motion_weight']}\n")
        f.write(f"ASSOC_IOU_WEIGHT: {row['iou_weight']}\n")
        f.write(f"TEMPORAL_REID_BLEND: {row['temporal_blend']}\n")
        f.write(f"TEMPORAL_REID_K: {row['temporal_k']}\n")
        f.write(f"TEMPORAL_REID_AGGREGATION: {row['temporal_aggregation']}\n")
        f.write("SKIP_EXISTING_TRACKER: True\n")
        return f.name


def metric_row(row: dict) -> dict:
    fields = [
        "tag", "det_thresh", "newborn_thresh", "id_thresh",
        "combo_id",
        "reid_weight", "motion_weight", "iou_weight", "temporal_blend",
        "temporal_k", "temporal_aggregation",
        "hota", "mota", "idf1", "id_switches", "precision", "recall", "f1",
        "tp", "fp", "fn", "num_sequences",
        "trackeval_hota", "trackeval_mota", "trackeval_idf1",
        "trackeval_idsw", "trackeval_frag", "trackeval_dets", "trackeval_gt_dets",
        "trackeval_summary",
    ]
    return {field: row.get(field) for field in fields}


def write_summary(rows: list[dict], outputs_root: Path, split: str, checkpoint_name: str, top_k: int):
    summary_dir = outputs_root / split / checkpoint_name
    summary_dir.mkdir(parents=True, exist_ok=True)
    rows = [metric_row(row) for row in rows if row.get("hota") is not None]
    if not rows:
        raise RuntimeError("No valid sweep rows were produced.")
    rows_by_hota = sorted(rows, key=lambda row: (row.get("hota", 0.0), row.get("idf1", 0.0)), reverse=True)
    rows_by_idf1 = sorted(rows, key=lambda row: (row.get("idf1", 0.0), row.get("hota", 0.0)), reverse=True)

    csv_path = summary_dir / "temporal_tracking_param_sweep.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows_by_hota)

    payload = {
        "rows": rows_by_hota,
        "best_hota": rows_by_hota[0] if rows_by_hota else None,
        "best_idf1": rows_by_idf1[0] if rows_by_idf1 else None,
        "top_hota": rows_by_hota[:top_k],
        "top_idf1": rows_by_idf1[:top_k],
    }
    json_path = summary_dir / "temporal_tracking_param_sweep.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "best_hota": payload["best_hota"],
        "best_idf1": payload["best_idf1"],
        "summary_csv": str(csv_path),
        "summary_json": str(json_path),
    }, ensure_ascii=False, indent=2), flush=True)


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    split, _ = write_subset_split(dataset_root=dataset_root, split=args.split, max_sequences=args.max_sequences)
    base_config = str(Path(args.config_path).resolve()).replace("\\", "/")
    rows = []
    combo_rows = build_combo_rows(args)
    print(f"[INFO] split={split}, combos={len(combo_rows)}", flush=True)
    failures = []
    for row in combo_rows:
        sweep_config = write_runtime_config(base_config=base_config, row=row)
        try:
            original_config = args.config_path
            args.config_path = sweep_config
            rows.append(run_one_combo(args=args, split=split, row=row))
            args.config_path = original_config
        except subprocess.CalledProcessError as exc:
            args.config_path = original_config
            failures.append({**row, "returncode": exc.returncode})
            print(f"[ERROR] combo {row['combo_id']} failed with returncode={exc.returncode}", flush=True)
            if not args.continue_on_error:
                raise
        finally:
            try:
                os.remove(sweep_config)
            except OSError:
                pass

    write_summary(
        rows=rows,
        outputs_root=Path(args.outputs_root),
        split=split,
        checkpoint_name=Path(args.checkpoint).stem,
        top_k=args.top_k,
    )
    if failures:
        failures_path = Path(args.outputs_root) / split / Path(args.checkpoint).stem / "temporal_tracking_param_sweep_failures.json"
        with open(failures_path, "w", encoding="utf-8") as f:
            json.dump(failures, f, ensure_ascii=False, indent=2)
        print(f"[WARNING] {len(failures)} combos failed. Saved to {failures_path}", flush=True)


if __name__ == "__main__":
    main()
