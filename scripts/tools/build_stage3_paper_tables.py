import argparse
import csv
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_tracking import (
    empty_accumulator,
    evaluate_sequence,
    finalize_metrics,
    merge_accumulator,
)
from tools.run_stage3_experiments import read_trackeval_summary


def parse_args():
    parser = argparse.ArgumentParser("Build paper-ready Stage2/Stage3 summary and difficulty tables.")
    parser.add_argument("--dataset-root", default="./datasets/BIRD_DARKLABEL")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-dir", default="./outputs/motbird_runs_stage3_reid_motion_memory_eval")
    return parser.parse_args()


def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def tracker_specs():
    return [
        {
            "group": "stage2_baseline",
            "paper_name": "Stage2 baseline",
            "tracker_dir": Path("./outputs/motbird_runs_stage2_12ep_704_rerun_test/submit/default/BIRD_DARKLABEL/test/checkpoint_11/tracker"),
            "local_summary": Path("./outputs/motbird_runs_stage2_12ep_704_rerun_test/eval/BIRD_DARKLABEL/test/checkpoint_11/stage2_test_eval_summary.json"),
            "trackeval_dir": Path("./outputs/motbird_runs_stage2_12ep_704_rerun_test/eval/BIRD_DARKLABEL/test/checkpoint_11/trackeval"),
        },
        {
            "group": "reid_only",
            "paper_name": "ReID only",
            "tracker_dir": Path("./outputs/motbird_runs_stage3_ablation_reid_only_test/submit/reid_only/BIRD_DARKLABEL/test/checkpoint_7/tracker"),
            "local_summary": Path("./outputs/motbird_runs_stage3_reid_motion_memory_eval/reid_only/local/tracking_summary.json"),
            "trackeval_dir": Path("./outputs/motbird_runs_stage3_reid_motion_memory_eval/reid_only/trackeval"),
        },
        {
            "group": "reid_motion",
            "paper_name": "ReID + Motion",
            "tracker_dir": Path("./outputs/motbird_runs_stage3_ablation_reid_motion_test/submit/reid_motion/BIRD_DARKLABEL/test/checkpoint_7/tracker"),
            "local_summary": Path("./outputs/motbird_runs_stage3_reid_motion_memory_eval/reid_motion/local/tracking_summary.json"),
            "trackeval_dir": Path("./outputs/motbird_runs_stage3_reid_motion_memory_eval/reid_motion/trackeval"),
        },
        {
            "group": "motion_memory_no_reid",
            "paper_name": "Motion + Memory no ReID",
            "tracker_dir": Path("./outputs/motbird_runs_stage2_memory_ablation_test/submit/motion_memory_no_reid/BIRD_DARKLABEL/test/checkpoint_11/tracker"),
            "local_summary": Path("./outputs/motbird_runs_stage3_reid_motion_memory_eval/motion_memory_no_reid/local/tracking_summary.json"),
            "trackeval_dir": Path("./outputs/motbird_runs_stage3_reid_motion_memory_eval/motion_memory_no_reid/trackeval"),
        },
        {
            "group": "full",
            "paper_name": "Full",
            "tracker_dir": Path("./outputs/motbird_runs_stage3_reid_motion_memory_test/submit/full/BIRD_DARKLABEL/test/checkpoint_7/tracker"),
            "local_summary": Path("./outputs/motbird_runs_stage3_reid_motion_memory_eval/full/local/tracking_summary.json"),
            "trackeval_dir": Path("./outputs/motbird_runs_stage3_reid_motion_memory_eval/full/trackeval"),
        },
    ]


def normalize_stage2_local(summary: dict) -> dict:
    tracking = summary["local_tracking_at_iou_0p5"]
    return {
        "local_mota": tracking["mota"],
        "local_idf1": tracking["idf1"],
        "local_hota": tracking["hota_at_0p5"],
        "local_motp": tracking["motp"],
        "local_id_switches": tracking["id_switches"],
        "local_fragments": tracking["fragments"],
        "local_precision": tracking["precision"],
        "local_recall": tracking["recall"],
        "local_f1": tracking["f1"],
    }


def normalize_local(summary: dict) -> dict:
    return {
        "local_mota": summary.get("mota"),
        "local_idf1": summary.get("idf1"),
        "local_hota": summary.get("hota"),
        "local_motp": summary.get("motp"),
        "local_id_switches": summary.get("id_switches"),
        "local_fragments": summary.get("fragments"),
        "local_precision": summary.get("precision"),
        "local_recall": summary.get("recall"),
        "local_f1": summary.get("f1"),
    }


def build_summary_rows() -> list[dict]:
    rows = []
    stage2_idsw = None
    for spec in tracker_specs():
        row = {"group": spec["group"], "paper_name": spec["paper_name"]}
        if spec["group"] == "stage2_baseline":
            row.update(normalize_stage2_local(read_json(spec["local_summary"])))
        else:
            row.update(normalize_local(read_json(spec["local_summary"])))
        row.update(read_trackeval_summary(spec["trackeval_dir"]))
        if spec["group"] == "stage2_baseline":
            stage2_idsw = row.get("trackeval_idsw")
        rows.append(row)

    if stage2_idsw:
        for row in rows:
            idsw = row.get("trackeval_idsw")
            row["idsw_delta_vs_stage2"] = None if idsw is None else idsw - stage2_idsw
            row["idsw_reduction_vs_stage2_pct"] = None if idsw is None else 100.0 * (stage2_idsw - idsw) / stage2_idsw
    return rows


def write_table(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row.keys()})
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def load_gt_frame_boxes(path: Path) -> dict[int, list[list[float]]]:
    frames = defaultdict(list)
    if not path.exists():
        return frames
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 6:
                parts = line.split()
            if len(parts) < 6:
                continue
            frame = int(float(parts[0]))
            x, y, w, h = [float(v) for v in parts[2:6]]
            if w > 0 and h > 0:
                frames[frame].append([x, y, x + w, y + h])
    return frames


def max_pair_iou(boxes: list[list[float]]) -> float:
    if len(boxes) < 2:
        return 0.0
    best = 0.0
    for idx, a in enumerate(boxes):
        ax1, ay1, ax2, ay2 = a
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        for b in boxes[idx + 1:]:
            bx1, by1, bx2, by2 = b
            area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            x1 = max(ax1, bx1)
            y1 = max(ay1, by1)
            x2 = min(ax2, bx2)
            y2 = min(ay2, by2)
            inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            union = area_a + area_b - inter
            best = max(best, inter / union if union > 0 else 0.0)
    return best


def sequence_profile(dataset_root: Path, split: str, sequence_name: str) -> dict:
    frames = load_gt_frame_boxes(dataset_root / split / sequence_name / "gt" / "gt.txt")
    counts = [len(boxes) for boxes in frames.values()]
    overlaps = [max_pair_iou(boxes) for boxes in frames.values()]
    return {
        "sequence": sequence_name,
        "avg_gt_per_frame": sum(counts) / len(counts) if counts else 0.0,
        "max_gt_per_frame": max(counts) if counts else 0,
        "overlap_frame_ratio": sum(1 for item in overlaps if item >= 0.10) / len(overlaps) if overlaps else 0.0,
        "max_gt_iou": max(overlaps) if overlaps else 0.0,
    }


def difficulty_group(profile: dict) -> str:
    name = profile["sequence"]
    scene = re.sub(r"_\d+$", "", name).lower()
    if scene == "fly":
        return "fast flight"
    if profile["avg_gt_per_frame"] >= 3.0 or profile["max_gt_per_frame"] >= 4:
        return "dense interaction"
    if profile["overlap_frame_ratio"] >= 0.15 or profile["max_gt_iou"] >= 0.35:
        return "occlusion"
    return "normal/other"


def build_difficulty_tables(dataset_root: Path, split: str) -> tuple[list[dict], list[dict]]:
    seqmap = dataset_root / f"{split}_seqmap.txt"
    sequence_names = [line.strip() for line in seqmap.read_text(encoding="utf-8").splitlines() if line.strip()]
    profiles = []
    groups = defaultdict(list)
    for sequence_name in sequence_names:
        profile = sequence_profile(dataset_root, split, sequence_name)
        profile["difficulty"] = difficulty_group(profile)
        profiles.append(profile)
        groups[profile["difficulty"]].append(sequence_name)

    rows = []
    for spec in tracker_specs():
        for group_name, group_sequences in sorted(groups.items()):
            group_acc = empty_accumulator()
            for sequence_name in group_sequences:
                seq_acc = evaluate_sequence(
                    dataset_root=str(dataset_root),
                    split=split,
                    tracker_dir=str(spec["tracker_dir"]),
                    sequence_name=sequence_name,
                    iou_thresh=0.5,
                )
                merge_accumulator(group_acc, seq_acc)
            metrics = finalize_metrics(group_acc)
            rows.append({
                "group": spec["group"],
                "paper_name": spec["paper_name"],
                "difficulty": group_name,
                "num_sequences": len(group_sequences),
                "gt_dets": metrics["gt_dets"],
                "pred_dets": metrics["pred_dets"],
                "mota": metrics["mota"],
                "idf1": metrics["idf1"],
                "hota": metrics["hota"],
                "id_switches": metrics["id_switches"],
                "fragments": metrics["fragments"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
            })
    return profiles, rows


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    dataset_root = Path(args.dataset_root)

    summary_rows = build_summary_rows()
    write_table(output_dir / "stage3_with_stage2_experiment_summary.csv", summary_rows)
    with open(output_dir / "stage3_with_stage2_experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, ensure_ascii=False, indent=2)

    profiles, difficulty_rows = build_difficulty_tables(dataset_root, args.split)
    write_table(output_dir / "difficulty_sequence_groups.csv", profiles)
    write_table(output_dir / "stage3_difficulty_group_summary.csv", difficulty_rows)
    with open(output_dir / "stage3_difficulty_group_summary.json", "w", encoding="utf-8") as f:
        json.dump(difficulty_rows, f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "summary": str(output_dir / "stage3_with_stage2_experiment_summary.csv"),
        "difficulty": str(output_dir / "stage3_difficulty_group_summary.csv"),
        "sequence_groups": str(output_dir / "difficulty_sequence_groups.csv"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
