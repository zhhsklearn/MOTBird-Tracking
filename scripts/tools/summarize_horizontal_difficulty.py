import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_tracking import empty_accumulator, evaluate_sequence, finalize_metrics, merge_accumulator


def parse_args():
    parser = argparse.ArgumentParser("Summarize horizontal baselines by difficulty group.")
    parser.add_argument("--dataset-root", default="./datasets/BIRD_DARKLABEL")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-dir", default="./outputs/motbird_same_detector_baselines/eval")
    return parser.parse_args()


def tracker_specs():
    return [
        ("sort", "SORT", Path("./outputs/motbird_same_detector_baselines/tracker_outputs/sort/tracker")),
        ("bytetrack", "ByteTrack (high-thresh)", Path("./outputs/motbird_same_detector_baselines/tracker_outputs/bytetrack/tracker")),
        ("deepsort_query", "DeepSORT-query", Path("./outputs/motbird_same_detector_baselines/tracker_outputs/deepsort_query/tracker")),
        ("botsort_query", "BoT-SORT-query", Path("./outputs/motbird_same_detector_baselines/tracker_outputs/botsort_query/tracker")),
        ("stage2_baseline", "Stage2 baseline", Path("./outputs/motbird_runs_stage2_12ep_704_rerun_test/submit/default/BIRD_DARKLABEL/test/checkpoint_11/tracker")),
        ("reid_motion", "Ours ReID+Motion", Path("./outputs/motbird_runs_stage3_ablation_reid_motion_test/submit/reid_motion/BIRD_DARKLABEL/test/checkpoint_7/tracker")),
    ]


def load_gt_frame_boxes(path: Path) -> dict[int, list[list[float]]]:
    frames = defaultdict(list)
    if not path.exists():
        return frames
    with path.open("r", encoding="utf-8", errors="ignore") as f:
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
    best = 0.0
    for idx, a in enumerate(boxes):
        ax1, ay1, ax2, ay2 = a
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        for b in boxes[idx + 1:]:
            bx1, by1, bx2, by2 = b
            area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            x1, y1 = max(ax1, bx1), max(ay1, by1)
            x2, y2 = min(ax2, bx2), min(ay2, by2)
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
    scene = re.sub(r"_\d+$", "", profile["sequence"]).lower()
    if scene == "fly":
        return "fast flight"
    if profile["avg_gt_per_frame"] >= 3.0 or profile["max_gt_per_frame"] >= 4:
        return "dense interaction"
    if profile["overlap_frame_ratio"] >= 0.15 or profile["max_gt_iou"] >= 0.35:
        return "occlusion"
    return "normal/other"


def build_groups(dataset_root: Path, split: str) -> dict[str, list[str]]:
    seqmap = dataset_root / f"{split}_seqmap.txt"
    groups = defaultdict(list)
    for sequence_name in [line.strip() for line in seqmap.read_text(encoding="utf-8").splitlines() if line.strip()]:
        profile = sequence_profile(dataset_root, split, sequence_name)
        groups[difficulty_group(profile)].append(sequence_name)
    return groups


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    groups = build_groups(dataset_root, args.split)
    rows = []
    for method, paper_name, tracker_dir in tracker_specs():
        for difficulty, sequence_names in sorted(groups.items()):
            acc = empty_accumulator()
            for sequence_name in sequence_names:
                seq_acc = evaluate_sequence(
                    dataset_root=str(dataset_root),
                    split=args.split,
                    tracker_dir=str(tracker_dir),
                    sequence_name=sequence_name,
                    iou_thresh=0.5,
                )
                merge_accumulator(acc, seq_acc)
            metrics = finalize_metrics(acc)
            rows.append({
                "method": method,
                "paper_name": paper_name,
                "difficulty": difficulty,
                "num_sequences": len(sequence_names),
                "mota": metrics["mota"],
                "idf1": metrics["idf1"],
                "hota": metrics["hota"],
                "id_switches": metrics["id_switches"],
                "fragments": metrics["fragments"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
            })
    out_dir = Path(args.output_dir)
    csv_path = out_dir / "horizontal_difficulty_summary.csv"
    json_path = out_dir / "horizontal_difficulty_summary.json"
    write_csv(csv_path, rows)
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"csv": str(csv_path), "json": str(json_path), "rows": len(rows)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
