import argparse
import csv
import json
import math
import os
import re
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment


def parse_args():
    parser = argparse.ArgumentParser("Evaluate MOT tracking metrics, including MOTA, IDF1, and HOTA.")
    parser.add_argument("--dataset-root", required=True, help="Dataset root, e.g. D:/datasets/BIRD_DARKLABEL")
    parser.add_argument("--split", default="val")
    parser.add_argument("--tracker-dir", required=True, help="Directory containing per-sequence tracker txt outputs")
    parser.add_argument("--output-dir", required=True, help="Directory to save tracking metrics")
    parser.add_argument("--iou-thresh", type=float, default=0.5)
    return parser.parse_args()


def scene_from_sequence(sequence_name: str) -> str:
    scene = re.sub(r"_\d+$", "", sequence_name)
    return scene[:1].upper() + scene[1:].lower()


def load_mot_boxes(path: str, is_gt: bool = False) -> dict[int, list[dict]]:
    frame_boxes = defaultdict(list)
    if not os.path.exists(path):
        return frame_boxes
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
            if is_gt and len(parts) >= 7 and float(parts[6]) <= 0:
                continue
            frame_id = int(float(parts[0]))
            track_id = int(float(parts[1]))
            x, y, w, h = [float(v) for v in parts[2:6]]
            if w <= 0 or h <= 0:
                continue
            frame_boxes[frame_id].append({
                "id": track_id,
                "bbox": [x, y, x + w, y + h],
            })
    return frame_boxes


def iou_matrix(gt_boxes: list[dict], pred_boxes: list[dict]) -> np.ndarray:
    if not gt_boxes or not pred_boxes:
        return np.zeros((len(gt_boxes), len(pred_boxes)), dtype=np.float32)
    gt = np.asarray([box["bbox"] for box in gt_boxes], dtype=np.float32)
    pred = np.asarray([box["bbox"] for box in pred_boxes], dtype=np.float32)

    x1 = np.maximum(gt[:, None, 0], pred[None, :, 0])
    y1 = np.maximum(gt[:, None, 1], pred[None, :, 1])
    x2 = np.minimum(gt[:, None, 2], pred[None, :, 2])
    y2 = np.minimum(gt[:, None, 3], pred[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    gt_area = np.maximum(0.0, gt[:, 2] - gt[:, 0]) * np.maximum(0.0, gt[:, 3] - gt[:, 1])
    pred_area = np.maximum(0.0, pred[:, 2] - pred[:, 0]) * np.maximum(0.0, pred[:, 3] - pred[:, 1])
    union = gt_area[:, None] + pred_area[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def match_frame(gt_boxes: list[dict], pred_boxes: list[dict], iou_thresh: float) -> list[tuple[int, int, float]]:
    if not gt_boxes or not pred_boxes:
        return []
    scores = iou_matrix(gt_boxes, pred_boxes)
    row_idx, col_idx = linear_sum_assignment(1.0 - scores)
    matches = []
    for gi, pi in zip(row_idx, col_idx):
        score = float(scores[gi, pi])
        if score >= iou_thresh:
            matches.append((int(gi), int(pi), score))
    return matches


def empty_accumulator() -> dict:
    return {
        "gt_total": 0,
        "pred_total": 0,
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "idsw": 0,
        "fragments": 0,
        "ious": [],
        "pair_counts": Counter(),
        "gt_id_dets": Counter(),
        "pred_id_dets": Counter(),
        "gt_id_matched": Counter(),
    }


def merge_accumulator(dst: dict, src: dict) -> dict:
    for key in ["gt_total", "pred_total", "tp", "fp", "fn", "idsw", "fragments"]:
        dst[key] += src[key]
    dst["ious"].extend(src["ious"])
    for key in ["pair_counts", "gt_id_dets", "pred_id_dets", "gt_id_matched"]:
        dst[key].update(src[key])
    return dst


def evaluate_sequence(dataset_root: str, split: str, tracker_dir: str, sequence_name: str, iou_thresh: float) -> dict:
    gt_path = os.path.join(dataset_root, split, sequence_name, "gt", "gt.txt")
    tracker_path = os.path.join(tracker_dir, f"{sequence_name}.txt")
    gt_frames = load_mot_boxes(gt_path, is_gt=True)
    pred_frames = load_mot_boxes(tracker_path, is_gt=False)
    frame_ids = sorted(set(gt_frames.keys()) | set(pred_frames.keys()))

    acc = empty_accumulator()
    last_pred_by_gt = {}
    was_tracked = defaultdict(bool)
    ever_tracked = defaultdict(bool)

    for frame_id in frame_ids:
        gt_boxes = gt_frames.get(frame_id, [])
        pred_boxes = pred_frames.get(frame_id, [])
        matches = match_frame(gt_boxes, pred_boxes, iou_thresh)
        matched_gt_indices = {gi for gi, _, _ in matches}

        acc["gt_total"] += len(gt_boxes)
        acc["pred_total"] += len(pred_boxes)
        acc["tp"] += len(matches)
        acc["fp"] += len(pred_boxes) - len(matches)
        acc["fn"] += len(gt_boxes) - len(matches)

        current_tracked_gt = set()
        for gt in gt_boxes:
            acc["gt_id_dets"][(sequence_name, gt["id"])] += 1
        for pred in pred_boxes:
            acc["pred_id_dets"][(sequence_name, pred["id"])] += 1

        for gi, pi, score in matches:
            gt_id = gt_boxes[gi]["id"]
            pred_id = pred_boxes[pi]["id"]
            gt_key = (sequence_name, gt_id)
            pred_key = (sequence_name, pred_id)
            acc["ious"].append(score)
            acc["pair_counts"][(gt_key, pred_key)] += 1
            acc["gt_id_matched"][gt_key] += 1
            current_tracked_gt.add(gt_key)

            if gt_key in last_pred_by_gt and last_pred_by_gt[gt_key] != pred_key:
                acc["idsw"] += 1
            last_pred_by_gt[gt_key] = pred_key

        for gt in gt_boxes:
            gt_key = (sequence_name, gt["id"])
            currently_tracked = gt_key in current_tracked_gt
            if currently_tracked and ever_tracked[gt_key] and not was_tracked[gt_key]:
                acc["fragments"] += 1
            if currently_tracked:
                ever_tracked[gt_key] = True
            was_tracked[gt_key] = currently_tracked

    acc["sequence"] = sequence_name
    acc["scene"] = scene_from_sequence(sequence_name)
    return acc


def solve_identity_metrics(acc: dict) -> tuple[int, int, int, float, float, float]:
    gt_ids = list(acc["gt_id_dets"].keys())
    pred_ids = list(acc["pred_id_dets"].keys())
    if not gt_ids or not pred_ids or not acc["pair_counts"]:
        idtp = 0
    else:
        gt_index = {key: idx for idx, key in enumerate(gt_ids)}
        pred_index = {key: idx for idx, key in enumerate(pred_ids)}
        counts = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.int64)
        for (gt_key, pred_key), value in acc["pair_counts"].items():
            counts[gt_index[gt_key], pred_index[pred_key]] = value
        row_idx, col_idx = linear_sum_assignment(-counts)
        idtp = int(counts[row_idx, col_idx].sum())

    idfp = int(acc["pred_total"] - idtp)
    idfn = int(acc["gt_total"] - idtp)
    idp = idtp / (idtp + idfp) if (idtp + idfp) > 0 else 0.0
    idr = idtp / (idtp + idfn) if (idtp + idfn) > 0 else 0.0
    idf1 = 2 * idp * idr / (idp + idr) if (idp + idr) > 0 else 0.0
    return idtp, idfp, idfn, idp, idr, idf1


def association_accuracy(acc: dict) -> float:
    if acc["tp"] == 0:
        return 0.0
    total = 0.0
    for (gt_key, pred_key), pair_count in acc["pair_counts"].items():
        denom = acc["gt_id_dets"][gt_key] + acc["pred_id_dets"][pred_key] - pair_count
        assoc = pair_count / denom if denom > 0 else 0.0
        total += assoc * pair_count
    return total / acc["tp"]


def finalize_metrics(acc: dict) -> dict:
    gt_total = int(acc["gt_total"])
    pred_total = int(acc["pred_total"])
    tp = int(acc["tp"])
    fp = int(acc["fp"])
    fn = int(acc["fn"])
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    mota = 1.0 - (fn + fp + acc["idsw"]) / gt_total if gt_total > 0 else 0.0
    motp = float(np.mean(acc["ious"])) if acc["ious"] else 0.0
    deta = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    assa = association_accuracy(acc)
    hota = math.sqrt(deta * assa) if deta > 0 and assa > 0 else 0.0
    idtp, idfp, idfn, idp, idr, idf1 = solve_identity_metrics(acc)

    mostly_tracked = mostly_lost = partially_tracked = 0
    for gt_key, total in acc["gt_id_dets"].items():
        matched = acc["gt_id_matched"][gt_key]
        ratio = matched / total if total > 0 else 0.0
        if ratio >= 0.8:
            mostly_tracked += 1
        elif ratio <= 0.2:
            mostly_lost += 1
        else:
            partially_tracked += 1

    return {
        "gt_dets": gt_total,
        "pred_dets": pred_total,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mota": mota,
        "motp": motp,
        "idf1": idf1,
        "idp": idp,
        "idr": idr,
        "idtp": idtp,
        "idfp": idfp,
        "idfn": idfn,
        "hota": hota,
        "deta": deta,
        "assa": assa,
        "id_switches": int(acc["idsw"]),
        "fragments": int(acc["fragments"]),
        "mostly_tracked": mostly_tracked,
        "partially_tracked": partially_tracked,
        "mostly_lost": mostly_lost,
        "num_gt_tracks": len(acc["gt_id_dets"]),
        "num_pred_tracks": len(acc["pred_id_dets"]),
    }


def write_csv(path: str, rows: list[dict], fieldnames: list[str]):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    seqmap_path = os.path.join(args.dataset_root, f"{args.split}_seqmap.txt")
    with open(seqmap_path, "r", encoding="utf-8") as f:
        sequence_names = [line.strip() for line in f if line.strip()]

    overall_acc = empty_accumulator()
    scene_accs = defaultdict(empty_accumulator)
    per_sequence_rows = []

    for sequence_name in sequence_names:
        seq_acc = evaluate_sequence(
            dataset_root=args.dataset_root,
            split=args.split,
            tracker_dir=args.tracker_dir,
            sequence_name=sequence_name,
            iou_thresh=args.iou_thresh,
        )
        merge_accumulator(overall_acc, seq_acc)
        merge_accumulator(scene_accs[seq_acc["scene"]], seq_acc)
        seq_metrics = finalize_metrics(seq_acc)
        seq_metrics["sequence"] = sequence_name
        seq_metrics["scene"] = seq_acc["scene"]
        per_sequence_rows.append(seq_metrics)

    scene_rows = []
    for scene, scene_acc in sorted(scene_accs.items()):
        scene_metrics = finalize_metrics(scene_acc)
        scene_metrics["scene"] = scene
        scene_metrics["num_sequences"] = sum(1 for row in per_sequence_rows if row["scene"] == scene)
        scene_rows.append(scene_metrics)

    summary = finalize_metrics(overall_acc)
    summary["iou_threshold"] = args.iou_thresh
    summary["num_sequences"] = len(sequence_names)
    summary["num_scenes"] = len(scene_rows)
    summary["metric_notes"] = {
        "mota": "CLEAR MOT style: 1 - (FN + FP + ID switches) / GT detections.",
        "idf1": "Global identity assignment over matched detections at the IoU threshold.",
        "hota": "HOTA at the configured IoU threshold, computed as sqrt(DetA * AssA).",
    }

    with open(os.path.join(args.output_dir, "tracking_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    fieldnames = [
        "sequence", "scene", "gt_dets", "pred_dets", "tp", "fp", "fn",
        "precision", "recall", "f1", "mota", "idf1", "hota", "motp", "deta", "assa",
        "idp", "idr", "idtp", "idfp", "idfn",
        "id_switches", "fragments", "mostly_tracked", "partially_tracked", "mostly_lost",
        "num_gt_tracks", "num_pred_tracks",
    ]
    write_csv(os.path.join(args.output_dir, "tracking_per_sequence.csv"), per_sequence_rows, fieldnames)
    scene_fieldnames = ["scene", "num_sequences"] + [name for name in fieldnames if name not in {"sequence", "scene"}]
    write_csv(os.path.join(args.output_dir, "tracking_per_scene.csv"), scene_rows, scene_fieldnames)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
