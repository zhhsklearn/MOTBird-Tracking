import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def parse_args():
    parser = argparse.ArgumentParser("Render tracking case-study visualizations for selected scenarios.")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--tracker-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--iou-thresh", type=float, default=0.5)
    parser.add_argument("--cases-per-category", type=int, default=6)
    return parser.parse_args()


def scene_from_sequence(sequence_name: str) -> str:
    return sequence_name.split("_")[0].lower()


def load_seqmap(dataset_root: Path, split: str) -> list[str]:
    with open(dataset_root / f"{split}_seqmap.txt", "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_mot(path: Path, is_gt=False) -> dict[int, list[dict]]:
    frames = defaultdict(list)
    if not path.is_file():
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
            if is_gt and len(parts) >= 7 and float(parts[6]) <= 0:
                continue
            frame = int(float(parts[0]))
            obj_id = int(float(parts[1]))
            x, y, w, h = [float(v) for v in parts[2:6]]
            if w <= 0 or h <= 0:
                continue
            frames[frame].append({"id": obj_id, "bbox": [x, y, x + w, y + h]})
    return frames


def iou_matrix(gt_boxes, pred_boxes):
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


def match_frame(gt_boxes, pred_boxes, iou_thresh):
    if not gt_boxes or not pred_boxes:
        return []
    scores = iou_matrix(gt_boxes, pred_boxes)
    rows, cols = linear_sum_assignment(1.0 - scores)
    matches = []
    for gi, pi in zip(rows, cols):
        score = float(scores[gi, pi])
        if score >= iou_thresh:
            matches.append((int(gi), int(pi), score))
    return matches


def frame_metrics(sequence_name, frame, gt_boxes, pred_boxes, matches):
    tp = len(matches)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    ious = [score for _, _, score in matches]
    return {
        "sequence": sequence_name,
        "frame": frame,
        "scene": scene_from_sequence(sequence_name),
        "gt_count": len(gt_boxes),
        "pred_count": len(pred_boxes),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "error_count": fp + fn,
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
    }


def draw_case(image, gt_boxes, pred_boxes, matches, title):
    matched_gt = {gi for gi, _, _ in matches}
    matched_pred = {pi for _, pi, _ in matches}
    for idx, box in enumerate(gt_boxes):
        x1, y1, x2, y2 = [int(round(v)) for v in box["bbox"]]
        color = (30, 210, 30) if idx in matched_gt else (0, 90, 255)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, f"GT {box['id']}", (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    for idx, box in enumerate(pred_boxes):
        x1, y1, x2, y2 = [int(round(v)) for v in box["bbox"]]
        color = (255, 190, 20) if idx in matched_pred else (20, 20, 230)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, f"PR {box['id']}", (x1, min(image.shape[0] - 8, y2 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    cv2.rectangle(image, (0, 0), (image.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(image, title, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    return image


def classify_categories(metric):
    scene = metric["scene"]
    categories = []
    if scene in {"feeding", "fighting", "courtship", "mating"} and metric["gt_count"] >= 2:
        categories.append("occlusion_dense_interaction")
    if scene in {"fighting", "feeding"} and metric["gt_count"] >= 2:
        categories.append("dense_interaction")
    if scene == "fly":
        categories.append("fast_flight")
    if metric["error_count"] >= 2 or metric["mean_iou"] < 0.5:
        categories.append("failure_cases")
    return categories


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    tracker_dir = Path(args.tracker_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    candidates = defaultdict(list)
    sequence_names = load_seqmap(dataset_root, args.split)
    for sequence_name in sequence_names:
        gt = load_mot(dataset_root / args.split / sequence_name / "gt" / "gt.txt", is_gt=True)
        pred = load_mot(tracker_dir / f"{sequence_name}.txt", is_gt=False)
        for frame in sorted(set(gt.keys()) | set(pred.keys())):
            gt_boxes = gt.get(frame, [])
            pred_boxes = pred.get(frame, [])
            matches = match_frame(gt_boxes, pred_boxes, args.iou_thresh)
            metric = frame_metrics(sequence_name, frame, gt_boxes, pred_boxes, matches)
            metric["_score"] = metric["error_count"] * 10 + metric["gt_count"] + metric["pred_count"] - metric["mean_iou"]
            for category in classify_categories(metric):
                candidates[category].append(metric)

    rendered = []
    for category, rows in candidates.items():
        rows.sort(key=lambda row: row["_score"], reverse=True)
        category_dir = output_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)
        used_sequences = set()
        selected = []
        for row in rows:
            if len(selected) >= args.cases_per_category:
                break
            key = (row["sequence"], row["frame"])
            if key in used_sequences:
                continue
            used_sequences.add(key)
            selected.append(row)

        for row in selected:
            image_path = dataset_root / args.split / row["sequence"] / "img1" / f"{row['frame']:06d}.jpg"
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            gt = load_mot(dataset_root / args.split / row["sequence"] / "gt" / "gt.txt", is_gt=True)
            pred = load_mot(tracker_dir / f"{row['sequence']}.txt", is_gt=False)
            gt_boxes = gt.get(row["frame"], [])
            pred_boxes = pred.get(row["frame"], [])
            matches = match_frame(gt_boxes, pred_boxes, args.iou_thresh)
            title = (
                f"{category} | {row['sequence']} #{row['frame']} "
                f"TP={row['tp']} FP={row['fp']} FN={row['fn']} IoU={row['mean_iou']:.2f}"
            )
            out_image = draw_case(image, gt_boxes, pred_boxes, matches, title)
            out_path = category_dir / f"{row['sequence']}_{row['frame']:06d}.jpg"
            cv2.imwrite(str(out_path), out_image)
            row = dict(row)
            row.pop("_score", None)
            row["category"] = category
            row["image_path"] = str(out_path)
            rendered.append(row)

    manifest = {
        "dataset_root": str(dataset_root),
        "split": args.split,
        "tracker_dir": str(tracker_dir),
        "output_dir": str(output_dir),
        "cases": rendered,
    }
    with open(output_dir / "case_studies_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    with open(output_dir / "case_studies_manifest.csv", "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "category", "sequence", "frame", "scene", "gt_count", "pred_count",
            "tp", "fp", "fn", "error_count", "mean_iou", "image_path",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rendered)
    print(json.dumps({
        "output_dir": str(output_dir),
        "num_cases": len(rendered),
        "categories": sorted(set(row["category"] for row in rendered)),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
