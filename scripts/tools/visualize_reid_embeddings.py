import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader

try:
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA
except ImportError:
    TSNE = None
    PCA = None

from configs.util import load_super_config
from data.joint_dataset import resolve_dataset_class
from data.seq_dataset import SeqDataset
from models.misc import load_checkpoint, get_model
from models.mot_bird import build as build_mot_bird
from utils.box_ops import box_cxcywh_to_xywh
from utils.misc import yaml_to_dict


def parse_args():
    parser = argparse.ArgumentParser("Visualize explicit ReID embeddings with t-SNE/PCA.")
    parser.add_argument("--config-path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root", default="./datasets")
    parser.add_argument("--dataset", default="BIRD_DARKLABEL")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-sequences", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--det-thresh", type=float, default=None)
    parser.add_argument("--match-iou-thresh", type=float, default=0.5)
    return parser.parse_args()


def load_config(path: str):
    config = yaml_to_dict(path)
    return load_super_config(config, config["SUPER_CONFIG_PATH"])


def load_gt(gt_path: Path):
    frames = defaultdict(list)
    with open(gt_path, "r", encoding="utf-8", errors="ignore") as f:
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
            obj_id = int(float(parts[1]))
            x, y, w, h = [float(v) for v in parts[2:6]]
            if w <= 1 or h <= 1:
                continue
            frames[frame].append((obj_id, np.asarray([x, y, x + w, y + h], dtype=np.float32)))
    return frames


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def collect_embeddings(args, config):
    accelerator = Accelerator()
    model, _ = build_mot_bird(config=config)
    load_checkpoint(model, path=args.checkpoint, strict=not config.get("ALLOW_PARTIAL_RESUME", False))
    model = accelerator.prepare(model)
    model.eval()
    reid_head = getattr(get_model(model), "reid_head", None)
    if reid_head is None:
        raise RuntimeError("The configured model has no ReID head. Use a USE_REID_HEAD=True config/checkpoint.")

    dataset_class = resolve_dataset_class(config["DATA_ROOT"], args.dataset)
    inference_dataset = dataset_class(
        data_root=config["DATA_ROOT"],
        sub_dir=args.dataset,
        split=args.split,
        load_annotation=False,
    )
    sequence_names = sorted(inference_dataset.sequence_infos.keys())[:args.max_sequences]
    min_score = config["DET_THRESH"] if args.det_thresh is None else args.det_thresh

    embeddings = []
    labels = []
    rows = []
    with torch.no_grad():
        for sequence_name in sequence_names:
            gt = load_gt(Path(config["DATA_ROOT"]) / args.dataset / args.split / sequence_name / "gt" / "gt.txt")
            seq_dataset = SeqDataset(
                seq_info=inference_dataset.sequence_infos[sequence_name],
                image_paths=inference_dataset.image_paths[sequence_name],
                max_longer=config["INFERENCE_MAX_LONGER"],
                size_divisibility=config.get("SIZE_DIVISIBILITY", 0),
                dtype=torch.float32,
            )
            bbox_unnorm = torch.tensor(
                [seq_dataset.seq_hw()[1], seq_dataset.seq_hw()[0], seq_dataset.seq_hw()[1], seq_dataset.seq_hw()[0]],
                dtype=torch.float32,
                device=next(model.parameters()).device,
            )
            loader = DataLoader(seq_dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=lambda x: x[0])
            for frame_idx, (image, _) in enumerate(loader, start=1):
                image.tensors = image.tensors.cuda()
                image.mask = image.mask.cuda()
                detr_out = model(frames=image, part="detr")
                logits = detr_out["pred_logits"][0]
                boxes = detr_out["pred_boxes"][0]
                output_embeds = detr_out["outputs"][0]
                scores = logits.sigmoid().max(dim=-1).values
                keep = scores > min_score
                if keep.sum().item() == 0 or frame_idx not in gt:
                    continue
                kept_boxes = box_cxcywh_to_xywh(boxes[keep]) * bbox_unnorm
                kept_xyxy = kept_boxes.detach().float().cpu().numpy()
                kept_xyxy[:, 2] = kept_xyxy[:, 0] + kept_xyxy[:, 2]
                kept_xyxy[:, 3] = kept_xyxy[:, 1] + kept_xyxy[:, 3]
                gt_ids = [item[0] for item in gt[frame_idx]]
                gt_boxes = [item[1] for item in gt[frame_idx]]
                ious = iou_matrix(gt_boxes, kept_xyxy)
                if ious.size == 0:
                    continue
                best_gt = ious.argmax(axis=0)
                best_iou = ious.max(axis=0)
                reid_embeddings = reid_head.forward_features(output_embeds[keep])
                reid_embeddings = reid_embeddings.detach().float().cpu().numpy()
                kept_scores = scores[keep].detach().float().cpu().numpy()
                for det_idx in range(len(kept_scores)):
                    if best_iou[det_idx] < args.match_iou_thresh:
                        continue
                    label = f"{sequence_name}:{gt_ids[int(best_gt[det_idx])]}"
                    embeddings.append(reid_embeddings[det_idx])
                    labels.append(label)
                    rows.append({
                        "sequence": sequence_name,
                        "frame": frame_idx,
                        "gt_id": gt_ids[int(best_gt[det_idx])],
                        "score": float(kept_scores[det_idx]),
                        "iou": float(best_iou[det_idx]),
                    })
                    if len(embeddings) >= args.max_samples:
                        return np.asarray(embeddings, dtype=np.float32), labels, rows
    return np.asarray(embeddings, dtype=np.float32), labels, rows


def reduce_embeddings(embeddings: np.ndarray):
    if len(embeddings) < 3:
        return np.zeros((len(embeddings), 2), dtype=np.float32), "none"
    if PCA is None:
        centered = embeddings - embeddings.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        return centered @ vt[:2].T, "numpy_pca"
    if len(embeddings) < 30 or TSNE is None:
        return PCA(n_components=2).fit_transform(embeddings), "pca"
    perplexity = min(30, max(5, len(embeddings) // 10))
    return TSNE(n_components=2, init="pca", learning_rate="auto", perplexity=perplexity).fit_transform(embeddings), "tsne"


def plot(points: np.ndarray, labels: list[str], output_path: Path):
    unique_labels = sorted(set(labels))
    top_labels = unique_labels[:20]
    plt.figure(figsize=(10, 8), dpi=160)
    for label in top_labels:
        mask = np.asarray([item == label for item in labels])
        plt.scatter(points[mask, 0], points[mask, 1], s=10, label=label, alpha=0.75)
    other_mask = np.asarray([item not in top_labels for item in labels])
    if other_mask.any():
        plt.scatter(points[other_mask, 0], points[other_mask, 1], s=6, c="#999999", alpha=0.35, label="other")
    plt.xticks([])
    plt.yticks([])
    plt.legend(fontsize=6, markerscale=2, loc="best", frameon=False)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main():
    args = parse_args()
    config = load_config(args.config_path)
    config["DATA_ROOT"] = args.dataset_root
    config["INFERENCE_MODEL"] = args.checkpoint
    config["INFERENCE_DATASET"] = args.dataset
    config["INFERENCE_SPLIT"] = args.split

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    embeddings, labels, rows = collect_embeddings(args=args, config=config)
    if len(embeddings) == 0:
        raise RuntimeError("No matched ReID embeddings were collected.")
    points, method = reduce_embeddings(embeddings)
    plot(points=points, labels=labels, output_path=output_dir / "reid_embedding_visualization.png")
    np.savez_compressed(output_dir / "reid_embeddings.npz", embeddings=embeddings, points=points, labels=np.asarray(labels))

    with open(output_dir / "reid_embedding_samples.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sequence", "frame", "gt_id", "score", "iou"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "num_samples": len(labels),
        "num_tracks": len(set(labels)),
        "method": method,
        "figure": str(output_dir / "reid_embedding_visualization.png"),
        "samples": str(output_dir / "reid_embedding_samples.csv"),
    }
    with open(output_dir / "reid_embedding_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
