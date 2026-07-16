import os
import torch
import einops
from collections import defaultdict

from utils.nested_tensor import nested_tensor_from_tensor_list


def is_legal(annotation: dict):
    assert "id" in annotation, "Annotation must have 'id' field."
    assert "category" in annotation, "Annotation must have 'category' field."
    assert "bbox" in annotation, "Annotation must have 'bbox' field."
    assert "visibility" in annotation, "Annotation must have 'visibility' field."

    assert len(annotation["id"]) == len(annotation["category"]) \
           == len(annotation["bbox"]) == len(annotation["visibility"]), \
           "The length of 'id', 'category', 'bbox', 'visibility' must be the same."

    _id_unique = torch.unique(annotation["id"]).size(0) == annotation["id"].size(0)
    leq_300 = annotation["id"].shape[0] <= 300
    return len(annotation["id"]) > 0 and _id_unique and leq_300


def append_annotation(
        annotation: dict,
        obj_id: int,
        category: int,
        bbox: list,
        visibility: float,
        action: int = -1,
):
    annotation["id"] = torch.cat([
        annotation["id"],
        torch.tensor([obj_id], dtype=torch.int64)
    ])
    annotation["category"] = torch.cat([
        annotation["category"],
        torch.tensor([category], dtype=torch.int64)
    ])
    annotation["bbox"] = torch.cat([
        annotation["bbox"],
        torch.tensor([bbox], dtype=torch.float32)
    ])
    annotation["visibility"] = torch.cat([
        annotation["visibility"],
        torch.tensor([visibility], dtype=torch.float32)
    ])
    if "action" in annotation:
        annotation["action"] = torch.cat([
            annotation["action"],
            torch.tensor([action], dtype=torch.int64)
        ])
    return annotation


def load_mot_annotations(gt_path: str, seq_len: int,
                         image_width: int | None = None,
                         image_height: int | None = None,
                         bird_action_labels: dict = None,
                         darklabel_class_map: dict = None):
    """
    Load MOT format annotations from gt.txt file.
    Format: frame_id, track_id, x, y, w, h, conf, class, visibility
    
    Args:
        gt_path: Path to gt.txt file
        seq_len: Number of frames in the sequence
        bird_action_labels: Optional dict {bird_id: action_class_idx} from darklabel
        darklabel_class_map: Optional dict {darklabel_class_id: action_class_idx}
    """
    annotations = []
    frame_annotations = defaultdict(list)
    
    skipped_invalid_boxes = 0
    with open(gt_path, "r") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 6:
                parts = line.split()
            if len(parts) < 6:
                continue
            frame_id = int(float(parts[0])) - 1  # Convert to 0-indexed
            if frame_id < 0 or frame_id >= seq_len:
                continue
            track_id = int(float(parts[1]))
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            visibility = float(parts[8]) if len(parts) > 8 else 1.0
            if image_width is not None and image_height is not None:
                x1 = max(0.0, x)
                y1 = max(0.0, y)
                x2 = min(float(image_width), x + w)
                y2 = min(float(image_height), y + h)
                x, y, w, h = x1, y1, x2 - x1, y2 - y1
            if w <= 1.0 or h <= 1.0:
                skipped_invalid_boxes += 1
                continue
            
            # Look up per-bird action label
            action = -1  # default: unknown
            if bird_action_labels is not None and track_id in bird_action_labels:
                action = bird_action_labels[track_id]
            
            frame_annotations[frame_id].append({
                "id": track_id,
                "bbox": [x, y, w, h],
                "visibility": visibility,
                "category": 0,  # Single class (bird), index 0
                "action": action,
            })
    
    if skipped_invalid_boxes > 0:
        print(f"[WARNING] Skipped {skipped_invalid_boxes} invalid boxes in {gt_path}")

    # Convert to list format
    for frame_idx in range(seq_len):
        if frame_idx in frame_annotations:
            anns = frame_annotations[frame_idx]
            annotation = {
                "id": torch.tensor([ann["id"] for ann in anns], dtype=torch.int64),
                "category": torch.tensor([ann["category"] for ann in anns], dtype=torch.int64),
                "bbox": torch.tensor([ann["bbox"] for ann in anns], dtype=torch.float32),
                "visibility": torch.tensor([ann["visibility"] for ann in anns], dtype=torch.float32),
                "action": torch.tensor([ann["action"] for ann in anns], dtype=torch.int64),
                "is_legal": is_legal({
                    "id": torch.tensor([ann["id"] for ann in anns], dtype=torch.int64),
                    "category": torch.tensor([ann["category"] for ann in anns], dtype=torch.int64),
                    "bbox": torch.tensor([ann["bbox"] for ann in anns], dtype=torch.float32),
                    "visibility": torch.tensor([ann["visibility"] for ann in anns], dtype=torch.float32),
                }),
            }
        else:
            annotation = {
                "id": torch.tensor([], dtype=torch.int64),
                "category": torch.tensor([], dtype=torch.int64),
                "bbox": torch.tensor([], dtype=torch.float32).reshape(0, 4),
                "visibility": torch.tensor([], dtype=torch.float32),
                "action": torch.tensor([], dtype=torch.int64),
                "is_legal": torch.tensor(False, dtype=torch.bool),
            }
        annotations.append(annotation)
    
    return annotations


def collate_fn(batch):
    images, annotations, metas = zip(*batch)    # (B, T, ...)
    _B = len(batch)
    _T = len(images[0])
    images_list = [clip[_] for clip in images for _ in range(len(clip))]
    size_divisibility = metas[0][0]["size_divisibility"]
    nested_tensor = nested_tensor_from_tensor_list(images_list, size_divisibility=size_divisibility)
    # Reshape the nested tensor:
    nested_tensor.tensors = einops.rearrange(
        nested_tensor.tensors, "(b t) c h w -> b t c h w", b=_B, t=_T
    )
    nested_tensor.mask = einops.rearrange(
        nested_tensor.mask, "(b t) h w -> b t h w", b=_B, t=_T
    )
    # Pre-padding the annotations:
    max_N = max(annotation[0]["trajectory_id_labels"].shape[-1] for annotation in annotations)
    # Padding the ID annotations:
    for b in range(len(annotations)):
        for t in range(len(annotations[b])):
            _G, _, _N = annotations[b][t]["trajectory_id_labels"].shape
            if _N < max_N:
                annotations[b][t]["trajectory_id_labels"] = torch.cat([
                    annotations[b][t]["trajectory_id_labels"],
                    - torch.ones((_G, 1, max_N - _N), dtype=torch.int64)
                ], dim=-1)
                annotations[b][t]["trajectory_id_masks"] = torch.cat([
                    annotations[b][t]["trajectory_id_masks"],
                    torch.ones((_G, 1, max_N - _N), dtype=torch.bool)
                ], dim=-1)
                annotations[b][t]["trajectory_ann_idxs"] = torch.cat([
                    annotations[b][t]["trajectory_ann_idxs"],
                    - torch.ones((_G, 1, max_N - _N), dtype=torch.int64)
                ], dim=-1)
                annotations[b][t]["trajectory_times"] = torch.cat([
                    annotations[b][t]["trajectory_times"],
                    t * torch.ones((_G, 1, max_N - _N), dtype=torch.int64)
                ], dim=-1)
                annotations[b][t]["unknown_id_labels"] = torch.cat([
                    annotations[b][t]["unknown_id_labels"],
                    - torch.ones((_G, 1, max_N - _N), dtype=torch.int64)
                ], dim=-1)
                annotations[b][t]["unknown_id_masks"] = torch.cat([
                    annotations[b][t]["unknown_id_masks"],
                    torch.ones((_G, 1, max_N - _N), dtype=torch.bool)
                ], dim=-1)
                annotations[b][t]["unknown_ann_idxs"] = torch.cat([
                    annotations[b][t]["unknown_ann_idxs"],
                    - torch.ones((_G, 1, max_N - _N), dtype=torch.int64)
                ], dim=-1)
                annotations[b][t]["unknown_times"] = torch.cat([
                    annotations[b][t]["unknown_times"],
                    t * torch.ones((_G, 1, max_N - _N), dtype=torch.int64)
                ], dim=-1)
            pass
    return {
        "images": nested_tensor,
        "annotations": annotations,
        "metas": metas,
    }
