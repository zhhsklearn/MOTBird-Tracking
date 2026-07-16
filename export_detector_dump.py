import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.state import PartialState
from torch.utils.data import DataLoader

from configs.util import load_super_config
from data.joint_dataset import resolve_dataset_class
from data.seq_dataset import SeqDataset
from models.misc import load_checkpoint
from models.mot_bird import build as build_mot_bird
from utils.box_ops import box_cxcywh_to_xywh
from utils.misc import yaml_to_dict


def parse_args():
    parser = argparse.ArgumentParser("Export raw detector outputs for same-detector tracking baselines.")
    parser.add_argument("--config-path", default="./configs/r50_deformable_detr_mot_bird_bft.yaml")
    parser.add_argument("--super-config-path")
    parser.add_argument("--data-root")
    parser.add_argument("--inference-model")
    parser.add_argument("--inference-dataset")
    parser.add_argument("--inference-split")
    parser.add_argument("--sequence-name", help="Optional single sequence to export.")
    parser.add_argument("--inference-max-longer", type=int)
    parser.add_argument("--inference-dtype")
    parser.add_argument("--det-thresh", type=float)
    parser.add_argument("--area-thresh", type=int)
    parser.add_argument("--use-previous-checkpoint")
    parser.add_argument(
        "--dump-output-dir",
        required=True,
        help="Directory where per-sequence detector dumps will be written.",
    )
    parser.add_argument(
        "--dump-min-score",
        type=float,
        default=None,
        help="Optional detector score threshold. Defaults to DET_THRESH from the config.",
    )
    parser.add_argument(
        "--dump-include-features",
        type=str,
        default="True",
        help="Whether to store 256-D DETR query embeddings for DeepSORT-style baselines.",
    )
    parser.add_argument(
        "--skip-existing-dump",
        type=str,
        default="True",
        help="Skip a sequence when its .npz dump already exists.",
    )
    return parser.parse_args()


def str_to_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def build_config(args):
    config = yaml_to_dict(args.config_path)
    if args.super_config_path is not None:
        config = load_super_config(config, args.super_config_path)
    else:
        config = load_super_config(config, config["SUPER_CONFIG_PATH"])
    overrides = {
        "DATA_ROOT": args.data_root,
        "INFERENCE_MODEL": args.inference_model,
        "INFERENCE_DATASET": args.inference_dataset,
        "INFERENCE_SPLIT": args.inference_split,
        "INFERENCE_MAX_LONGER": args.inference_max_longer,
        "INFERENCE_DTYPE": args.inference_dtype,
        "DET_THRESH": args.det_thresh,
        "AREA_THRESH": args.area_thresh,
        "USE_PREVIOUS_CHECKPOINT": args.use_previous_checkpoint,
        "SEQUENCE_NAME": args.sequence_name,
    }
    for key, value in overrides.items():
        if value is None:
            continue
        if value == "True":
            value = True
        elif value == "False":
            value = False
        config[key] = value
    return config


def load_inference_model(config):
    model, _ = build_mot_bird(config=config)
    if not config.get("USE_PREVIOUS_CHECKPOINT", False):
        load_checkpoint(model, path=config["INFERENCE_MODEL"])
    else:
        from models.misc import load_previous_checkpoint

        load_previous_checkpoint(model, path=config["INFERENCE_MODEL"])
    return model


def get_scores_categories(logits):
    scores = logits.sigmoid()
    return torch.max(scores, dim=-1)


@torch.no_grad()
def dump_one_sequence(
    model,
    sequence_loader,
    sequence_hw,
    min_score,
    area_thresh,
    include_features,
    dtype,
):
    rows = []
    feature_rows = []
    query_rows = []
    bbox_unnorm = torch.tensor(
        [sequence_hw[1], sequence_hw[0], sequence_hw[1], sequence_hw[0]],
        dtype=dtype,
        device=next(model.parameters()).device,
    )

    begin_time = None
    for frame_idx, (image, image_path) in enumerate(sequence_loader, start=1):
        if frame_idx == 11:
            begin_time = time.time()

        image.tensors = image.tensors.cuda()
        image.mask = image.mask.cuda()
        detr_out = model(frames=image, part="detr")

        logits = detr_out["pred_logits"][0]
        boxes = detr_out["pred_boxes"][0]
        output_embeds = detr_out["outputs"][0]
        scores, categories = get_scores_categories(logits=logits)
        areas = boxes[:, 2] * bbox_unnorm[2] * boxes[:, 3] * bbox_unnorm[3]
        keep = (scores > min_score) & (areas > area_thresh)

        if keep.sum().item() == 0:
            continue

        kept_indices = torch.nonzero(keep, as_tuple=False).flatten()
        kept_scores = scores[kept_indices]
        kept_categories = categories[kept_indices]
        kept_boxes = box_cxcywh_to_xywh(boxes[kept_indices]) * bbox_unnorm
        kept_boxes = kept_boxes.detach().float().cpu().numpy()
        kept_scores = kept_scores.detach().float().cpu().numpy()
        kept_categories = kept_categories.detach().cpu().numpy()
        kept_indices_np = kept_indices.detach().cpu().numpy()

        for local_idx in range(len(kept_indices_np)):
            x, y, w, h = kept_boxes[local_idx]
            rows.append([
                frame_idx,
                x,
                y,
                w,
                h,
                kept_scores[local_idx],
                kept_categories[local_idx],
                kept_indices_np[local_idx],
            ])

        if include_features:
            feature_rows.append(output_embeds[kept_indices].detach().float().cpu().numpy())
            query_rows.append(kept_indices_np)

    if rows:
        detections = np.asarray(rows, dtype=np.float32)
    else:
        detections = np.zeros((0, 8), dtype=np.float32)

    if include_features and feature_rows:
        features = np.concatenate(feature_rows, axis=0).astype(np.float32)
        feature_query_indices = np.concatenate(query_rows, axis=0).astype(np.int64)
    else:
        features = np.zeros((len(detections), 0), dtype=np.float32)
        feature_query_indices = detections[:, 7].astype(np.int64) if len(detections) else np.zeros((0,), dtype=np.int64)

    if begin_time is None:
        fps = 0.0
    else:
        fps = (len(sequence_loader) - 10) / max(time.time() - begin_time, 1e-6)
    return detections, features, feature_query_indices, fps


def export_detector_dump(config, dump_output_dir, dump_min_score, include_features, skip_existing):
    accelerator = Accelerator()
    state = PartialState()
    model = load_inference_model(config=config)
    model = accelerator.prepare(model)
    model.eval()

    dtype_name = config.get("INFERENCE_DTYPE", "FP32")
    match dtype_name:
        case "FP32":
            dtype = torch.float32
        case "FP16":
            dtype = torch.float16
        case _:
            raise ValueError(f"Unknown dtype '{dtype_name}'.")

    dataset_class = resolve_dataset_class(config["DATA_ROOT"], config["INFERENCE_DATASET"])
    inference_dataset = dataset_class(
        data_root=config["DATA_ROOT"],
        sub_dir=config["INFERENCE_DATASET"],
        split=config["INFERENCE_SPLIT"],
        load_annotation=False,
    )
    sequence_names = sorted(inference_dataset.sequence_infos.keys())
    if config.get("SEQUENCE_NAME"):
        wanted = config["SEQUENCE_NAME"]
        if wanted not in inference_dataset.sequence_infos:
            raise KeyError(f"Sequence '{wanted}' not found in split {config['INFERENCE_SPLIT']}")
        sequence_names = [wanted]
    selected_sequence_names = []
    for index, sequence_name in enumerate(sequence_names):
        if index % state.num_processes == state.process_index:
            selected_sequence_names.append(sequence_name)

    dump_dir = Path(dump_output_dir)
    if state.is_main_process:
        dump_dir.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()

    min_score = config["DET_THRESH"] if dump_min_score is None else dump_min_score
    area_thresh = config.get("AREA_THRESH", 0)
    metadata_rows = []

    for sequence_name in selected_sequence_names:
        output_path = dump_dir / f"{sequence_name}.npz"
        if skip_existing and output_path.exists():
            print(f"[SKIP] {sequence_name}: {output_path}", flush=True)
            continue

        sequence_dataset = SeqDataset(
            seq_info=inference_dataset.sequence_infos[sequence_name],
            image_paths=inference_dataset.image_paths[sequence_name],
            max_longer=config["INFERENCE_MAX_LONGER"],
            size_divisibility=config.get("SIZE_DIVISIBILITY", 0),
            dtype=dtype,
        )
        sequence_loader = DataLoader(
            dataset=sequence_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
            collate_fn=lambda x: x[0],
        )
        detections, features, query_indices, fps = dump_one_sequence(
            model=model,
            sequence_loader=sequence_loader,
            sequence_hw=sequence_dataset.seq_hw(),
            min_score=min_score,
            area_thresh=area_thresh,
            include_features=include_features,
            dtype=dtype,
        )
        np.savez_compressed(
            output_path,
            detections=detections,
            features=features,
            query_indices=query_indices,
            columns=np.asarray(["frame", "x", "y", "w", "h", "score", "category", "query_index"]),
            image_hw=np.asarray(sequence_dataset.seq_hw(), dtype=np.int64),
        )
        metadata_rows.append({
            "sequence": sequence_name,
            "frames": len(sequence_loader),
            "detections": int(len(detections)),
            "feature_dim": int(features.shape[1]) if features.ndim == 2 else 0,
            "fps": fps,
            "path": str(output_path),
        })
        print(f"[DONE] {sequence_name}: detections={len(detections)} fps={fps:.2f}", flush=True)

    accelerator.wait_for_everyone()
    if state.is_main_process:
        all_rows = []
        for path in sorted(dump_dir.glob("*.npz")):
            with np.load(path, allow_pickle=False) as data:
                detections = data["detections"]
                features = data["features"]
                image_hw = data["image_hw"]
            all_rows.append({
                "sequence": path.stem,
                "detections": int(len(detections)),
                "feature_dim": int(features.shape[1]) if features.ndim == 2 else 0,
                "height": int(image_hw[0]),
                "width": int(image_hw[1]),
                "path": str(path),
            })

        metadata = {
            "inference_model": config["INFERENCE_MODEL"],
            "dataset": config["INFERENCE_DATASET"],
            "split": config["INFERENCE_SPLIT"],
            "det_thresh": min_score,
            "area_thresh": area_thresh,
            "include_features": include_features,
            "num_sequences": len(all_rows),
            "num_detections": int(sum(row["detections"] for row in all_rows)),
            "columns": ["frame", "x", "y", "w", "h", "score", "category", "query_index"],
            "sequences": all_rows,
        }
        with open(dump_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


def main():
    args = parse_args()
    include_features = str_to_bool(args.dump_include_features)
    skip_existing = str_to_bool(args.skip_existing_dump)
    config = build_config(args)
    export_detector_dump(
        config=config,
        dump_output_dir=args.dump_output_dir,
        dump_min_score=args.dump_min_score,
        include_features=include_features,
        skip_existing=skip_existing,
    )


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    main()
