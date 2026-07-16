import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader

from configs.util import load_super_config
from data.joint_dataset import resolve_dataset_class
from data.seq_dataset import SeqDataset
from models.misc import load_checkpoint
from models.mot_bird import build as build_mot_bird
from models.runtime_tracker import RuntimeTracker
from utils.misc import yaml_to_dict


def parse_args():
    parser = argparse.ArgumentParser("Profile FPS, parameters, memory, and per-frame latency.")
    parser.add_argument("--config-path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root", default="./datasets")
    parser.add_argument("--dataset", default="BIRD_DARKLABEL")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--max-sequences", type=int, default=10)
    parser.add_argument("--max-frames-per-sequence", type=int, default=200)
    return parser.parse_args()


def load_config(path: str):
    config = yaml_to_dict(path)
    return load_super_config(config, config["SUPER_CONFIG_PATH"])


def main():
    args = parse_args()
    config = load_config(args.config_path)
    config["DATA_ROOT"] = args.dataset_root
    config["INFERENCE_MODEL"] = args.checkpoint
    config["INFERENCE_DATASET"] = args.dataset
    config["INFERENCE_SPLIT"] = args.split

    accelerator = Accelerator()
    model, _ = build_mot_bird(config=config)
    load_checkpoint(model, path=args.checkpoint, strict=not config.get("ALLOW_PARTIAL_RESUME", False))
    model = accelerator.prepare(model)
    model.eval()

    param_total = sum(p.numel() for p in model.parameters())
    param_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    dataset_class = resolve_dataset_class(config["DATA_ROOT"], args.dataset)
    inference_dataset = dataset_class(
        data_root=config["DATA_ROOT"],
        sub_dir=args.dataset,
        split=args.split,
        load_annotation=False,
    )
    sequence_names = sorted(inference_dataset.sequence_infos.keys())[:args.max_sequences]

    records = []
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for sequence_name in sequence_names:
            seq_dataset = SeqDataset(
                seq_info=inference_dataset.sequence_infos[sequence_name],
                image_paths=inference_dataset.image_paths[sequence_name][:args.max_frames_per_sequence],
                max_longer=config["INFERENCE_MAX_LONGER"],
                size_divisibility=config.get("SIZE_DIVISIBILITY", 0),
                dtype=torch.float32,
            )
            seq_loader = DataLoader(seq_dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=lambda x: x[0])
            tracker = RuntimeTracker(
                model=model,
                sequence_hw=seq_dataset.seq_hw(),
                use_sigmoid=config.get("USE_FOCAL_LOSS", False),
                assignment_protocol=config.get("ASSIGNMENT_PROTOCOL", "hungarian"),
                miss_tolerance=config["MISS_TOLERANCE"],
                det_thresh=config["DET_THRESH"],
                newborn_thresh=config["NEWBORN_THRESH"],
                id_thresh=config["ID_THRESH"],
                area_thresh=config.get("AREA_THRESH", 0),
                only_detr=config["INFERENCE_ONLY_DETR"] if config["INFERENCE_ONLY_DETR"] is not None else config["ONLY_DETR"],
                dtype=torch.float32,
                use_association_fusion=config.get("USE_ASSOCIATION_FUSION", False),
                assoc_use_reid=config.get("ASSOC_USE_REID", True),
                assoc_use_motion=config.get("ASSOC_USE_MOTION", True),
                assoc_use_iou=config.get("ASSOC_USE_IOU", True),
                assoc_use_lost_memory=config.get("ASSOC_USE_LOST_MEMORY", True),
                assoc_id_weight=config.get("ASSOC_ID_WEIGHT", 1.0),
                assoc_reid_weight=config.get("ASSOC_REID_WEIGHT", 0.6),
                assoc_motion_weight=config.get("ASSOC_MOTION_WEIGHT", 0.5),
                assoc_iou_weight=config.get("ASSOC_IOU_WEIGHT", 0.2),
                assoc_motion_sigma=config.get("ASSOC_MOTION_SIGMA", 0.15),
                assoc_lost_thresh=config.get("ASSOC_LOST_THRESH", 0.45),
                assoc_lost_memory=config.get("ASSOC_LOST_MEMORY", 40),
                assoc_motion_ema=config.get("ASSOC_MOTION_EMA", 0.7),
            )
            latencies = []
            for frame_idx, (image, _) in enumerate(seq_loader):
                image.tensors = image.tensors.cuda()
                image.mask = image.mask.cuda()
                torch.cuda.synchronize()
                start = time.perf_counter()
                tracker.update(image=image)
                torch.cuda.synchronize()
                if frame_idx >= 10:
                    latencies.append(time.perf_counter() - start)
            if latencies:
                records.append({
                    "sequence": sequence_name,
                    "frames": len(latencies),
                    "fps": len(latencies) / sum(latencies),
                    "latency_ms": 1000.0 * sum(latencies) / len(latencies),
                })

    total_frames = sum(row["frames"] for row in records)
    total_time = sum(row["frames"] * row["latency_ms"] / 1000.0 for row in records)
    summary = {
        "checkpoint": args.checkpoint,
        "config_path": args.config_path,
        "dataset": args.dataset,
        "split": args.split,
        "num_sequences": len(records),
        "params_total": param_total,
        "params_trainable": param_trainable,
        "peak_cuda_mem_mb": torch.cuda.max_memory_allocated() / 1024 / 1024,
        "fps": total_frames / max(total_time, 1e-9),
        "latency_ms": 1000.0 * total_time / max(total_frames, 1),
        "sequences": records,
    }
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
