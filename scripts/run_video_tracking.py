import argparse
import os
from pathlib import Path

import cv2
import torch
from torchvision.transforms import functional as F
from tqdm import tqdm

from configs.util import load_super_config
from models.misc import load_detr_pretrain
from models.mot_bird import build as build_model
from models.runtime_tracker import RuntimeTracker
from utils.misc import yaml_to_dict
from utils.nested_tensor import nested_tensor_from_tensor_list


def parse_args():
    parser = argparse.ArgumentParser("Run MOT-bird on one video and draw tracking boxes.")
    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument("--checkpoint", required=True, help="Training checkpoint or DETR checkpoint.")
    parser.add_argument("--config", default="configs/r50_deformable_detr_mot_bird_bft.yaml")
    parser.add_argument("--output", help="Output video path. Defaults to outputs/video_tracking/<video>_<checkpoint>.mp4")
    parser.add_argument("--det-thresh", type=float, default=0.25)
    parser.add_argument("--newborn-thresh", type=float)
    parser.add_argument("--id-thresh", type=float, default=0.1)
    parser.add_argument("--miss-tolerance", type=int, default=30)
    parser.add_argument("--area-thresh", type=int, default=25)
    parser.add_argument("--max-shorter", type=int, default=800)
    parser.add_argument("--max-longer", type=int, default=1440)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--only-detr", action="store_true", help="Draw detections without using the ID decoder.")
    parser.add_argument("--max-frames", type=int, help="Stop after N frames for a quick preview.")
    parser.add_argument("--show-folder-behavior", action="store_true",
                        help="Overlay the behavior folder name as a video-level label.")
    return parser.parse_args()


def load_config(config_path):
    config = yaml_to_dict(config_path)
    config = load_super_config(config, config["SUPER_CONFIG_PATH"])
    config["NUM_CLASSES"] = int(config.get("NUM_CLASSES", 1))
    config["DETR_DEFAULT_CLASS_IDX"] = int(config.get("DETR_DEFAULT_CLASS_IDX", 16))
    return config


def checkpoint_kind(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    keys = list(state.keys())
    has_mot_prefix = any(key.startswith("detr.") for key in keys)
    has_detr_keys = any(key.startswith("bbox_embed.") or key.startswith("class_embed.") for key in keys)
    return has_mot_prefix, has_detr_keys, state


def load_weights(model, checkpoint_path, config):
    has_mot_prefix, has_detr_keys, state = checkpoint_kind(checkpoint_path)
    if has_mot_prefix:
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            print(f"[warning] Missing model keys: {missing[:8]}")
        if unexpected:
            print(f"[warning] Unexpected model keys: {unexpected[:8]}")
        return False
    if has_detr_keys:
        load_detr_pretrain(
            model=model,
            pretrain_path=checkpoint_path,
            num_classes=config["NUM_CLASSES"],
            default_class_idx=config.get("DETR_DEFAULT_CLASS_IDX", 16),
        )
        return True

    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[warning] Missing model keys: {missing[:8]}")
    if unexpected:
        print(f"[warning] Unexpected model keys: {unexpected[:8]}")
    return True


def frame_to_nested_tensor(frame_bgr, max_shorter, max_longer, dtype):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = F.to_tensor(frame_rgb)
    image = F.resize(image, size=max_shorter, max_size=max_longer, antialias=True)
    image = F.normalize(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    if dtype != torch.float32:
        image = image.to(dtype)
    return nested_tensor_from_tensor_list([image.cuda()])


def color_for_id(obj_id):
    import colorsys

    hue = (int(obj_id) * 0.618033988749895) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.78, 0.95)
    return int(blue * 255), int(green * 255), int(red * 255)


def default_output_path(video_path, checkpoint_path):
    video = Path(video_path)
    checkpoint = Path(checkpoint_path)
    out_dir = Path("outputs") / "video_tracking"
    out_dir.mkdir(parents=True, exist_ok=True)
    return str(out_dir / f"{video.stem}_{checkpoint.stem}_tracked.mp4")


def folder_behavior_label(video_path):
    parent = Path(video_path).parent
    if parent.name.lower() == "gt":
        return parent.parent.name
    return parent.parent.name if parent.parent != parent else parent.name


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Use the Anaconda python environment, not .venv.")

    config = load_config(args.config)
    model, _ = build_model(config)
    checkpoint_is_detr_only = load_weights(model, args.checkpoint, config)
    model.cuda().eval()

    dtype = torch.float16 if args.fp16 else torch.float32
    if dtype == torch.float16:
        model.half()

    video_cap = cv2.VideoCapture(args.video)
    if not video_cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    fps = video_cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.max_frames is not None:
        frame_count = min(frame_count, args.max_frames)

    output_path = args.output or default_output_path(args.video, args.checkpoint)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not video_writer.isOpened():
        raise RuntimeError(f"Could not create output video: {output_path}")

    only_detr = args.only_detr or checkpoint_is_detr_only or bool(config.get("ONLY_DETR", False))
    newborn_thresh = args.newborn_thresh if args.newborn_thresh is not None else args.det_thresh
    tracker = RuntimeTracker(
        model=model,
        sequence_hw=(height, width),
        use_sigmoid=config.get("USE_FOCAL_LOSS", False),
        assignment_protocol=config.get("ASSIGNMENT_PROTOCOL", "object-max"),
        miss_tolerance=args.miss_tolerance,
        det_thresh=args.det_thresh,
        newborn_thresh=newborn_thresh,
        id_thresh=args.id_thresh,
        area_thresh=args.area_thresh,
        only_detr=only_detr,
        dtype=dtype,
    )

    total_detections = 0
    empty_frames = 0
    behavior = folder_behavior_label(args.video) if args.show_folder_behavior else None
    print(f"video: {args.video}")
    print(f"checkpoint: {args.checkpoint}")
    print(f"mode: {'DETR-only' if only_detr else 'MOT-bird'}")
    print(f"output: {output_path}")

    with torch.no_grad():
        for frame_idx in tqdm(range(frame_count), desc="Tracking", unit="frame"):
            ok, frame = video_cap.read()
            if not ok:
                break

            image = frame_to_nested_tensor(frame, args.max_shorter, args.max_longer, dtype)
            tracker.update(image)
            results = tracker.get_track_results()

            boxes = results.get("bbox", [])
            ids = results.get("id", [])
            scores = results.get("score", [])
            num_detections = len(boxes)
            total_detections += num_detections
            empty_frames += int(num_detections == 0)

            if frame_idx < 5:
                top_scores = [round(float(score), 3) for score in scores[:5]]
                print(f"frame {frame_idx + 1}: detections={num_detections}, scores={top_scores}")

            for bbox, obj_id, score in zip(boxes, ids, scores):
                x, y, w, h = [int(round(v)) for v in bbox.detach().cpu().tolist()]
                x = max(0, min(x, width - 1))
                y = max(0, min(y, height - 1))
                w = max(1, min(w, width - x))
                h = max(1, min(h, height - y))
                obj_id = int(obj_id.item()) if hasattr(obj_id, "item") else int(obj_id)
                color = color_for_id(obj_id)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    frame,
                    f"ID:{obj_id} {float(score):.2f}",
                    (x, max(18, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                    cv2.LINE_AA,
                )

            if behavior:
                cv2.putText(
                    frame,
                    f"Behavior: {behavior}",
                    (18, 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            video_writer.write(frame)

    video_cap.release()
    video_writer.release()
    print(f"done: {output_path}")
    print(f"frames={frame_count}, detections={total_detections}, empty_frames={empty_frames}")


if __name__ == "__main__":
    main()
