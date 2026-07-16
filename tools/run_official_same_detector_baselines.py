import argparse
import csv
import json
import os
import subprocess
import sys
import time
import types
from argparse import Namespace
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        "Run official OC-SORT / BoT-SORT tracker code on the shared MOTBird detector dump."
    )
    parser.add_argument("--dump-dir", default="./outputs/motbird_same_detector_baselines/detection_dump")
    parser.add_argument("--output-root", default="./outputs/motbird_same_detector_official_baselines")
    parser.add_argument("--dataset-root", default="./datasets/BIRD_DARKLABEL")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["official_ocsort", "official_botsort"],
        choices=["official_ocsort", "official_botsort", "official_botsort_reid"],
    )
    parser.add_argument("--ocsort-root", default="third_party/OC_SORT")
    parser.add_argument("--botsort-root", default="third_party/BoT-SORT")
    parser.add_argument("--score-thresh", type=float, default=0.25)
    parser.add_argument("--low-score-thresh", type=float, default=0.10)
    parser.add_argument("--max-age", type=int, default=30)
    parser.add_argument("--min-hits", type=int, default=1)
    parser.add_argument("--match-iou-thresh", type=float, default=0.30)
    parser.add_argument("--ocsort-delta-t", type=int, default=3)
    parser.add_argument("--ocsort-inertia", type=float, default=0.20)
    parser.add_argument("--ocsort-asso-func", default="iou")
    parser.add_argument("--ocsort-use-byte", action="store_true")
    parser.add_argument("--botsort-track-buffer", type=int, default=30)
    parser.add_argument("--botsort-match-thresh", type=float, default=0.80)
    parser.add_argument("--botsort-new-track-thresh", type=float, default=None)
    parser.add_argument("--botsort-proximity-thresh", type=float, default=0.50)
    parser.add_argument("--botsort-appearance-thresh", type=float, default=0.25)
    parser.add_argument(
        "--botsort-cmc-method",
        default="none",
        choices=["none", "sparseOptFlow", "orb", "ecc"],
        help="Official BoT-SORT camera-motion compensation mode. 'none' is fastest and reproducible from dumps.",
    )
    parser.add_argument("--frame-rate", type=int, default=30)
    parser.add_argument("--run-local-eval", action="store_true")
    parser.add_argument("--run-trackeval", action="store_true")
    parser.add_argument("--iou-thresh", type=float, default=0.5)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--max-sequences", type=int, help="Smoke-test only: process the first N dump files.")
    return parser.parse_args()


def install_numpy_compat():
    if not hasattr(np, "float"):
        np.float = float
    if not hasattr(np, "int"):
        np.int = int


def install_cython_bbox_shim():
    if "cython_bbox" in sys.modules:
        return
    module = types.ModuleType("cython_bbox")

    def bbox_overlaps(a, b):
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        overlaps = np.zeros((len(a), len(b)), dtype=np.float64)
        if len(a) == 0 or len(b) == 0:
            return overlaps
        xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
        yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
        xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
        yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
        area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
        union = area_a[:, None] + area_b[None, :] - inter
        return np.where(union > 0, inter / union, 0.0)

    module.bbox_overlaps = bbox_overlaps
    sys.modules["cython_bbox"] = module


def install_fastreid_stub():
    """BoT-SORT imports FastReID at module import time even when with_reid=False."""
    if "fast_reid.fast_reid_interfece" in sys.modules:
        return
    fast_reid_pkg = types.ModuleType("fast_reid")
    fast_reid_pkg.__path__ = []
    interface_mod = types.ModuleType("fast_reid.fast_reid_interfece")

    class FastReIDInterface:
        def __init__(self, *args, **kwargs):
            pass

        def inference(self, *args, **kwargs):
            raise RuntimeError("No FastReID model is configured for this same-detector run")

    interface_mod.FastReIDInterface = FastReIDInterface
    sys.modules.setdefault("fast_reid", fast_reid_pkg)
    sys.modules["fast_reid.fast_reid_interfece"] = interface_mod


def git_commit(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def xywh_to_xyxy(boxes):
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    boxes = np.asarray(boxes, dtype=np.float32)
    out = boxes.copy()
    out[:, 2] = boxes[:, 0] + boxes[:, 2]
    out[:, 3] = boxes[:, 1] + boxes[:, 3]
    return out


def xyxy_to_xywh(box):
    return np.asarray([box[0], box[1], box[2] - box[0], box[3] - box[1]], dtype=np.float32)


def load_sequence_dump(path: Path):
    with np.load(path, allow_pickle=False) as data:
        detections = data["detections"].astype(np.float32)
        features = data["features"].astype(np.float32)
        image_hw = data["image_hw"].astype(np.int64)
    return detections, features, image_hw


def frame_detections(detections: np.ndarray, frame_id: int):
    if len(detections) == 0:
        return np.empty((0, 5), dtype=np.float32)
    mask = detections[:, 0].astype(np.int64) == frame_id
    rows = detections[mask]
    if len(rows) == 0:
        return np.empty((0, 5), dtype=np.float32)
    boxes = xywh_to_xyxy(rows[:, 1:5])
    scores = rows[:, 5:6].astype(np.float32)
    return np.concatenate([boxes, scores], axis=1).astype(np.float32)


def frame_detections_and_features(
        detections: np.ndarray,
        features: np.ndarray,
        frame_id: int,
):
    if len(detections) == 0:
        return np.empty((0, 5), dtype=np.float32), np.empty((0, features.shape[1]), dtype=np.float32)
    mask = detections[:, 0].astype(np.int64) == frame_id
    rows = detections[mask]
    frame_features = features[mask]
    if len(rows) == 0:
        return np.empty((0, 5), dtype=np.float32), np.empty((0, features.shape[1]), dtype=np.float32)
    boxes = xywh_to_xyxy(rows[:, 1:5])
    scores = rows[:, 5:6].astype(np.float32)
    return np.concatenate([boxes, scores], axis=1).astype(np.float32), frame_features


def sequence_image_paths(dataset_root: Path, split: str, sequence_name: str) -> list[Path]:
    image_dir = dataset_root / split / sequence_name / "img1"
    if not image_dir.is_dir():
        return []
    return sorted(image_dir.glob("*.jpg"))


def import_ocsort(ocsort_root: Path):
    install_numpy_compat()
    sys.path.insert(0, str(ocsort_root.resolve()))
    from trackers.ocsort_tracker.ocsort import OCSort

    return OCSort


def import_botsort(botsort_root: Path):
    install_numpy_compat()
    install_cython_bbox_shim()
    install_fastreid_stub()
    sys.path.insert(0, str(botsort_root.resolve()))
    from tracker.bot_sort import BoTSORT

    return BoTSORT


def run_ocsort_sequence(detections: np.ndarray, image_hw: np.ndarray, args) -> list[tuple]:
    OCSort = import_ocsort(Path(args.ocsort_root))
    tracker = OCSort(
        det_thresh=args.score_thresh,
        max_age=args.max_age,
        min_hits=args.min_hits,
        iou_threshold=args.match_iou_thresh,
        delta_t=args.ocsort_delta_t,
        asso_func=args.ocsort_asso_func,
        inertia=args.ocsort_inertia,
        use_byte=args.ocsort_use_byte,
    )
    max_frame = int(detections[:, 0].max()) if len(detections) else 0
    img_info = (int(image_hw[0]), int(image_hw[1]))
    rows = []
    for frame_id in range(1, max_frame + 1):
        dets = frame_detections(detections, frame_id)
        tracks = tracker.update(dets, img_info=img_info, img_size=img_info)
        for track in tracks:
            x1, y1, x2, y2, track_id = track[:5]
            x, y, w, h = xyxy_to_xywh([x1, y1, x2, y2])
            rows.append((frame_id, int(track_id), x, y, w, h, 1.0))
    return rows


def run_botsort_sequence(
        detections: np.ndarray,
        features: np.ndarray,
        image_hw: np.ndarray,
        image_paths: list[Path],
        args,
        with_reid: bool = False,
) -> list[tuple]:
    BoTSORT = import_botsort(Path(args.botsort_root))
    new_track_thresh = args.botsort_new_track_thresh
    if new_track_thresh is None:
        new_track_thresh = args.score_thresh
    tracker_args = Namespace(
        track_high_thresh=args.score_thresh,
        track_low_thresh=args.low_score_thresh,
        new_track_thresh=new_track_thresh,
        track_buffer=args.botsort_track_buffer,
        match_thresh=args.botsort_match_thresh,
        proximity_thresh=args.botsort_proximity_thresh,
        appearance_thresh=args.botsort_appearance_thresh,
        with_reid=with_reid,
        fast_reid_config="",
        fast_reid_weights="",
        device="cpu",
        cmc_method=args.botsort_cmc_method,
        name="official_botsort",
        ablation=False,
        mot20=False,
    )
    tracker = BoTSORT(tracker_args, frame_rate=args.frame_rate)

    class PrecomputedEncoder:
        def __init__(self):
            self.current_features = None

        def inference(self, img, dets):
            if self.current_features is None or len(self.current_features) != len(dets):
                raise RuntimeError(
                    f"Precomputed feature count mismatch: features={0 if self.current_features is None else len(self.current_features)} "
                    f"detections={len(dets)}"
                )
            return self.current_features

    if with_reid:
        if features.ndim != 2 or features.shape[0] != detections.shape[0] or features.shape[1] == 0:
            raise ValueError("The detector dump does not contain aligned appearance features")
        tracker.encoder = PrecomputedEncoder()
    max_frame = int(detections[:, 0].max()) if len(detections) else 0
    image_shape = (int(image_hw[0]), int(image_hw[1]), 3)
    blank_frame = np.zeros(image_shape, dtype=np.uint8)
    rows = []

    cv2 = None
    if args.botsort_cmc_method != "none":
        import cv2 as _cv2

        cv2 = _cv2

    for frame_id in range(1, max_frame + 1):
        dets, frame_features = frame_detections_and_features(detections, features, frame_id)
        if with_reid:
            high_mask = (dets[:, 4] > args.low_score_thresh) & (dets[:, 4] > args.score_thresh)
            tracker.encoder.current_features = frame_features[high_mask]
        if args.botsort_cmc_method == "none" or frame_id - 1 >= len(image_paths):
            image = blank_frame
        else:
            image = cv2.imread(str(image_paths[frame_id - 1]))
            if image is None:
                image = blank_frame
        tracks = tracker.update(dets, image)
        for track in tracks:
            x, y, w, h = track.tlwh
            if w <= 0 or h <= 0:
                continue
            rows.append((frame_id, int(track.track_id), x, y, w, h, float(track.score)))
    return rows


def write_mot(path: Path, rows: list[tuple]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        for frame_id, track_id, x, y, w, h, score in rows:
            f.write(f"{frame_id},{track_id},{x:.3f},{y:.3f},{w:.3f},{h:.3f},{score:.6f},-1,-1,-1\n")


def run_eval_command(command: list[str], cwd: Path):
    env = os.environ.copy()
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("MKL_SERVICE_FORCE_INTEL", "1")
    print("[RUN] " + " ".join(command), flush=True)
    subprocess.run(command, cwd=str(cwd), env=env, check=True)


def read_local_summary(path: Path) -> dict:
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return {
        "local_hota": payload.get("hota"),
        "local_mota": payload.get("mota"),
        "local_idf1": payload.get("idf1"),
        "local_idsw": payload.get("id_switches"),
        "local_frag": payload.get("fragments"),
    }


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
        "trackeval_summary": str(summary_path),
    }


def run_method(method: str, dump_paths: list[Path], args) -> dict:
    output_root = Path(args.output_root)
    tracker_dir = output_root / "tracker_outputs" / method / "tracker"
    tracker_dir.mkdir(parents=True, exist_ok=True)
    method_root = output_root / method
    existing_manifest_path = method_root / "manifest.json"
    existing_manifest = {}
    if existing_manifest_path.is_file():
        try:
            with open(existing_manifest_path, "r", encoding="utf-8") as f:
                existing_manifest = json.load(f)
        except json.JSONDecodeError:
            existing_manifest = {}
    dataset_root = Path(args.dataset_root)
    method_start = time.perf_counter()
    total_frames = 0
    total_detections = 0
    total_tracks = 0
    generated_sequences = 0
    reused_sequences = 0
    sequences = []

    for dump_path in dump_paths:
        output_path = tracker_dir / f"{dump_path.stem}.txt"
        if args.skip_existing and output_path.is_file():
            reused_sequences += 1
            with open(output_path, "r", encoding="utf-8", errors="ignore") as f:
                output_count = sum(1 for line in f if line.strip())
            detections, features, image_hw = load_sequence_dump(dump_path)
        else:
            generated_sequences += 1
            detections, features, image_hw = load_sequence_dump(dump_path)
            if method == "official_ocsort":
                rows = run_ocsort_sequence(detections=detections, image_hw=image_hw, args=args)
            elif method in {"official_botsort", "official_botsort_reid"}:
                images = sequence_image_paths(dataset_root, args.split, dump_path.stem)
                rows = run_botsort_sequence(
                    detections=detections,
                    features=features,
                    image_hw=image_hw,
                    image_paths=images,
                    args=args,
                    with_reid=method == "official_botsort_reid",
                )
            else:
                raise ValueError(method)
            write_mot(output_path, rows)
            output_count = len(rows)
        frames = int(detections[:, 0].max()) if len(detections) else 0
        total_frames += frames
        total_detections += int(len(detections))
        total_tracks += int(output_count)
        sequences.append({
            "sequence": dump_path.stem,
            "input_detections": int(len(detections)),
            "frames": frames,
            "output_tracks": int(output_count),
            "path": str(output_path),
        })
        print(f"[{method}] {dump_path.stem}: input={len(detections)} output={output_count}", flush=True)

    elapsed = time.perf_counter() - method_start
    association_elapsed = elapsed
    association_fps = total_frames / max(elapsed, 1e-9)
    if generated_sequences == 0 and existing_manifest:
        association_elapsed = existing_manifest.get("association_elapsed_sec", association_elapsed)
        association_fps = existing_manifest.get("association_fps", association_fps)
    manifest = {
        "method": method,
        "tracker_dir": str(tracker_dir),
        "dump_dir": args.dump_dir,
        "num_sequences": len(sequences),
        "num_input_detections": total_detections,
        "num_output_tracks": total_tracks,
        "run_elapsed_sec": elapsed,
        "run_fps": total_frames / max(elapsed, 1e-9),
        "association_elapsed_sec": association_elapsed,
        "association_frames": total_frames,
        "association_fps": association_fps,
        "num_generated_sequences": generated_sequences,
        "num_reused_sequences": reused_sequences,
        "parameters": vars(args),
        "official_repositories": {
            "official_ocsort": {
                "url": "https://github.com/noahcao/OC_SORT",
                "commit": git_commit(Path(args.ocsort_root)),
            },
            "official_botsort": {
                "url": "https://github.com/NirAharon/BoT-SORT",
                "commit": git_commit(Path(args.botsort_root)),
            },
        },
        "notes": {
            "official_ocsort": "Official OC-SORT tracker class run on MOTBird detector dump.",
            "official_botsort": (
                "Official BoT-SORT tracker class run on MOTBird detector dump with with_reid=False. "
                "No bird-trained FastReID weights are used."
            ),
            "official_botsort_reid": (
                "Official BoT-SORT association run on the same MOTBird detector boxes and their aligned "
                "256-D query features; no external detector or FastReID model is used."
            ),
        },
        "sequences": sequences,
    }
    method_root.mkdir(parents=True, exist_ok=True)
    with open(method_root / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def write_summary(output_root: Path, rows: list[dict]):
    if not rows:
        return
    output_root.mkdir(parents=True, exist_ok=True)
    fields = [
        "method", "num_sequences", "num_input_detections", "num_output_tracks",
        "association_elapsed_sec", "association_fps",
        "local_hota", "local_mota", "local_idf1", "local_idsw", "local_frag",
        "trackeval_hota", "trackeval_mota", "trackeval_idf1", "trackeval_idsw", "trackeval_frag",
        "tracker_dir", "trackeval_summary",
    ]
    with open(output_root / "official_same_detector_summary.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{field: row.get(field) for field in fields} for row in rows])
    with open(output_root / "official_same_detector_summary.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    dump_dir = Path(args.dump_dir)
    dump_paths = sorted(path for path in dump_dir.glob("*.npz") if path.name != "metadata.npz")
    if args.max_sequences is not None:
        dump_paths = dump_paths[:args.max_sequences]
    if not dump_paths:
        raise FileNotFoundError(f"No detector dumps found in {dump_dir}")

    manifests = []
    for method in args.methods:
        manifest = run_method(method=method, dump_paths=dump_paths, args=args)
        eval_root = Path(args.output_root) / "eval" / method
        if args.run_local_eval:
            local_summary = eval_root / "local" / "tracking_summary.json"
            if not (args.skip_existing and local_summary.is_file()):
                run_eval_command([
                    sys.executable,
                    "evaluate_tracking.py",
                    "--dataset-root", args.dataset_root,
                    "--split", args.split,
                    "--tracker-dir", manifest["tracker_dir"],
                    "--output-dir", str(eval_root / "local"),
                    "--iou-thresh", str(args.iou_thresh),
                ], cwd=repo_root)
            manifest.update(read_local_summary(eval_root / "local" / "tracking_summary.json"))
        if args.run_trackeval:
            trackeval_summary = read_trackeval_summary(eval_root / "trackeval")
            if not (args.skip_existing and trackeval_summary):
                run_eval_command([
                    sys.executable,
                    "tools/run_trackeval_motchallenge.py",
                    "--dataset-root", args.dataset_root,
                    "--split", args.split,
                    "--tracker-dir", manifest["tracker_dir"],
                    "--output-dir", str(eval_root / "trackeval"),
                    "--tracker-name", method,
                ], cwd=repo_root)
                trackeval_summary = read_trackeval_summary(eval_root / "trackeval")
            manifest.update(trackeval_summary)
        manifests.append(manifest)

    write_summary(Path(args.output_root), manifests)
    print(json.dumps({
        "summary_csv": str(Path(args.output_root) / "official_same_detector_summary.csv"),
        "summary_json": str(Path(args.output_root) / "official_same_detector_summary.json"),
        "methods": [row["method"] for row in manifests],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
