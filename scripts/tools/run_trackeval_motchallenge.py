import argparse
import csv
import json
import shutil
from pathlib import Path

from trackeval import Evaluator
from trackeval.datasets import MotChallenge2DBox
from trackeval.metrics import CLEAR, HOTA, Identity


def parse_args():
    parser = argparse.ArgumentParser("Run official TrackEval MOTChallenge metrics on BIRD_DARKLABEL MOT txt files.")
    parser.add_argument("--dataset-root", required=True, help="Dataset root, e.g. D:/datasets/BIRD_DARKLABEL")
    parser.add_argument("--split", default="test")
    parser.add_argument("--tracker-dir", required=True, help="Directory with per-sequence tracker txt files")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tracker-name", default="checkpoint_11")
    parser.add_argument("--benchmark", default="MOT17")
    return parser.parse_args()


def load_sequence_lengths(dataset_root: Path, split: str) -> dict[str, int]:
    seqmap_path = dataset_root / f"{split}_seqmap.txt"
    sequence_lengths = {}
    with open(seqmap_path, "r", encoding="utf-8") as f:
        sequence_names = [line.strip() for line in f if line.strip()]
    for sequence_name in sequence_names:
        img_dir = dataset_root / split / sequence_name / "img1"
        if not img_dir.is_dir():
            img_dir = dataset_root / sequence_name / "img1"
        sequence_lengths[sequence_name] = len([p for p in img_dir.glob("*.jpg")])
    return sequence_lengths


def write_trackeval_gt_files(dataset_root: Path, split: str, output_gt_dir: Path, sequence_names: list[str]) -> dict:
    output_gt_dir.mkdir(parents=True, exist_ok=True)
    duplicate_rows = []
    for sequence_name in sequence_names:
        source_path = dataset_root / split / sequence_name / "gt" / "gt.txt"
        output_path = output_gt_dir / sequence_name / "gt" / "gt.txt"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        seen = set()
        with open(source_path, "r", encoding="utf-8", errors="ignore") as src, \
                open(output_path, "w", encoding="utf-8", newline="") as dst:
            writer = csv.writer(dst)
            for line_number, raw_line in enumerate(src, start=1):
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
                key = (frame, obj_id)
                if key in seen:
                    duplicate_rows.append({
                        "sequence": sequence_name,
                        "line": line_number,
                        "frame": frame,
                        "id": obj_id,
                        "row": parts,
                    })
                    continue
                seen.add(key)
                while len(parts) < 9:
                    parts.append("1")
                parts[6] = parts[6] if parts[6] else "1"
                parts[7] = "1"
                writer.writerow(parts[:9])
    return {
        "removed_duplicate_gt_rows": len(duplicate_rows),
        "duplicates": duplicate_rows,
    }


def write_trackeval_tracker_files(source_tracker_dir: Path, output_data_dir: Path, sequence_names: list[str]):
    output_data_dir.mkdir(parents=True, exist_ok=True)
    for sequence_name in sequence_names:
        source_path = source_tracker_dir / f"{sequence_name}.txt"
        output_path = output_data_dir / f"{sequence_name}.txt"
        with open(source_path, "r", encoding="utf-8", errors="ignore") as src, \
                open(output_path, "w", encoding="utf-8", newline="") as dst:
            writer = csv.writer(dst)
            for raw_line in src:
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) < 6:
                    parts = line.split()
                if len(parts) < 6:
                    continue
                frame, obj_id, x, y, w, h = parts[:6]
                confidence = parts[6] if len(parts) >= 7 else "1"
                writer.writerow([frame, obj_id, x, y, w, h, confidence, 1, 1, 1])


def find_summary_files(output_dir: Path) -> list[Path]:
    return sorted(output_dir.rglob("*_summary.txt"))


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    source_tracker_dir = Path(args.tracker_dir)
    output_dir = Path(args.output_dir)
    work_dir = output_dir / "trackeval_mot_format"
    gt_work_dir = work_dir / "gt"
    tracker_data_dir = work_dir / "trackers" / args.tracker_name / "data"

    sequence_lengths = load_sequence_lengths(dataset_root=dataset_root, split=args.split)
    if not sequence_lengths:
        raise RuntimeError(f"No sequences found in {dataset_root / (args.split + '_seqmap.txt')}")
    missing = [seq for seq in sequence_lengths if not (source_tracker_dir / f"{seq}.txt").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing tracker files for {len(missing)} sequences, first: {missing[:5]}")

    if tracker_data_dir.exists():
        shutil.rmtree(tracker_data_dir.parent)
    if gt_work_dir.exists():
        shutil.rmtree(gt_work_dir)
    gt_report = write_trackeval_gt_files(
        dataset_root=dataset_root,
        split=args.split,
        output_gt_dir=gt_work_dir,
        sequence_names=list(sequence_lengths.keys()),
    )
    write_trackeval_tracker_files(
        source_tracker_dir=source_tracker_dir,
        output_data_dir=tracker_data_dir,
        sequence_names=list(sequence_lengths.keys()),
    )

    eval_config = Evaluator.get_default_eval_config()
    eval_config.update({
        "USE_PARALLEL": False,
        "PRINT_RESULTS": True,
        "PRINT_ONLY_COMBINED": True,
        "PRINT_CONFIG": False,
        "TIME_PROGRESS": False,
        "DISPLAY_LESS_PROGRESS": True,
        "OUTPUT_SUMMARY": True,
        "OUTPUT_DETAILED": True,
        "PLOT_CURVES": False,
    })
    dataset_config = MotChallenge2DBox.get_default_dataset_config()
    dataset_config.update({
        "GT_FOLDER": str(gt_work_dir),
        "TRACKERS_FOLDER": str(work_dir / "trackers"),
        "OUTPUT_FOLDER": str(output_dir),
        "TRACKERS_TO_EVAL": [args.tracker_name],
        "CLASSES_TO_EVAL": ["pedestrian"],
        "BENCHMARK": args.benchmark,
        "SPLIT_TO_EVAL": args.split,
        "DO_PREPROC": True,
        "TRACKER_SUB_FOLDER": "data",
        "OUTPUT_SUB_FOLDER": "trackeval_results",
        "SEQ_INFO": sequence_lengths,
        "GT_LOC_FORMAT": "{gt_folder}/{seq}/gt/gt.txt",
        "SKIP_SPLIT_FOL": True,
        "PRINT_CONFIG": False,
    })

    evaluator = Evaluator(eval_config)
    dataset = MotChallenge2DBox(dataset_config)
    # TrackEval appends Count internally in Evaluator.evaluate().
    metrics = [HOTA(), CLEAR(), Identity()]
    results, messages = evaluator.evaluate([dataset], metrics)

    summary = {
        "tracker_name": args.tracker_name,
        "dataset_root": str(dataset_root),
        "split": args.split,
        "tracker_dir": str(source_tracker_dir),
        "output_dir": str(output_dir),
        "num_sequences": len(sequence_lengths),
        "gt_adaptation": gt_report,
        "trackeval_result_files": [str(path) for path in find_summary_files(output_dir)],
        "messages": messages,
    }
    with open(output_dir / "trackeval_run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
