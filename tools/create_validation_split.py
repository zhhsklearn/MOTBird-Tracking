import argparse
import cv2
import json
import math
import os
import random
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        "Create train/val derived splits from an existing train split using directory junctions."
    )
    parser.add_argument("--dataset-root", required=True, help="Dataset root, e.g. ./datasets/BIRD_DARKLABEL")
    parser.add_argument("--source-split", default="train")
    parser.add_argument("--train-out-split", default="train_stage2")
    parser.add_argument("--val-out-split", default="val")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--manifest-name", default="val_split_manifest.json")
    return parser.parse_args()


def read_seqmap(path: Path) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def write_seqmap(path: Path, names: list[str]):
    path.write_text("\n".join(names) + "\n", encoding="utf-8")


def load_sequence_actions(dataset_root: Path) -> dict:
    path = dataset_root / "sequence_actions.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def choose_val_names(sequence_names: list[str], sequence_actions: dict, val_ratio: float, seed: int) -> tuple[list[str], list[str], dict]:
    rng = random.Random(seed)
    action_groups = defaultdict(list)
    for name in sequence_names:
        action_groups[sequence_actions.get(name, "unknown")].append(name)

    train_names = []
    val_names = []
    stats = {}
    for action, names in sorted(action_groups.items()):
        names = list(names)
        rng.shuffle(names)
        n = len(names)
        if n <= 1:
            val_count = 0
        else:
            val_count = max(1, int(math.floor(n * val_ratio + 0.5)))
            val_count = min(val_count, n - 1)
        val_chunk = sorted(names[:val_count])
        train_chunk = sorted(names[val_count:])
        train_names.extend(train_chunk)
        val_names.extend(val_chunk)
        stats[action] = {
            "total": n,
            "train_stage2": len(train_chunk),
            "val": len(val_chunk),
        }
    train_names.sort()
    val_names.sort()
    return train_names, val_names, stats


def filter_readable_sequences(dataset_root: Path, source_split: str, sequence_names: list[str]) -> tuple[list[str], list[str]]:
    kept = []
    dropped = []
    for name in sequence_names:
        img_dir = dataset_root / source_split / name / "img1"
        if not img_dir.exists():
            dropped.append(name)
            continue
        first_jpgs = sorted(img_dir.glob("*.jpg"))
        if not first_jpgs:
            dropped.append(name)
            continue
        image = cv2.imread(str(first_jpgs[0]))
        if image is None:
            dropped.append(name)
            continue
        kept.append(name)
    return kept, dropped


def remove_existing_dir(path: Path):
    if not path.exists():
        return
    if path.is_symlink():
        path.unlink()
        return
    if path.is_dir():
        try:
            os.rmdir(path)
        except OSError:
            shutil.rmtree(path)
    else:
        path.unlink()


def create_junction(link_path: Path, target_path: Path):
    link_path.parent.mkdir(parents=True, exist_ok=True)
    remove_existing_dir(link_path)
    command = (
        f"New-Item -ItemType Junction -Path '{link_path}' -Target '{target_path}' | Out-Null"
    )
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", command],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Failed to create junction: {link_path} -> {target_path}\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}"
        )


def materialize_split(dataset_root: Path, source_split: str, out_split: str, names: list[str]):
    split_root = dataset_root / out_split
    split_root.mkdir(parents=True, exist_ok=True)
    keep = set(names)
    for existing in split_root.iterdir():
        if existing.name not in keep:
            remove_existing_dir(existing)
    for name in names:
        source_dir = dataset_root / source_split / name
        if not source_dir.exists():
            raise FileNotFoundError(f"Missing source sequence directory: {source_dir}")
        create_junction(split_root / name, source_dir)


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    source_seqmap = dataset_root / f"{args.source_split}_seqmap.txt"
    if not source_seqmap.exists():
        raise FileNotFoundError(f"Missing source seqmap: {source_seqmap}")

    raw_sequence_names = read_seqmap(source_seqmap)
    sequence_names, dropped_names = filter_readable_sequences(dataset_root, args.source_split, raw_sequence_names)
    sequence_actions = load_sequence_actions(dataset_root)
    train_names, val_names, stats = choose_val_names(
        sequence_names=sequence_names,
        sequence_actions=sequence_actions,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    materialize_split(dataset_root, args.source_split, args.train_out_split, train_names)
    materialize_split(dataset_root, args.source_split, args.val_out_split, val_names)
    write_seqmap(dataset_root / f"{args.train_out_split}_seqmap.txt", train_names)
    write_seqmap(dataset_root / f"{args.val_out_split}_seqmap.txt", val_names)

    manifest = {
        "dataset_root": str(dataset_root),
        "source_split": args.source_split,
        "train_out_split": args.train_out_split,
        "val_out_split": args.val_out_split,
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "num_source_sequences": len(raw_sequence_names),
        "num_readable_source_sequences": len(sequence_names),
        "num_dropped_unreadable_sequences": len(dropped_names),
        "dropped_unreadable_sequences": dropped_names,
        "num_train_stage2_sequences": len(train_names),
        "num_val_sequences": len(val_names),
        "per_action": stats,
    }
    with open(dataset_root / args.manifest_name, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
