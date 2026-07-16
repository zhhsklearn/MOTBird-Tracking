import argparse
import csv
import json
import os
import subprocess
import sys
from itertools import product
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser("Small validation sweep for same-detector association baselines.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--dump-dir", required=True)
    parser.add_argument("--dataset-root", default="./datasets/BIRD_DARKLABEL")
    parser.add_argument("--split", default="val")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--methods", nargs="+", default=["sort", "deepsort_query", "botsort_query"])
    return parser.parse_args()


def run(command: list[str], cwd: Path):
    env = os.environ.copy()
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("MKL_SERVICE_FORCE_INTEL", "1")
    subprocess.run(command, cwd=str(cwd), env=env, check=True)


def read_summary(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def configs_for(method: str):
    score_thresholds = [0.15, 0.25, 0.35]
    match_thresholds = [0.2, 0.3, 0.4]
    max_ages = [15, 30, 60]
    if method in {"deepsort_query", "botsort_query"}:
        feature_weights = [0.3, 0.45, 0.6]
    else:
        feature_weights = [0.45]
    for score, match, age, feature_weight in product(score_thresholds, match_thresholds, max_ages, feature_weights):
        yield {
            "score_thresh": score,
            "match_iou_thresh": match,
            "max_age": age,
            "feature_weight": feature_weight,
        }


def config_name(method: str, cfg: dict) -> str:
    return (
        f"{method}_s{cfg['score_thresh']:.2f}_iou{cfg['match_iou_thresh']:.2f}_"
        f"age{cfg['max_age']}_fw{cfg['feature_weight']:.2f}"
    ).replace(".", "p")


def main():
    args = parse_args()
    repo = Path(args.repo_root)
    root = Path(args.output_root)
    rows = []
    for method in args.methods:
        for cfg in configs_for(method):
            name = config_name(method, cfg)
            track_root = root / "trackers" / name
            eval_dir = root / "eval" / name
            if not (eval_dir / "tracking_summary.json").is_file():
                run([
                    sys.executable,
                    "tools/run_tracking_baselines.py",
                    "--dump-dir", args.dump_dir,
                    "--output-root", str(track_root),
                    "--methods", method,
                    "--score-thresh", str(cfg["score_thresh"]),
                    "--match-iou-thresh", str(cfg["match_iou_thresh"]),
                    "--max-age", str(cfg["max_age"]),
                    "--feature-weight", str(cfg["feature_weight"]),
                ], cwd=repo)
                run([
                    sys.executable,
                    "evaluate_tracking.py",
                    "--dataset-root", args.dataset_root,
                    "--split", args.split,
                    "--tracker-dir", str(track_root / method / "tracker"),
                    "--output-dir", str(eval_dir),
                    "--iou-thresh", "0.5",
                ], cwd=repo)
            summary = read_summary(eval_dir / "tracking_summary.json")
            row = {"method": method, "config": name, **cfg}
            for key in ["hota", "mota", "idf1", "id_switches", "fragments", "f1", "precision", "recall"]:
                row[key] = summary.get(key)
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    root.mkdir(parents=True, exist_ok=True)
    csv_path = root / "val_association_sweep.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = list(rows[0].keys()) if rows else []
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    best = {}
    for method in sorted(set(row["method"] for row in rows)):
        best[method] = max([row for row in rows if row["method"] == method], key=lambda row: row["hota"])
    (root / "val_association_sweep_best.json").write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"csv": str(csv_path), "best": best}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
