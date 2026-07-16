from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "Run full validation temporal ablation, then test selected configs."
    )
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--checkpoint", default="./outputs/motbird_runs_stage3_temporal_reid_motion/checkpoint_7.pth")
    parser.add_argument("--combo-grid-json", default="configs/stage3_temporal_ablation_compact.json")
    parser.add_argument(
        "--val-output-root",
        default="./outputs/motbird_runs_stage3_temporal_ablation_compact_fullval_trackeval_blendfix",
    )
    parser.add_argument(
        "--test-output-root",
        default="./outputs/motbird_runs_stage3_temporal_ablation_selected_test_blendfix",
    )
    parser.add_argument("--val-config", default="./configs/stage3_temporal_val_reid_motion.yaml")
    parser.add_argument("--test-config", default="./configs/stage3_temporal_test_reid_motion.yaml")
    parser.add_argument("--dataset-root", default="./datasets/BIRD_DARKLABEL")
    parser.add_argument("--dataset", default="BIRD_DARKLABEL")
    parser.add_argument("--val-split", default="val_no_unreadable")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--det-thresh", default="0.30")
    parser.add_argument("--newborn-thresh", default="0.40")
    parser.add_argument("--id-thresh", default="0.15")
    parser.add_argument("--reid-weight", default="0.60")
    parser.add_argument("--motion-weight", default="0.50")
    parser.add_argument("--iou-weight", default="0.20")
    return parser.parse_args()


def run(command: list[str], cwd: Path) -> None:
    print("[RUN] " + " ".join(command), flush=True)
    subprocess.run(command, cwd=str(cwd), check=True)


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def score(row: dict) -> tuple[float, float, float]:
    return (
        float(row.get("trackeval_hota") or 0.0),
        float(row.get("trackeval_idf1") or 0.0),
        -float(row.get("trackeval_idsw") or 1e9),
    )


def select_test_combos(summary_csv: Path, combo_grid_json: Path, output_json: Path) -> list[dict]:
    rows = read_csv(summary_csv)
    if not rows:
        raise RuntimeError(f"No validation rows found in {summary_csv}")
    ranked = sorted(rows, key=score, reverse=True)
    combos = {row["combo_id"]: row for row in json.loads(combo_grid_json.read_text(encoding="utf-8"))}

    selected_ids: list[str] = []
    selected_ids.append(ranked[0]["combo_id"])
    if "k5_gru_b050" not in selected_ids and "k5_gru_b050" in combos:
        selected_ids.append("k5_gru_b050")
    if len(selected_ids) == 1:
        lightweight = [
            row for row in ranked
            if row.get("temporal_aggregation") in {"ema", "mean"}
            and row["combo_id"] not in selected_ids
        ]
        if lightweight:
            selected_ids.append(lightweight[0]["combo_id"])

    selected = [combos[combo_id] for combo_id in selected_ids]
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(selected, indent=2), encoding="utf-8")

    print("[SELECTED_TEST_COMBOS]", flush=True)
    for combo_id in selected_ids:
        val_row = next(row for row in ranked if row["combo_id"] == combo_id)
        print(
            f"{combo_id}: HOTA={val_row.get('trackeval_hota')} "
            f"IDF1={val_row.get('trackeval_idf1')} IDSW={val_row.get('trackeval_idsw')}",
            flush=True,
        )
    print(f"[SELECTED_JSON] {output_json}", flush=True)
    return selected


def sweep_command(args: argparse.Namespace, config: str, output_root: str, split: str, combo_json: str) -> list[str]:
    return [
        sys.executable,
        "tools/sweep_stage3_temporal_tracking_params.py",
        "--checkpoint", args.checkpoint,
        "--config-path", config,
        "--outputs-root", output_root,
        "--dataset-root", args.dataset_root,
        "--dataset", args.dataset,
        "--split", split,
        "--combo-grid-json", combo_json,
        "--det-thresh-values", args.det_thresh,
        "--newborn-thresh-values", args.newborn_thresh,
        "--id-thresh-values", args.id_thresh,
        "--reid-weight-values", args.reid_weight,
        "--motion-weight-values", args.motion_weight,
        "--iou-weight", args.iou_weight,
        "--run-trackeval",
        "--continue-on-error",
        "--skip-existing",
    ]


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root)
    checkpoint_name = Path(args.checkpoint).stem

    run(
        sweep_command(
            args=args,
            config=args.val_config,
            output_root=args.val_output_root,
            split=args.val_split,
            combo_json=args.combo_grid_json,
        ),
        cwd=repo_root,
    )

    val_summary = Path(args.val_output_root) / args.val_split / checkpoint_name / "temporal_tracking_param_sweep.csv"
    selected_json = Path(args.test_output_root) / "selected_temporal_test_combos.json"
    select_test_combos(
        summary_csv=val_summary,
        combo_grid_json=repo_root / args.combo_grid_json,
        output_json=selected_json,
    )

    run(
        sweep_command(
            args=args,
            config=args.test_config,
            output_root=args.test_output_root,
            split=args.test_split,
            combo_json=str(selected_json),
        ),
        cwd=repo_root,
    )


if __name__ == "__main__":
    main()
