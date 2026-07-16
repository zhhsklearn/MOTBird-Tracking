import argparse
import csv
import json
from pathlib import Path


DEFAULT_RUNS = [
    {
        "method": "official_r50_deformable_detr_motip_bft",
        "detection": "./outputs/motbird_runs/official_vs_checkpoint8_val/official/summary.json",
        "tracking": "./outputs/motbird_runs/official_vs_checkpoint8_val/official/tracking/tracking_summary.json",
    },
    {
        "method": "checkpoint_8",
        "detection": "./outputs/motbird_runs/threshold_sweep/checkpoint_8/det_0p25_new_0p40/eval/summary.json",
        "tracking": "./outputs/motbird_runs/threshold_sweep/checkpoint_8/det_0p25_new_0p40/eval/tracking/tracking_summary.json",
    },
    {
        "method": "stage2_12epoch_checkpoint_11",
        "detection": "./outputs/motbird_runs_stage2_12ep_704_rerun/eval/BIRD_DARKLABEL/val/checkpoint_11/summary.json",
        "tracking": "./outputs/motbird_runs_stage2_12ep_704_rerun/eval/BIRD_DARKLABEL/val/checkpoint_11/tracking/tracking_summary.json",
    },
]


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser("Summarize detection and tracking experiment metrics.")
    parser.add_argument("--output-dir", default="./outputs/motbird_runs_stage2_12ep_704_rerun/eval/summary_tables")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for run in DEFAULT_RUNS:
        det = load_json(run["detection"])
        trk = load_json(run["tracking"])
        rows.append({
            "method": run["method"],
            "det_precision": det["precision"],
            "det_recall": det["recall"],
            "det_f1": det["f1"],
            "mean_iou": det["mean_iou"],
            "mota": trk["mota"],
            "idf1": trk["idf1"],
            "hota": trk["hota"],
            "id_switches": trk["id_switches"],
            "fragments": trk["fragments"],
            "mostly_tracked": trk["mostly_tracked"],
            "mostly_lost": trk["mostly_lost"],
            "tracking_precision": trk["precision"],
            "tracking_recall": trk["recall"],
            "tracking_f1": trk["f1"],
            "deta": trk["deta"],
            "assa": trk["assa"],
            "gt_dets": trk["gt_dets"],
            "pred_dets": trk["pred_dets"],
        })

    fieldnames = list(rows[0].keys())
    csv_path = output_dir / "model_tracking_comparison.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "rows": rows,
        "best_det_f1": max(rows, key=lambda row: row["det_f1"]),
        "best_mota": max(rows, key=lambda row: row["mota"]),
        "best_idf1": max(rows, key=lambda row: row["idf1"]),
        "best_hota": max(rows, key=lambda row: row["hota"]),
    }
    json_path = output_dir / "model_tracking_comparison.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
