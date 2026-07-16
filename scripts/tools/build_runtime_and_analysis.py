import csv
import json
from pathlib import Path


ROOT = Path("./outputs/motbird_runs_stage3_reid_motion_memory_eval")
PROFILE_DIR = ROOT / "runtime_profiles"


PROFILES = [
    ("stage2_baseline", "Stage2 baseline", "stage2_baseline_runtime.json", 0),
    ("reid_only", "ReID only", "reid_only_runtime.json", 1),
    ("reid_motion", "ReID + Motion", "reid_motion_runtime.json", 1),
    ("motion_memory_no_reid", "Motion + Memory no ReID", "motion_memory_no_reid_runtime.json", 0),
    ("full", "Full", "full_runtime.json", 1),
]


def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    rows = []
    stage2_params = None
    for group, paper_name, filename, has_reid in PROFILES:
        data = read_json(PROFILE_DIR / filename)
        if stage2_params is None:
            stage2_params = data["params_total"]
        rows.append({
            "group": group,
            "paper_name": paper_name,
            "fps": data["fps"],
            "latency_ms": data["latency_ms"],
            "peak_cuda_mem_mb": data["peak_cuda_mem_mb"],
            "params_total": data["params_total"],
            "params_m": data["params_total"] / 1_000_000,
            "params_delta": data["params_total"] - stage2_params,
            "params_delta_m": (data["params_total"] - stage2_params) / 1_000_000,
            "has_reid_head": has_reid,
            "profile_sequences": data["num_sequences"],
        })

    csv_path = ROOT / "runtime_complexity_summary.csv"
    json_path = ROOT / "runtime_complexity_summary.json"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    analysis = ROOT / "lost_memory_negative_ablation_analysis.md"
    analysis.write_text(
        "# Lost-memory negative ablation analysis\n\n"
        "The Motion + Memory no ReID variant is retained as a negative ablation rather than hidden. "
        "It improves some association-oriented quantities but reduces MOTA and increases false positives in this test split. "
        "A likely reason is that lost-track memory can over-recover stale or spatially ambiguous trajectories when birds have similar motion patterns, "
        "especially in dense or partially occluded scenes. Without the explicit ReID embedding, the memory branch lacks enough appearance evidence to reject wrong re-entries, "
        "so recovered tracks can introduce mis-associations and extra detections. For this reason, the final deployed configuration should prefer the ReID + Motion variant "
        "and treat lost-memory recovery as an optional component requiring stricter gating or appearance confirmation.\n\n"
        "Paper wording suggestion: In our data, inactive-track memory alone may recover excessive stale trajectories and introduce erroneous associations. "
        "We therefore report it as a negative ablation and do not enable it in the final method; this result supports the need for explicit appearance evidence when performing occlusion recovery.\n",
        encoding="utf-8",
    )

    print(json.dumps({
        "runtime_csv": str(csv_path),
        "runtime_json": str(json_path),
        "lost_memory_analysis": str(analysis),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
