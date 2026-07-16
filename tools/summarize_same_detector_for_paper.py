import csv
import json
from pathlib import Path


BASE_ROOT = Path("./outputs/motbird_same_detector_baselines")
LOW010_ROOT = Path("./outputs/motbird_same_detector_baselines_low010_nofeat")
OFFICIAL_ROOT = Path("./outputs/motbird_same_detector_official_baselines")
STAGE3_EVAL_DIR = Path("./outputs/motbird_runs_stage3_reid_motion_memory_eval")
OUT_DIR = Path("./paper_draft")


METHOD_NAMES = {
    "sort": "SORT",
    "bytetrack": "ByteTrack (high-thresh)",
    "deepsort_query": "DeepSORT-query",
    "ocsort": "OC-SORT-style",
    "botsort_query": "BoT-SORT-query",
    "official_ocsort": "Official OC-SORT",
    "official_botsort": "Official BoT-SORT (ReID off)",
    "stage2_baseline": "Stage2 baseline",
    "reid_motion": "Ours ReID+Motion",
}


def read_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def fmt_pct(value) -> str:
    return f"{float(value):.2f}"


def fmt_int(value) -> str:
    return f"{int(round(float(value))):,}"


def fmt_fps(value) -> str:
    return f"{float(value):.2f}"


def manifest_fps(method: str) -> float | None:
    path = BASE_ROOT / "tracker_outputs" / method / "manifest.json"
    if not path.is_file():
        return None
    return read_json(path).get("association_fps")


def stage_runtime_fps(group: str) -> float | None:
    rows = read_csv_rows(STAGE3_EVAL_DIR / "runtime_complexity_summary.csv")
    for row in rows:
        if row["group"] == group:
            return float(row["fps"])
    return None


def build_rows() -> list[dict]:
    baseline_rows = read_csv_rows(BASE_ROOT / "eval" / "same_detector_baseline_summary.csv")
    rows = []
    for row in baseline_rows:
        method = row["method"]
        rows.append({
            "method": METHOD_NAMES.get(method, method),
            "hota": fmt_pct(row["trackeval_hota"]),
            "mota": fmt_pct(row["trackeval_mota"]),
            "idf1": fmt_pct(row["trackeval_idf1"]),
            "idsw": fmt_int(row["trackeval_idsw"]),
            "association_fps": fmt_fps(manifest_fps(method) or 0.0),
            "end_to_end_fps": "-",
            "protocol": "same detector, association only",
        })

    official_summary = OFFICIAL_ROOT / "official_same_detector_summary.csv"
    if official_summary.is_file():
        for row in read_csv_rows(official_summary):
            method = row["method"]
            protocol = "official code, same detector"
            if method == "official_botsort":
                protocol = "official code, same detector, ReID off"
            rows.append({
                "method": METHOD_NAMES.get(method, method),
                "hota": fmt_pct(row["trackeval_hota"]),
                "mota": fmt_pct(row["trackeval_mota"]),
                "idf1": fmt_pct(row["trackeval_idf1"]),
                "idsw": fmt_int(row["trackeval_idsw"]),
                "association_fps": fmt_fps(row.get("association_fps") or 0.0),
                "end_to_end_fps": "-",
                "protocol": protocol,
            })

    low010_summary = LOW010_ROOT / "eval" / "bytetrack_low010_summary.json"
    if low010_summary.is_file():
        row = read_json(low010_summary)
        rows.append({
            "method": "ByteTrack (low=0.10)",
            "hota": fmt_pct(row["trackeval_hota"]),
            "mota": fmt_pct(row["trackeval_mota"]),
            "idf1": fmt_pct(row["trackeval_idf1"]),
            "idsw": fmt_int(row["trackeval_idsw"]),
            "association_fps": fmt_fps(row.get("association_fps") or 0.0),
            "end_to_end_fps": "-",
            "protocol": "same detector, low-score two-stage",
        })

    stage_rows = read_csv_rows(STAGE3_EVAL_DIR / "stage3_with_stage2_experiment_summary.csv")
    keep = {"stage2_baseline", "reid_motion"}
    for row in stage_rows:
        group = row["group"]
        if group not in keep:
            continue
        rows.append({
            "method": METHOD_NAMES[group],
            "hota": fmt_pct(row["trackeval_hota"]),
            "mota": fmt_pct(row["trackeval_mota"]),
            "idf1": fmt_pct(row["trackeval_idf1"]),
            "idsw": fmt_int(row["trackeval_idsw"]),
            "association_fps": "-",
            "end_to_end_fps": fmt_fps(stage_runtime_fps(group) or 0.0),
            "protocol": "full tracker output",
        })
    return rows


def markdown_table(rows: list[dict]) -> str:
    headers = ["方法", "HOTA", "MOTA", "IDF1", "IDSW", "Association FPS", "End-to-end FPS", "协议"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append(
            "| {method} | {hota} | {mota} | {idf1} | {idsw} | {association_fps} | {end_to_end_fps} | {protocol} |".format(**row)
        )
    return "\n".join(lines)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = build_rows()
    csv_path = OUT_DIR / "same_detector_horizontal_comparison.csv"
    md_path = OUT_DIR / "same_detector_horizontal_comparison.md"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "hota", "mota", "idf1", "idsw", "association_fps", "end_to_end_fps", "protocol"])
        writer.writeheader()
        writer.writerows(rows)
    note = (
        "说明：所有横向基线均使用同一个 Stage2 checkpoint 11 检测器在鸟类 test 集上导出的检测框，"
        "未引用 MOT17 等外部数据集论文结果。ByteTrack (high-thresh) 使用 det>=0.25 的共享检测 dump；"
        "ByteTrack (low=0.10) 使用 det>=0.10 的低分检测框进行两阶段关联，但在本数据集上引入大量误检，"
        "导致 MOTA 明显下降。Association FPS 仅统计离线关联器处理检测 dump 的速度；End-to-end FPS "
        "统计完整模型推理速度，两者不能直接混为同一速度指标。Official OC-SORT 和 Official BoT-SORT 行来自官方仓库代码"
        "在同一鸟类测试集上的重跑。Official BoT-SORT 未加载外部或鸟类专用 FastReID 权重，关闭 ReID/CMC，"
        "因此它是同检测器下的官方几何与分数关联版本，不是带行人 ReID 的完整外观增强 BoT-SORT。"
        "OC-SORT-style 和 BoT-SORT-query 是仓库内同检测器近似实现，保留为可控 style/query baseline。"
    )
    md_path.write_text(markdown_table(rows) + "\n\n" + note + "\n", encoding="utf-8")
    print(f"CSV={csv_path}")
    print(f"MD={md_path}")
    print(markdown_table(rows))


if __name__ == "__main__":
    main()
