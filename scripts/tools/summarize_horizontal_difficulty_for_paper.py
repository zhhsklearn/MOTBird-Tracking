import csv
from pathlib import Path


SOURCE = Path("E:/motbird_same_detector_baselines/eval/horizontal_difficulty_summary.csv")
OUT = Path("F:/motbird/paper_draft/horizontal_difficulty_comparison.md")


ORDER = [
    "SORT",
    "ByteTrack (high-thresh)",
    "DeepSORT-query",
    "BoT-SORT-query",
    "Stage2 baseline",
    "Ours ReID+Motion",
]


def pct(value) -> str:
    return f"{float(value) * 100:.2f}"


def intfmt(value) -> str:
    return f"{int(round(float(value))):,}"


def main():
    with SOURCE.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: (r["difficulty"], ORDER.index(r["paper_name"]) if r["paper_name"] in ORDER else 999))
    lines = [
        "| 难度场景 | 方法 | 序列数 | HOTA@0.5 | MOTA | IDF1 | IDSW | Frag |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| {difficulty} | {paper_name} | {num_sequences} | {hota} | {mota} | {idf1} | {idsw} | {frag} |".format(
                difficulty=row["difficulty"],
                paper_name=row["paper_name"],
                num_sequences=intfmt(row["num_sequences"]),
                hota=pct(row["hota"]),
                mota=pct(row["mota"]),
                idf1=pct(row["idf1"]),
                idsw=intfmt(row["id_switches"]),
                frag=intfmt(row["fragments"]),
            )
        )
    note = (
        "\n\n说明：该表为本地 IoU=0.5 分组统计，用于分析不同关联策略在 dense interaction、"
        "fast flight、occlusion 和 normal/other 场景下的相对趋势；总体主表仍以 TrackEval 官方指标为准。\n"
    )
    OUT.write_text("\n".join(lines) + note, encoding="utf-8")
    print(f"MD={OUT}")


if __name__ == "__main__":
    main()
