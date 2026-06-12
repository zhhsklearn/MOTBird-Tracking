from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.spatial import cKDTree


ROOT = Path(r"F:\motbird")
PAPER = ROOT / "paper_draft" / "texstudio_motbird_animals_mdpi"
FIG = PAPER / "figures"
OUT = ROOT / "paper_draft" / "downstream_ecology"

STAGE2_TRACKER = Path(
    r"E:\motbird_runs_stage2_12ep_704_rerun_test\submit\default\BIRD_DARKLABEL\test\checkpoint_11\tracker"
)
REID_TRACKER = Path(
    r"E:\motbird_runs_stage3_ablation_reid_motion_test\submit\reid_motion\BIRD_DARKLABEL\test\checkpoint_7\tracker"
)
TEMPORAL_TRACKER = Path(
    r"E:\motbird_runs_stage3_temporal_ablation_selected_test_blendfix\test\checkpoint_7\k5_gru_b050\submit_outputs\submit\ts_k5_gru_b050\BIRD_DARKLABEL\test\checkpoint_7\tracker"
)
GT_ROOT = Path(
    r"E:\motbird_runs_stage2_12ep_704_rerun_test\eval\BIRD_DARKLABEL\test\checkpoint_11\trackeval\trackeval_mot_format\gt"
)

METHODS = [
    ("Stage2", STAGE2_TRACKER),
    ("ReID+Motion", REID_TRACKER),
    ("Temporal K=5", TEMPORAL_TRACKER),
]

PALETTE = {
    "Stage2": "#2F7894",
    "ReID": "#3FA071",
    "ReID+Motion": "#D95F02",
    "Temporal K=5": "#7F63A9",
    "Temporal": "#7F63A9",
    "baseline": "#8F9692",
    "ByteTrack-L": "#6AAED6",
    "grid": "#E3E8EC",
    "ink": "#26323D",
    "muted": "#738394",
}


def style_axes(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9AA7B1")
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(axis="both", colors=PALETTE["muted"], labelsize=9)
    ax.yaxis.grid(True, color=PALETTE["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def add_panel(ax, label):
    ax.text(-0.11, 1.08, label, transform=ax.transAxes, fontsize=14, fontweight="bold", color=PALETTE["ink"])


def savefig(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def annotate_bars(ax, bars, fmt="{:.2f}", offset=2):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            fmt.format(h),
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=PALETTE["ink"],
        )


def read_mot(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=["frame", "id", "x", "y", "w", "h", "conf"])
    rows = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            parts = raw.strip().split(",")
            if len(parts) < 6:
                continue
            try:
                frame = int(float(parts[0]))
                tid = int(float(parts[1]))
                x, y, w, h = map(float, parts[2:6])
                conf = float(parts[6]) if len(parts) > 6 else 1.0
            except ValueError:
                continue
            rows.append((frame, tid, x, y, w, h, conf))
    return pd.DataFrame(rows, columns=["frame", "id", "x", "y", "w", "h", "conf"])


def add_centers(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    out = df.copy()
    out["cx"] = out["x"] + out["w"] / 2
    out["cy"] = out["y"] + out["h"] / 2
    out["area"] = out["w"].clip(lower=1) * out["h"].clip(lower=1)
    return out


def iou_matrix(gt: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    gx1 = gt["x"].to_numpy()[:, None]
    gy1 = gt["y"].to_numpy()[:, None]
    gx2 = (gt["x"] + gt["w"]).to_numpy()[:, None]
    gy2 = (gt["y"] + gt["h"]).to_numpy()[:, None]
    px1 = pred["x"].to_numpy()[None, :]
    py1 = pred["y"].to_numpy()[None, :]
    px2 = (pred["x"] + pred["w"]).to_numpy()[None, :]
    py2 = (pred["y"] + pred["h"]).to_numpy()[None, :]
    ix1 = np.maximum(gx1, px1)
    iy1 = np.maximum(gy1, py1)
    ix2 = np.minimum(gx2, px2)
    iy2 = np.minimum(gy2, py2)
    inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
    ga = (gx2 - gx1) * (gy2 - gy1)
    pa = (px2 - px1) * (py2 - py1)
    union = ga + pa - inter
    return np.where(union > 0, inter / union, 0)


def greedy_match(gt: pd.DataFrame, pred: pd.DataFrame, thresh: float = 0.5) -> pd.DataFrame:
    if gt.empty or pred.empty:
        return pd.DataFrame(columns=["frame", "gt_id", "pred_id", "gt_cx", "gt_cy", "pred_cx", "pred_cy", "iou"])
    records = []
    gt = add_centers(gt)
    pred = add_centers(pred)
    for frame, gtf in gt.groupby("frame", sort=False):
        prf = pred[pred["frame"] == frame]
        if prf.empty:
            continue
        mat = iou_matrix(gtf, prf)
        pairs = []
        for gi, pi in zip(*np.where(mat >= thresh)):
            pairs.append((mat[gi, pi], gi, pi))
        pairs.sort(reverse=True)
        used_g: set[int] = set()
        used_p: set[int] = set()
        gtf_rows = list(gtf.itertuples(index=False))
        prf_rows = list(prf.itertuples(index=False))
        for val, gi, pi in pairs:
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi)
            used_p.add(pi)
            g = gtf_rows[gi]
            p = prf_rows[pi]
            records.append((frame, int(g.id), int(p.id), float(g.cx), float(g.cy), float(p.cx), float(p.cy), float(val)))
    return pd.DataFrame(records, columns=["frame", "gt_id", "pred_id", "gt_cx", "gt_cy", "pred_cx", "pred_cy", "iou"])


def duration_by_id(df: pd.DataFrame, id_col: str) -> dict[int, int]:
    if df.empty:
        return {}
    return df.groupby(id_col)["frame"].nunique().to_dict()


def path_by_id(df: pd.DataFrame, id_col: str, x_col: str, y_col: str) -> dict[int, float]:
    out = {}
    if df.empty:
        return out
    for tid, sub in df.sort_values([id_col, "frame"]).groupby(id_col):
        pts = sub[[x_col, y_col]].to_numpy(dtype=float)
        if len(pts) < 2:
            out[int(tid)] = 0.0
        else:
            out[int(tid)] = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    return out


def contact_edges(
    df: pd.DataFrame,
    id_col: str,
    x_col: str,
    y_col: str,
    frame_stride: int = 5,
) -> set[tuple[int, int]]:
    edges = set()
    if df.empty:
        return edges
    for _, sub in df.groupby("frame", sort=False):
        frame = int(sub["frame"].iloc[0])
        if frame_stride > 1 and frame % frame_stride != 0:
            continue
        arr = sub[[id_col, x_col, y_col]].dropna().to_numpy(dtype=float)
        if len(arr) < 2:
            continue
        tree = cKDTree(arr[:, 1:3])
        for i, j in tree.query_pairs(r=80):
            a, b = int(arr[i, 0]), int(arr[j, 0])
            if a == b:
                continue
            edges.add((a, b) if a < b else (b, a))
    return edges


def occupancy_hist(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    bins: int = 10,
    bounds: tuple[float, float] | None = None,
) -> tuple[np.ndarray, tuple[float, float]]:
    if df.empty:
        xmax, ymax = bounds or (1.0, 1.0)
        return np.zeros((bins, bins), dtype=float), (xmax, ymax)
    x = df[x_col].to_numpy(dtype=float)
    y = df[y_col].to_numpy(dtype=float)
    if bounds is None:
        xmax = max(1.0, np.nanpercentile(x, 99.5))
        ymax = max(1.0, np.nanpercentile(y, 99.5))
    else:
        xmax, ymax = bounds
    h, _, _ = np.histogram2d(np.clip(y, 0, ymax), np.clip(x, 0, xmax), bins=bins, range=[[0, ymax], [0, xmax]])
    s = h.sum()
    return (h / s if s > 0 else h), (xmax, ymax)


def mean_track_duration(df: pd.DataFrame, id_col: str) -> float:
    if df.empty:
        return 0.0
    return float(df.groupby(id_col)["frame"].nunique().mean())


def mean_track_path(df: pd.DataFrame, id_col: str, x_col: str, y_col: str) -> float:
    paths = path_by_id(df, id_col, x_col, y_col)
    return float(np.mean(list(paths.values()))) if paths else 0.0


def rel_mean_error(pred_value: float, gt_value: float) -> float:
    return abs(pred_value - gt_value) / max(1e-6, gt_value)


def majority_identity_map(matches: pd.DataFrame) -> dict[int, int]:
    if matches.empty:
        return {}
    mapping = {}
    for pred_id, sub in matches.groupby("pred_id"):
        counts = sub["gt_id"].value_counts()
        mapping[int(pred_id)] = int(counts.index[0])
    return mapping


def rel_abs_err(pred: dict[int, float], gt: dict[int, float]) -> float:
    vals = []
    for tid, gv in gt.items():
        if gv <= 0:
            continue
        vals.append(abs(pred.get(tid, 0.0) - gv) / gv)
    return float(np.mean(vals)) if vals else float("nan")


def jaccard_error(pred_edges: set[tuple[int, int]], gt_edges: set[tuple[int, int]]) -> float:
    if not pred_edges and not gt_edges:
        return 0.0
    return 1.0 - len(pred_edges & gt_edges) / max(1, len(pred_edges | gt_edges))


def analyze_downstream() -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    seq_dirs = sorted([p for p in GT_ROOT.iterdir() if (p / "gt" / "gt.txt").exists()])
    rows = []
    for seq_dir in seq_dirs:
        seq = seq_dir.name
        gt = add_centers(read_mot(seq_dir / "gt" / "gt.txt"))
        if gt.empty:
            continue
        gt_track_count = int(gt["id"].nunique())
        gt_mean_duration = mean_track_duration(gt, "id")
        gt_mean_path = mean_track_path(gt, "id", "cx", "cy")
        gt_edges = contact_edges(gt, "id", "cx", "cy")
        gt_heat, bounds = occupancy_hist(gt, "cx", "cy")
        for method, tracker_root in METHODS:
            pred = add_centers(read_mot(tracker_root / f"{seq}.txt"))
            matches = greedy_match(gt, pred, thresh=0.5)
            pred_mean_duration = mean_track_duration(matches, "pred_id")
            pred_mean_path = mean_track_path(matches, "pred_id", "pred_cx", "pred_cy")
            identity_map = majority_identity_map(matches)
            mapped = matches.copy()
            mapped["auto_gt_id"] = mapped["pred_id"].map(identity_map)
            pred_edges = contact_edges(mapped.dropna(subset=["auto_gt_id"]), "auto_gt_id", "pred_cx", "pred_cy")
            pred_heat, _ = occupancy_hist(
                matches.rename(columns={"pred_cx": "cx", "pred_cy": "cy"}), "cx", "cy", bounds=bounds
            )
            rows.append(
                {
                    "sequence": seq,
                    "method": method,
                    "gt_tracks": gt_track_count,
                    "gt_obs": len(gt),
                    "matched_obs": len(matches),
                    "coverage": len(matches) / max(1, len(gt)),
                    "gt_mean_duration": gt_mean_duration,
                    "pred_mean_duration": pred_mean_duration,
                    "gt_mean_path": gt_mean_path,
                    "pred_mean_path": pred_mean_path,
                    "dwell_time_mare": rel_mean_error(pred_mean_duration, gt_mean_duration),
                    "path_length_mare": rel_mean_error(pred_mean_path, gt_mean_path),
                    "contact_network_error": jaccard_error(pred_edges, gt_edges),
                    "occupancy_l1": float(np.abs(pred_heat - gt_heat).sum() / 2),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "downstream_metrics_per_sequence.csv", index=False)
    summary = (
        df.groupby("method")
        .agg(
            sequences=("sequence", "nunique"),
            coverage=("coverage", "mean"),
            dwell_time_mare=("dwell_time_mare", "mean"),
            path_length_mare=("path_length_mare", "mean"),
            contact_network_error=("contact_network_error", "mean"),
            occupancy_l1=("occupancy_l1", "mean"),
        )
        .reset_index()
    )
    summary["method"] = pd.Categorical(summary["method"], categories=[m for m, _ in METHODS], ordered=True)
    summary = summary.sort_values("method")
    summary.to_csv(OUT / "downstream_metrics_summary.csv", index=False)
    return summary


def plot_downstream(summary: pd.DataFrame):
    order = ["Stage2", "ReID+Motion", "Temporal K=5"]
    summary = summary.set_index("method").loc[order].reset_index()
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.0), constrained_layout=True)
    metrics = [
        ("dwell_time_mare", "Dwell-time error", "Mean absolute relative error", "a"),
        ("path_length_mare", "Path-length error", "Mean absolute relative error", "b"),
        ("contact_network_error", "Contact-network error", "1 - edge Jaccard", "c"),
        ("occupancy_l1", "Habitat-use heatmap error", "L1 distribution distance", "d"),
    ]
    colors = [PALETTE[m] for m in order]
    for ax, (col, title, ylabel, panel) in zip(axes.ravel(), metrics):
        vals = summary[col].to_numpy(dtype=float) * 100
        bars = ax.bar(order, vals, color=colors, width=0.58)
        style_axes(ax)
        add_panel(ax, panel)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=PALETTE["ink"], pad=8)
        ax.set_ylabel(ylabel + " (%)", fontsize=9, color=PALETTE["muted"])
        ax.set_ylim(max(0, min(vals) * 0.75), max(vals) * 1.18)
        annotate_bars(ax, bars, fmt="{:.1f}")
        ax.tick_params(axis="x", labelrotation=12)
    fig.suptitle("Downstream ecological summary errors after GT-matched tracking", x=0.03, y=1.02, ha="left", fontsize=15, fontweight="bold", color=PALETTE["ink"])
    savefig(FIG / "fig9_ecological_impact.png")


def plot_ablation():
    labels = ["Stage2", "ReID", "ReID+Motion", "Motion+Memory", "Full", "Temporal K=5"]
    idsw = np.array([2900, 2515, 1646, 2464, 2686, 1448], dtype=float)
    mota = np.array([20.59, 25.24, 25.92, 16.05, 18.53, 26.08], dtype=float)
    idf1 = np.array([52.49, 52.97, 53.19, 51.17, 50.69, 53.60], dtype=float)
    colors = [PALETTE["Stage2"], PALETTE["ReID"], PALETTE["ReID+Motion"], PALETTE["baseline"], PALETTE["baseline"], PALETTE["Temporal K=5"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    ax = axes[0]
    bars = ax.bar(labels, idsw, color=colors, width=0.62)
    style_axes(ax)
    add_panel(ax, "a")
    ax.set_title("TrackEval identity switches", loc="left", fontsize=12.5, fontweight="bold", color=PALETTE["ink"])
    ax.text(0.01, 0.94, "Lower is better; y-axis starts at 1000.", transform=ax.transAxes, fontsize=9, color=PALETTE["muted"])
    ax.set_ylabel("IDSW", fontsize=10, color=PALETTE["muted"])
    ax.set_ylim(1000, 3200)
    ax.set_yticks([1000, 1500, 2000, 2500, 3000])
    annotate_bars(ax, bars, fmt="{:.0f}")
    ax.tick_params(axis="x", labelrotation=18)
    ax = axes[1]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, mota, width=w, color=PALETTE["Stage2"], label="MOTA")
    b2 = ax.bar(x + w / 2, idf1, width=w, color=PALETTE["ReID"], label="IDF1")
    style_axes(ax)
    add_panel(ax, "b")
    ax.set_title("Detection-association balance", loc="left", fontsize=12.5, fontweight="bold", color=PALETTE["ink"])
    ax.set_ylabel("Score", fontsize=10, color=PALETTE["muted"])
    ax.set_xticks(x, labels, rotation=18)
    ax.set_ylim(10, 58)
    ax.legend(frameon=False, loc="upper right")
    fig.suptitle("TrackEval ablation of appearance, motion and temporal association", x=0.02, y=1.04, ha="left", fontsize=15, fontweight="bold", color=PALETTE["ink"])
    savefig(FIG / "fig3_trackeval_ablation.png")


def plot_horizontal():
    rows = pd.read_csv(ROOT / "paper_draft" / "same_detector_horizontal_comparison.csv")
    label_map = {
        "SORT": "SORT",
        "ByteTrack (high-thresh)": "ByteTrack-H",
        "DeepSORT-query": "DeepSORT-Q",
        "OC-SORT-style": "OC-SORT-S",
        "BoT-SORT-query": "BoT-SORT-Q",
        "Official OC-SORT": "Official\nOC-SORT",
        "Official BoT-SORT (ReID off)": "Official\nBoT-SORT",
        "ByteTrack (low=0.10)": "ByteTrack-L",
        "Stage2 baseline": "Stage2",
        "Ours ReID+Motion": "Ours",
    }
    labels = [label_map[x] for x in rows["method"]]
    colors = []
    for method in rows["method"]:
        if method == "Stage2 baseline":
            colors.append(PALETTE["Stage2"])
        elif method == "Ours ReID+Motion":
            colors.append(PALETTE["ReID+Motion"])
        elif "low=0.10" in method:
            colors.append(PALETTE["ByteTrack-L"])
        else:
            colors.append(PALETTE["baseline"])
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.8), constrained_layout=True)
    specs = [
        ("hota", "HOTA on bird test set", "HOTA", "a", False),
        ("idf1", "Identity F1", "IDF1", "b", False),
        ("idsw", "Identity switches", "IDSW", "c", True),
    ]
    for ax, (col, title, ylabel, panel, lower) in zip(axes, specs):
        vals = rows[col].astype(str).str.replace(",", "", regex=False).astype(float).to_numpy()
        bars = ax.bar(labels, vals, color=colors, width=0.64)
        style_axes(ax)
        add_panel(ax, panel)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=PALETTE["ink"])
        ax.text(0.99, 0.93, "lower better" if lower else "higher better", transform=ax.transAxes, ha="right", fontsize=9, color=PALETTE["muted"])
        ax.set_ylabel(ylabel, fontsize=10, color=PALETTE["muted"])
        if col in ("hota", "idf1"):
            ax.set_ylim(max(0, min(vals) - 8), max(vals) + 7)
        else:
            ax.set_ylim(1000, max(vals) * 1.08)
        annotate_bars(ax, bars, fmt="{:,.0f}" if col == "idsw" else "{:.2f}")
        ax.tick_params(axis="x", labelrotation=20)
    legend = [
        Patch(facecolor=PALETTE["baseline"], label="Baselines"),
        Patch(facecolor=PALETTE["ByteTrack-L"], label="ByteTrack-L"),
        Patch(facecolor=PALETTE["Stage2"], label="Stage2"),
        Patch(facecolor=PALETTE["ReID+Motion"], label="Ours"),
    ]
    axes[0].legend(handles=legend, frameon=False, ncol=4, loc="upper right", bbox_to_anchor=(1.0, 1.28))
    fig.suptitle("Same-detector association comparison", x=0.02, y=1.03, ha="left", fontsize=15, fontweight="bold", color=PALETTE["ink"])
    savefig(FIG / "fig2_horizontal_comparison.png")


def plot_runtime():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), constrained_layout=True)
    speed_labels = ["Stage2", "ReID+Motion"]
    fps = [20.47, 19.28]
    params = [59.1407, 59.2399]
    colors = [PALETTE["Stage2"], PALETTE["ReID+Motion"]]
    ax = axes[0]
    bars = ax.bar(speed_labels, fps, color=colors, width=0.58)
    style_axes(ax)
    add_panel(ax, "a")
    ax.set_title("End-to-end speed", loc="left", fontsize=12, fontweight="bold", color=PALETTE["ink"])
    ax.set_ylabel("FPS", fontsize=10, color=PALETTE["muted"])
    ax.set_ylim(16, 22)
    annotate_bars(ax, bars, fmt="{:.2f}")
    ax = axes[1]
    bars = ax.bar(speed_labels, params, color=colors, width=0.58)
    style_axes(ax)
    add_panel(ax, "b")
    ax.set_title("Model size", loc="left", fontsize=12, fontweight="bold", color=PALETTE["ink"])
    ax.set_ylabel("M parameters", fontsize=10, color=PALETTE["muted"])
    ax.set_ylim(58.9, 59.4)
    annotate_bars(ax, bars, fmt="{:.2f}")
    rows = pd.read_csv(ROOT / "paper_draft" / "same_detector_horizontal_comparison.csv")
    assoc = rows[rows["association_fps"] != "-"].copy()
    assoc["fps"] = assoc["association_fps"].astype(float)
    assoc = assoc[assoc["method"].isin(["SORT", "ByteTrack (high-thresh)", "DeepSORT-query", "Official OC-SORT", "Official BoT-SORT (ReID off)", "ByteTrack (low=0.10)"])]
    names = ["SORT", "BT-H", "DeepSORT-Q", "OC-SORT", "BoT-SORT", "BT-L"]
    ax = axes[2]
    bars = ax.bar(names, assoc["fps"].to_numpy(), color=[PALETTE["baseline"], PALETTE["baseline"], PALETTE["baseline"], PALETTE["baseline"], PALETTE["baseline"], PALETTE["ByteTrack-L"]], width=0.58)
    style_axes(ax)
    add_panel(ax, "c")
    ax.set_title("Association-only baselines", loc="left", fontsize=12, fontweight="bold", color=PALETTE["ink"])
    ax.set_ylabel("Association FPS", fontsize=10, color=PALETTE["muted"])
    ax.set_ylim(1500, 5200)
    annotate_bars(ax, bars, fmt="{:,.0f}")
    ax.tick_params(axis="x", labelrotation=25)
    fig.suptitle("Runtime and model complexity under matched reporting scopes", x=0.02, y=1.03, ha="left", fontsize=15, fontweight="bold", color=PALETTE["ink"])
    savefig(FIG / "fig7_runtime.png")


def main():
    summary = analyze_downstream()
    plot_ablation()
    plot_horizontal()
    plot_runtime()
    plot_downstream(summary)
    print(summary.to_string(index=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
