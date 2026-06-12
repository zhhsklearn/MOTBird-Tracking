"""
sweep_thresholds.py
===================
在给定 checkpoint 上扫描 DET_THRESH × NEWBORN_THRESH 的组合，
不重训，输出每组的 Precision / Recall / F1，找到最优阈值组合。

用法：
    python sweep_thresholds.py \
        --config-path   configs/r50_...yaml \
        --checkpoint    "E:/motbird_runs/checkpoint_10.pth" \
        --split         val \
        --det-thresholds   0.15 0.2 0.25 0.3 0.35 \
        --newborn-thresholds 0.4 0.5 0.6 \
        --outputs-dir   "E:/motbird_runs/sweep_results"

脚本会：
  1. 对每组 (DET_THRESH, NEWBORN_THRESH) 临时写一份 yaml
  2. 调用 submit_and_evaluate.py 做推理
  3. 调用 evaluate_detection.py 做评估
  4. 汇总所有组合 → sweep_results.csv + 热力图 PNG
"""

import argparse
import copy
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
from itertools import product
from pathlib import Path

# ── 参数 ────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config-path",   required=True)
    p.add_argument("--checkpoint",    required=True,
                   help="待评估的 checkpoint 路径")
    p.add_argument("--split",         default=None,
                   help="覆盖 config 里的 INFERENCE_SPLIT（推荐用 val）")
    p.add_argument("--det-thresholds", nargs="+", type=float,
                   default=[0.15, 0.2, 0.25, 0.3, 0.35])
    p.add_argument("--newborn-thresholds", nargs="+", type=float,
                   default=[0.4, 0.5, 0.6])
    p.add_argument("--outputs-dir",   default=None,
                   help="扫描结果输出目录，默认在 checkpoint 同级目录下")
    p.add_argument("--iou-thresh",    type=float, default=0.5)
    p.add_argument("--no-plot",       action="store_true",
                   help="不生成热力图（无 matplotlib 时使用）")
    return p.parse_args()


# ── YAML 工具 ────────────────────────────────────────────────────────────────

def load_yaml_text(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def set_yaml_key(yaml_text: str, key: str, value) -> str:
    """替换 yaml 里的 key 值（简单行级替换，不处理嵌套）。"""
    pattern = rf"^(\s*{key}\s*:\s*).*$"
    replacement = rf"\g<1>{value}"
    new_text, n = re.subn(pattern, replacement, yaml_text, flags=re.MULTILINE)
    if n == 0:
        # 末尾追加
        new_text = yaml_text.rstrip() + f"\n{key}: {value}\n"
    return new_text


def read_yaml_key(yaml_text: str, key: str):
    m = re.search(rf"^\s*{key}\s*:\s*(.+)", yaml_text, re.MULTILINE)
    return m.group(1).strip().strip('"').strip("'") if m else None


def write_temp_yaml(yaml_text: str) -> str:
    fd, path = tempfile.mkstemp(suffix=".yaml", prefix="sweep_")
    os.close(fd)
    with open(path, "w", encoding="utf-8") as f:
        f.write(yaml_text)
    return path


# ── 指标解析 ────────────────────────────────────────────────────────────────

def parse_metrics(eval_dir: Path):
    """从 evaluate_detection.py 输出目录中解析 P/R/F1。"""
    for fname in ("summary.json", "metrics.json", "results.json", "eval_results.json"):
        p = eval_dir / fname
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            prec = data.get("precision", data.get("AP", data.get("ap")))
            rec  = data.get("recall",    data.get("AR", data.get("ar")))
            f1   = data.get("f1",        data.get("F1"))
            mean_iou = data.get("mean_iou")
            tp = data.get("tp")
            fp = data.get("fp")
            fn = data.get("fn")
            if f1 is None and prec is not None and rec is not None:
                denom = prec + rec
                f1 = 2 * prec * rec / denom if denom > 0 else 0.0
            return dict(
                precision=prec,
                recall=rec,
                f1=f1,
                mean_iou=mean_iou,
                tp=tp,
                fp=fp,
                fn=fn,
            )

    # 扫描 txt 文件
    for p in eval_dir.glob("*.txt"):
        text = p.read_text(errors="ignore")
        metrics = {}
        for k in ("precision", "recall", "f1", "F1", "AP", "AR"):
            m = re.search(rf"{k}\s*[=:]\s*([0-9.]+)", text, re.IGNORECASE)
            if m:
                metrics[k.lower()] = float(m.group(1))
        if "precision" in metrics or "recall" in metrics:
            if "f1" not in metrics:
                p_ = metrics.get("precision", 0)
                r_ = metrics.get("recall", 0)
                metrics["f1"] = 2 * p_ * r_ / (p_ + r_) if (p_ + r_) > 0 else 0
            return metrics
    return {}


# ── 热力图 ──────────────────────────────────────────────────────────────────

def make_heatmap(rows, det_thresholds, newborn_thresholds, out_dir: Path):
    try:
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  ⚠️  matplotlib / numpy 未安装，跳过热力图生成。")
        return

    det_list = sorted(set(det_thresholds))
    nb_list  = sorted(set(newborn_thresholds))
    metrics_to_plot = ["f1", "precision", "recall"]

    for metric in metrics_to_plot:
        grid = np.full((len(nb_list), len(det_list)), float("nan"))
        for row in rows:
            try:
                di = det_list.index(row["det_thresh"])
                ni = nb_list.index(row["newborn_thresh"])
                grid[ni, di] = float(row.get(metric, float("nan")))
            except (ValueError, KeyError):
                pass

        fig, ax = plt.subplots(figsize=(max(5, len(det_list) * 1.2), max(4, len(nb_list))))
        im = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(det_list)))
        ax.set_xticklabels([str(x) for x in det_list])
        ax.set_yticks(range(len(nb_list)))
        ax.set_yticklabels([str(x) for x in nb_list])
        ax.set_xlabel("DET_THRESH")
        ax.set_ylabel("NEWBORN_THRESH")
        ax.set_title(f"Threshold Sweep — {metric.upper()}")
        plt.colorbar(im, ax=ax)

        # 在格子里标注数值
        for ni in range(len(nb_list)):
            for di in range(len(det_list)):
                v = grid[ni, di]
                if not np.isnan(v):
                    ax.text(di, ni, f"{v:.3f}", ha="center", va="center",
                            color="black", fontsize=8)

        out_path = out_dir / f"sweep_{metric}.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"  ✅ 热力图保存: {out_path}")


# ── 主流程 ──────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    config_path  = Path(args.config_path).resolve()
    ckpt_path    = Path(args.checkpoint).resolve()

    if not ckpt_path.exists():
        print(f"[ERROR] checkpoint 不存在: {ckpt_path}")
        sys.exit(1)

    base_yaml = load_yaml_text(str(config_path))
    inference_dataset = read_yaml_key(base_yaml, "INFERENCE_DATASET")
    inference_split   = args.split or read_yaml_key(base_yaml, "INFERENCE_SPLIT")
    inference_group   = read_yaml_key(base_yaml, "INFERENCE_GROUP")
    data_root         = read_yaml_key(base_yaml, "DATA_ROOT")

    outputs_dir = Path(args.outputs_dir) if args.outputs_dir \
        else ckpt_path.parent / "sweep_results"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    combos = list(product(args.det_thresholds, args.newborn_thresholds))

    print(f"\n{'='*60}")
    print(f"  Checkpoint    : {ckpt_path.name}")
    print(f"  Split         : {inference_split}")
    print(f"  DET_THRESH    : {args.det_thresholds}")
    print(f"  NEWBORN_THRESH: {args.newborn_thresholds}")
    print(f"  组合总数      : {len(combos)}")
    print(f"  输出目录      : {outputs_dir}")
    print(f"{'='*60}\n")

    child_env = os.environ.copy()
    child_env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    child_env.setdefault("MKL_SERVICE_FORCE_INTEL", "1")

    summary_rows = []
    best_f1, best_combo = -1, None

    for det_t, nb_t in combos:
        tag = f"det{det_t}_nb{nb_t}"
        print(f"\n{'─'*50}")
        print(f"  ▶ DET_THRESH={det_t}  NEWBORN_THRESH={nb_t}")

        # 修改 yaml
        yaml_text = copy.copy(base_yaml)
        yaml_text = set_yaml_key(yaml_text, "DET_THRESH", det_t)
        yaml_text = set_yaml_key(yaml_text, "NEWBORN_THRESH", nb_t)
        yaml_text = set_yaml_key(yaml_text, "INFERENCE_SPLIT", inference_split)
        tmp_yaml = write_temp_yaml(yaml_text)

        combo_out = outputs_dir / tag
        combo_out.mkdir(parents=True, exist_ok=True)

        # submit_and_evaluate.py names the model directory from the checkpoint
        # filename only, so keep this in sync with its output layout.
        model_name = ckpt_path.stem

        # 1. 推理
        submit_cmd = [
            sys.executable, "submit_and_evaluate.py",
            "--config-path",       tmp_yaml,
            "--inference-model",   str(ckpt_path),
            "--outputs-dir",       str(combo_out),
            "--inference-dataset", inference_dataset,
            "--inference-split",   inference_split,
        ]
        try:
            print("  推理中...")
            subprocess.run(submit_cmd, check=True, env=child_env)
        except subprocess.CalledProcessError as e:
            print(f"  [ERROR] submit 失败: {e}")
            os.unlink(tmp_yaml)
            continue

        # 2. 评估
        tracker_dir = (
            combo_out / "submit" / inference_group /
            inference_dataset / inference_split / model_name / "tracker"
        )
        eval_out = combo_out / "eval"
        eval_out.mkdir(parents=True, exist_ok=True)

        eval_cmd = [
            sys.executable, "evaluate_detection.py",
            "--dataset-root", str(Path(data_root) / inference_dataset),
            "--split",        inference_split,
            "--tracker-dir",  str(tracker_dir),
            "--output-dir",   str(eval_out),
            "--iou-thresh",   str(args.iou_thresh),
        ]
        try:
            print("  评估中...")
            subprocess.run(eval_cmd, check=True, env=child_env)
        except subprocess.CalledProcessError as e:
            print(f"  [ERROR] eval 失败: {e}")

        os.unlink(tmp_yaml)

        # 3. 读取指标
        metrics = parse_metrics(eval_out)
        row = {
            "det_thresh":     det_t,
            "newborn_thresh": nb_t,
            **{k: round(float(v), 4) for k, v in metrics.items() if v is not None},
        }
        summary_rows.append(row)

        f1 = metrics.get("f1", 0) or 0
        prec = metrics.get("precision", "?")
        rec  = metrics.get("recall",    "?")
        print(f"  结果: Precision={prec}  Recall={rec}  F1={f1:.4f}")

        if f1 > best_f1:
            best_f1    = f1
            best_combo = (det_t, nb_t)

    # ── 汇总 ──
    if not summary_rows:
        print("\n[ERROR] 没有成功完成的组合，无法生成汇总。")
        sys.exit(1)

    csv_path = outputs_dir / "sweep_results.csv"
    all_keys = list(dict.fromkeys(k for r in summary_rows for k in r))
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(summary_rows)

    # 排序打印
    sorted_rows = sorted(summary_rows, key=lambda r: r.get("f1", 0), reverse=True)

    print(f"\n{'='*60}")
    print(f"  阈值扫描完成！最优组合（F1 降序）：")
    print(f"{'─'*60}")
    header = f"{'DET':>8} {'NEWBORN':>10} {'Precision':>12} {'Recall':>10} {'F1':>8}"
    print(header)
    print("─" * len(header))
    for r in sorted_rows:
        print(f"  {r['det_thresh']:>6}  {r['newborn_thresh']:>10}"
              f"  {r.get('precision','?'):>10}  {r.get('recall','?'):>8}  {r.get('f1','?'):>6}")

    if best_combo:
        print(f"\n  🏆 最优: DET_THRESH={best_combo[0]}  "
              f"NEWBORN_THRESH={best_combo[1]}  F1={best_f1:.4f}")
        # 写最优配置提示
        best_hint = outputs_dir / "best_thresholds.txt"
        best_hint.write_text(
            f"DET_THRESH: {best_combo[0]}\nNEWBORN_THRESH: {best_combo[1]}\nF1: {best_f1:.4f}\n",
            encoding="utf-8",
        )
        print(f"  已写入: {best_hint}")

    print(f"  CSV: {csv_path}")
    print(f"{'='*60}")

    # ── 热力图 ──
    if not args.no_plot:
        make_heatmap(summary_rows, args.det_thresholds, args.newborn_thresholds, outputs_dir)


if __name__ == "__main__":
    main()
