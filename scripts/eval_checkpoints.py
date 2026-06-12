"""
eval_checkpoints.py
===================
对指定的多个 checkpoint 依次做推理 + 评估，汇总结果到 CSV。

用法（在 F:/motbird 目录下执行）：
    python eval_checkpoints.py --config-path <config.yaml路径> --checkpoints 6 8 10

配置文件里必须已有：
    INFERENCE_DATASET、INFERENCE_SPLIT、INFERENCE_GROUP、DATA_ROOT
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path


# ── 参数 ────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config-path", required=True,
                   help="yaml 配置文件路径，e.g. configs/r50_...yaml")
    p.add_argument("--runs-dir", default=r"E:\motbird_runs",
                   help="checkpoint 根目录，下面有 checkpoint_6.pth 等")
    p.add_argument("--checkpoints", nargs="+", type=int, default=[6, 8, 10],
                   help="要评估的 epoch 编号列表")
    p.add_argument("--outputs-dir", default=None,
                   help="推理输出目录，默认和 runs-dir 同级的 eval_outputs/")
    p.add_argument("--iou-thresh", type=float, default=0.5)
    p.add_argument("--split", default=None,
                   help="覆盖 config 里的 INFERENCE_SPLIT（如 val / test）")
    return p.parse_args()


# ── 工具 ────────────────────────────────────────────────────────────────────

def load_yaml_key(config_path: str, key: str):
    """从 yaml 里提取单个 key（不引入 pyyaml 依赖的简单版本）。"""
    with open(config_path, encoding="utf-8") as f:
        for line in f:
            m = re.match(rf"^\s*{key}\s*:\s*(.+)", line)
            if m:
                val = m.group(1).strip().strip('"').strip("'")
                return val
    return None


def run(cmd, env=None):
    print("\n▶", " ".join(str(c) for c in cmd))
    r = subprocess.run(cmd, env=env or os.environ.copy(), check=True)
    return r


def parse_metrics_from_dir(eval_dir: Path):
    """
    从 evaluate_detection.py 写出的 metrics.json（或同等文件）读取指标。
    如果找不到，返回 None。
    """
    for fname in ("metrics.json", "results.json", "eval_results.json"):
        p = eval_dir / fname
        if p.exists():
            with open(p) as f:
                return json.load(f)

    # 退而求其次：扫描所有 .json
    for p in eval_dir.glob("*.json"):
        try:
            with open(p) as f:
                data = json.load(f)
            # 找包含 precision/recall/f1 的字典
            if any(k in data for k in ("precision", "recall", "f1", "F1")):
                return data
        except Exception:
            pass

    # 再退一步：扫描 *.txt，正则提取
    for p in eval_dir.glob("*.txt"):
        text = p.read_text(errors="ignore")
        metrics = {}
        for k in ("precision", "recall", "f1", "F1"):
            m = re.search(rf"{k}\s*[=:]\s*([0-9.]+)", text, re.IGNORECASE)
            if m:
                metrics[k.lower()] = float(m.group(1))
        if metrics:
            return metrics
    return None


# ── 主流程 ──────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    config_path = Path(args.config_path).resolve()
    runs_dir = Path(args.runs_dir)
    outputs_dir = Path(args.outputs_dir) if args.outputs_dir else runs_dir.parent / "eval_outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # 从 config 里读取必要字段
    inference_dataset = load_yaml_key(str(config_path), "INFERENCE_DATASET")
    inference_split   = args.split or load_yaml_key(str(config_path), "INFERENCE_SPLIT")
    inference_group   = load_yaml_key(str(config_path), "INFERENCE_GROUP")
    data_root         = load_yaml_key(str(config_path), "DATA_ROOT")

    print(f"\n{'='*60}")
    print(f"  Config       : {config_path}")
    print(f"  Dataset      : {inference_dataset}  Split: {inference_split}")
    print(f"  Checkpoints  : {args.checkpoints}")
    print(f"  Outputs      : {outputs_dir}")
    print(f"{'='*60}\n")

    child_env = os.environ.copy()
    child_env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    child_env.setdefault("MKL_SERVICE_FORCE_INTEL", "1")

    summary_rows = []

    for ep in args.checkpoints:
        ckpt_path = runs_dir / f"checkpoint_{ep}.pth"
        if not ckpt_path.exists():
            print(f"[SKIP] checkpoint_{ep}.pth 不存在: {ckpt_path}")
            continue

        model_name = f"checkpoint_{ep}"
        ep_outputs = outputs_dir / model_name
        ep_outputs.mkdir(parents=True, exist_ok=True)

        print(f"\n{'─'*50}")
        print(f"  正在处理 checkpoint_{ep} ...")
        print(f"{'─'*50}")

        # ── 1. 推理 (submit_and_evaluate.py) ──
        submit_cmd = [
            sys.executable,
            "submit_and_evaluate.py",
            "--config-path",      str(config_path),
            "--inference-model",  str(ckpt_path),
            "--outputs-dir",      str(ep_outputs),
            "--inference-dataset", inference_dataset,
            "--inference-split",  inference_split,
        ]
        try:
            run(submit_cmd, env=child_env)
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] submit_and_evaluate 失败 (epoch {ep}): {e}")
            continue

        # ── 2. 评估 (evaluate_detection.py) ──
        tracker_dir = (
            ep_outputs / "submit" / inference_group /
            inference_dataset / inference_split / model_name / "tracker"
        )
        eval_output_dir = (
            ep_outputs / "eval" / inference_dataset / inference_split / model_name
        )
        eval_output_dir.mkdir(parents=True, exist_ok=True)

        eval_cmd = [
            sys.executable,
            "evaluate_detection.py",
            "--dataset-root", str(Path(data_root) / inference_dataset),
            "--split",         inference_split,
            "--tracker-dir",   str(tracker_dir),
            "--output-dir",    str(eval_output_dir),
            "--iou-thresh",    str(args.iou_thresh),
        ]
        try:
            run(eval_cmd, env=child_env)
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] evaluate_detection 失败 (epoch {ep}): {e}")

        # ── 3. 读取指标 ──
        metrics = parse_metrics_from_dir(eval_output_dir)
        row = {"checkpoint": f"checkpoint_{ep}"}
        if metrics:
            row.update({k: round(float(v), 4) for k, v in metrics.items()
                        if isinstance(v, (int, float))})
            print(f"\n  ✅ Epoch {ep} 指标: {row}")
        else:
            print(f"  ⚠️  未能自动解析 epoch {ep} 的指标，请手动查看 {eval_output_dir}")
        summary_rows.append(row)

    # ── 4. 汇总 CSV ──
    if summary_rows:
        csv_path = outputs_dir / "checkpoint_comparison.csv"
        all_keys = list(dict.fromkeys(k for row in summary_rows for k in row))
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(summary_rows)
        print(f"\n{'='*60}")
        print(f"  汇总 CSV 已保存: {csv_path}")
        print(f"{'='*60}")
        # 打印表格
        col_w = max(len(k) for k in all_keys) + 2
        header = "".join(k.ljust(col_w) for k in all_keys)
        print(header)
        print("-" * len(header))
        for row in summary_rows:
            print("".join(str(row.get(k, "")).ljust(col_w) for k in all_keys))


if __name__ == "__main__":
    main()
