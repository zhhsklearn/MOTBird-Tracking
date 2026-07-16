import argparse
import csv
import json
from pathlib import Path

import numpy as np


THRESHOLDS = [str(value) for value in range(5, 100, 5)]
METRICS = ("HOTA", "MOTA", "IDF1", "IDSW", "Frag")


def parse_args():
    parser = argparse.ArgumentParser(
        "Bootstrap TrackEval metrics by resampling complete test sequences."
    )
    parser.add_argument(
        "--method",
        action="append",
        required=True,
        metavar="NAME=CSV",
        help="Method name and TrackEval pedestrian_detailed.csv path.",
    )
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260716)
    return parser.parse_args()


def parse_method(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError(f"Expected NAME=CSV, got: {value}")
    name, path = value.split("=", 1)
    if not name.strip():
        raise ValueError(f"Empty method name in: {value}")
    return name.strip(), Path(path.strip())


def load_detailed_csv(path: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [row for row in reader if row["seq"] != "COMBINED"]
    sequence_names = [row["seq"] for row in rows]
    fields = {}
    required = [
        *(f"HOTA_TP___{t}" for t in THRESHOLDS),
        *(f"HOTA_FN___{t}" for t in THRESHOLDS),
        *(f"HOTA_FP___{t}" for t in THRESHOLDS),
        *(f"AssA___{t}" for t in THRESHOLDS),
        "CLR_FN",
        "CLR_FP",
        "IDSW",
        "GT_Dets",
        "IDTP",
        "IDFN",
        "IDFP",
        "Frag",
    ]
    for field in required:
        fields[field] = np.asarray([float(row[field]) for row in rows], dtype=np.float64)
    return sequence_names, fields


def aggregate(fields: dict[str, np.ndarray], indices: np.ndarray | None = None) -> dict[str, float]:
    def total(field: str) -> float:
        values = fields[field]
        return float(values.sum() if indices is None else values[indices].sum())

    hota_thresholds = []
    for threshold in THRESHOLDS:
        tp = total(f"HOTA_TP___{threshold}")
        fn = total(f"HOTA_FN___{threshold}")
        fp = total(f"HOTA_FP___{threshold}")
        ass_values = fields[f"AssA___{threshold}"]
        tp_values = fields[f"HOTA_TP___{threshold}"]
        if indices is None:
            ass_numerator = float((ass_values * tp_values).sum())
        else:
            ass_numerator = float((ass_values[indices] * tp_values[indices]).sum())
        det_a = tp / max(tp + fn + fp, 1.0)
        ass_a = ass_numerator / max(tp, 1.0)
        hota_thresholds.append(np.sqrt(det_a * ass_a))

    gt_dets = total("GT_Dets")
    idtp = total("IDTP")
    idfn = total("IDFN")
    idfp = total("IDFP")
    return {
        "HOTA": float(np.mean(hota_thresholds) * 100.0),
        "MOTA": float((1.0 - (total("CLR_FN") + total("CLR_FP") + total("IDSW")) / max(gt_dets, 1.0)) * 100.0),
        "IDF1": float(2.0 * idtp / max(2.0 * idtp + idfn + idfp, 1.0) * 100.0),
        "IDSW": total("IDSW"),
        "Frag": total("Frag"),
    }


def interval(values: np.ndarray) -> dict[str, float]:
    lower, upper = np.percentile(values, [2.5, 97.5])
    return {
        "lower": float(lower),
        "upper": float(upper),
        "bootstrap_mean": float(values.mean()),
    }


def fmt(metric: str, value: float) -> str:
    return f"{value:.0f}" if metric in {"IDSW", "Frag"} else f"{value:.2f}"


def main():
    args = parse_args()
    methods = dict(parse_method(value) for value in args.method)
    if args.reference not in methods:
        raise KeyError(f"Reference method '{args.reference}' was not supplied")

    loaded = {}
    reference_names = None
    for name, path in methods.items():
        sequence_names, fields = load_detailed_csv(path)
        if reference_names is None:
            reference_names = sequence_names
        elif sequence_names != reference_names:
            raise ValueError(f"Sequence order differs for method '{name}'")
        loaded[name] = {"path": str(path), "fields": fields}

    n_sequences = len(reference_names)
    rng = np.random.default_rng(args.seed)
    estimates = {name: aggregate(payload["fields"]) for name, payload in loaded.items()}
    distributions = {
        name: {metric: np.empty(args.samples, dtype=np.float64) for metric in METRICS}
        for name in methods
    }
    delta_distributions = {
        name: {metric: np.empty(args.samples, dtype=np.float64) for metric in METRICS}
        for name in methods
        if name != args.reference
    }

    for sample_index in range(args.samples):
        indices = rng.integers(0, n_sequences, size=n_sequences)
        sampled = {
            name: aggregate(payload["fields"], indices)
            for name, payload in loaded.items()
        }
        reference_metrics = sampled[args.reference]
        for name, metrics in sampled.items():
            for metric in METRICS:
                distributions[name][metric][sample_index] = metrics[metric]
                if name != args.reference:
                    delta_distributions[name][metric][sample_index] = metrics[metric] - reference_metrics[metric]

    results = {
        "reference": args.reference,
        "num_sequences": n_sequences,
        "bootstrap_samples": args.samples,
        "seed": args.seed,
        "methods": {},
    }
    for name in methods:
        method_result = {
            "detailed_csv": loaded[name]["path"],
            "metrics": {},
        }
        for metric in METRICS:
            method_result["metrics"][metric] = {
                "estimate": estimates[name][metric],
                **interval(distributions[name][metric]),
            }
            if name != args.reference:
                method_result["metrics"][metric]["paired_delta_vs_reference"] = {
                    "estimate": estimates[name][metric] - estimates[args.reference][metric],
                    **interval(delta_distributions[name][metric]),
                }
        results["methods"][name] = method_result

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "trackeval_bootstrap.json", "w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)

    csv_fields = [
        "method", "metric", "estimate", "ci_lower", "ci_upper",
        "delta_vs_reference", "delta_ci_lower", "delta_ci_upper",
    ]
    with open(output_dir / "trackeval_bootstrap.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for name, method_result in results["methods"].items():
            for metric, metric_result in method_result["metrics"].items():
                delta = metric_result.get("paired_delta_vs_reference", {})
                writer.writerow({
                    "method": name,
                    "metric": metric,
                    "estimate": metric_result["estimate"],
                    "ci_lower": metric_result["lower"],
                    "ci_upper": metric_result["upper"],
                    "delta_vs_reference": delta.get("estimate"),
                    "delta_ci_lower": delta.get("lower"),
                    "delta_ci_upper": delta.get("upper"),
                })

    lines = [
        "# Sequence-level bootstrap for TrackEval metrics",
        "",
        f"Reference: `{args.reference}`; sequences: {n_sequences}; resamples: {args.samples}; seed: {args.seed}.",
        "",
        "| Method | HOTA (95% CI) | MOTA (95% CI) | IDF1 (95% CI) | IDSW | Frag |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, method_result in results["methods"].items():
        cells = []
        for metric in METRICS:
            item = method_result["metrics"][metric]
            if metric in {"IDSW", "Frag"}:
                cells.append(fmt(metric, item["estimate"]))
            else:
                cells.append(
                    f"{fmt(metric, item['estimate'])} ({fmt(metric, item['lower'])}-{fmt(metric, item['upper'])})"
                )
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.extend(["", f"## Paired differences relative to {args.reference}", ""])
    for name, method_result in results["methods"].items():
        if name == args.reference:
            continue
        pieces = []
        for metric in METRICS:
            delta = method_result["metrics"][metric]["paired_delta_vs_reference"]
            pieces.append(
                f"{metric} {fmt(metric, delta['estimate'])} "
                f"[{fmt(metric, delta['lower'])}, {fmt(metric, delta['upper'])}]"
            )
        lines.append(f"- **{name}:** " + "; ".join(pieces) + ".")
    (output_dir / "trackeval_bootstrap.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
