"""Compare baseline, LSCD and LSCSBD best.pt on RGB and real IR validation sets."""

import argparse
import csv
from pathlib import Path

from ultralytics import YOLO

from size_recall import SIZE_LABELS, SizeRecallValidator, recall_at_budget


METRICS = (("mAP50", "map50"), ("AP75", "map75"), ("mAP50–95", "map"), ("Recall", "mr"))


def nonnegative_int(value):
    count = int(value)
    if count < 0:
        raise argparse.ArgumentTypeError("FP budget must be nonnegative")
    return count


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("/home/ot/Students/zx/yolo11-mixed-modality"))
    parser.add_argument("--weights", type=Path, default=root / "falling-detection2/yolo11-real-rgb-ir-mixed-lscsbd-640/weights/best.pt")
    parser.add_argument("--baseline-weights", type=Path)
    lscd = parser.add_mutually_exclusive_group()
    lscd.add_argument("--lscd-weights", type=Path)
    lscd.add_argument("--skip-lscd", action="store_true", help="Evaluate only the baseline and LSCSBD")
    parser.add_argument("--device", default="1")
    parser.add_argument("--fp-budget-rgb", type=nonnegative_int, default=216)
    parser.add_argument("--fp-budget-ir", type=nonnegative_int, default=216)
    parser.add_argument("--output-dir", type=Path, default=root / "falling-detection2/lscsbd-validation")
    args = parser.parse_args()
    experiments = {
        "基线": args.baseline_weights or args.dataset_root / "falling-detection2/yolo11-real-rgb-ir-mixed-640/weights/best.pt",
    }
    if not args.skip_lscd:
        lscd_run = root.parent / "yolo11-mixed-modality-lscd/falling-detection2/yolo11-real-rgb-ir-mixed-lscd-640"
        experiments["LSCD"] = args.lscd_weights or lscd_run / "weights/best.pt"
        if not experiments["LSCD"].is_file():
            parser.error(f"找不到 LSCD 权重 {experiments['LSCD']}，可用 --lscd-weights 指定路径或使用 --skip-lscd。")
    experiments["LSCSBD"] = args.weights
    model_names = tuple(experiments)
    datasets = {"RGB": args.dataset_root / "data_rgb.yaml", "真实 IR": args.dataset_root / "data.yaml"}
    for path in (*experiments.values(), *datasets.values()):
        if not path.is_file():
            raise FileNotFoundError(path)

    scores, size_stats = {}, {}
    budgets = {"RGB": args.fp_budget_rgb, "真实 IR": args.fp_budget_ir}
    for name, weights in experiments.items():
        print(f"{name}: {weights}", flush=True)
        for modality, data in datasets.items():
            def make_validator(**kwargs):
                validator = SizeRecallValidator(**kwargs)
                size_stats[name, modality] = validator
                return validator

            metrics = YOLO(str(weights)).val(
                validator=make_validator, data=str(data), split="val", imgsz=640, batch=4, workers=0,
                conf=0.001, iou=0.7, max_det=300,
                device=args.device, plots=False,
                project=str(args.output_dir),
                name=f"{'baseline' if name == '基线' else name.lower()}-{'rgb' if modality == 'RGB' else 'ir'}",
                exist_ok=True,
            ).box
            scores[name, modality] = {attr: float(getattr(metrics, attr)) for _, attr in METRICS}

    deltas = [f"较{name}（百分点）" for name in model_names[:-1]]
    header = ["验证集", "指标", *model_names, *deltas]
    rows = []
    for modality in datasets:
        for label, attr in METRICS:
            values = [scores[name, modality][attr] for name in model_names]
            rows.append([modality, label, *(f"{v:.4f}" for v in values),
                         *(f"{(values[-1] - v) * 100:+.2f}" for v in values[:-1])])

    table = markdown_table(header, rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison.md").write_text(table + "\n", encoding="utf-8")
    with (args.output_dir / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    print("\n" + table, flush=True)
    size_table = build_size_table(size_stats, budgets, model_names)
    (args.output_dir / "size_recall.md").write_text(size_table + "\n", encoding="utf-8")
    print("\n" + size_table, flush=True)
    print(f"\nSaved both comparisons to {args.output_dir}", flush=True)


def markdown_table(header, rows):
    separator = "|---|---|" + "---:|" * (len(header) - 2)
    return "\n".join([
        "| " + " | ".join(header) + " |",
        separator,
        *("| " + " | ".join(row) + " |" for row in rows),
    ])


def build_size_table(size_stats, budgets, model_names):
    header = ["验证集", "短边（px）", "目标数",
              *(f"{name}召回" for name in model_names),
              *(f"较{name}（百分点）" for name in model_names[:-1])]
    rows = []
    operating_points = []
    for modality, budget in budgets.items():
        totals = size_stats[model_names[0], modality].targets
        counts = []
        points = []
        for name in model_names:
            stats = size_stats[name, modality]
            if (totals != stats.targets).any():
                raise ValueError(f"{modality}: target counts differ between baseline and {name}")
            tp, fp, confidence = recall_at_budget(stats.detections, budget)
            counts.append(tp)
            cutoff = "无保留预测" if confidence is None else f"置信度 ≥ {confidence:.9g}"
            points.append(f"{name}实际 FP {fp}（{cutoff}）")
        for label, total, *values in zip(SIZE_LABELS, totals, *counts):
            if total:
                recalls = [f"{v / total:.2%}" for v in values]
                differences = [f"{(values[-1] - v) * 100 / total:+.2f}" for v in values[:-1]]
            else:
                recalls = ["—"] * len(values)
                differences = ["—"] * (len(values) - 1)
            rows.append([modality, label, str(total), *recalls, *differences])
        operating_points.append(f"- {modality} FP 上限 {budget}。" + "，".join(points) + "。")
    description = "按 640 验证输入上的真值框短边分组，分数降序进行一对一 IoU≥0.50 匹配。"
    return "\n".join([description, "", markdown_table(header, rows), "", *operating_points])


if __name__ == "__main__":
    main()
