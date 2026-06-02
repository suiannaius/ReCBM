import argparse
import csv
import json
from pathlib import Path


MODEL_ORDER = [
    ("cbm", "CBM"),
    ("indcbm", "indCBM"),
    ("jcbm", "jointCBM"),
    ("cem", "CEM"),
    ("probcbm", "ProbCBM"),
    ("ecbm", "ECBM"),
    ("scbm", "SCBM"),
]


HEADER = [
    "dataset",
    "model",
    "source",
    "checkpoint",
    "raw_c_acc",
    "raw_c_f1",
    "raw_y_acc",
    "raw_y_f1",
    "relation_c_acc",
    "relation_c_f1",
    "relation_y_acc",
    "relation_y_f1",
    "delta_c_acc",
    "delta_c_f1",
    "delta_y_acc",
    "delta_y_f1",
    "source_path",
]


def _read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _as_float(value):
    if value is None:
        return ""
    return f"{float(value):.6f}"


def _delta(after, before):
    if after is None or before is None:
        return ""
    return f"{float(after) - float(before):.6f}"


def _ratio_zero_summary(path: Path):
    obj = _read_json(path)
    ratios = obj.get("ratios", [])
    if not ratios:
        raise ValueError(f"No ratios found in {path}")
    for item in ratios:
        ratio = float(item.get("ratio", item.get("summary", {}).get("ratio", -1)))
        if abs(ratio) < 1e-12:
            return item.get("summary", item)
    raise ValueError(f"No ratio=0 summary found in {path}")


def _plugin_row(outputs_root: Path, dataset: str, method_key: str, model_name: str):
    path = (
        outputs_root
        / dataset
        / method_key
        / "relation_plugin"
        / "hard_flip"
        / "relation_plugin_hard_flip_sweep.json"
    )
    if not path.exists():
        return None

    s = _ratio_zero_summary(path)
    raw_c_acc = s.get("c_raw_acc")
    raw_c_f1 = s.get("c_raw_f1")
    raw_y_acc = s.get("y_raw_h1_acc")
    raw_y_f1 = s.get("y_raw_h1_f1")

    # At ratio=0, the corrupted input is identical to the clean input, so this
    # is the clean relation-plugin output of the baseline task head.
    relation_c_acc = s.get("c_raw_refined_acc", s.get("c_raw_corrupted_refined_acc"))
    relation_c_f1 = s.get("c_raw_refined_f1", s.get("c_raw_corrupted_refined_f1"))
    relation_y_acc = s.get("y_raw_corrupted_refined_h1_acc")
    relation_y_f1 = s.get("y_raw_corrupted_refined_h1_f1")

    return _format_row(
        dataset=dataset,
        model=model_name,
        source="comparison_relation_plugin",
        checkpoint="",
        raw_c_acc=raw_c_acc,
        raw_c_f1=raw_c_f1,
        raw_y_acc=raw_y_acc,
        raw_y_f1=raw_y_f1,
        relation_c_acc=relation_c_acc,
        relation_c_f1=relation_c_f1,
        relation_y_acc=relation_y_acc,
        relation_y_f1=relation_y_f1,
        source_path=path,
    )


def _recbm_row(eval_root: Path, dataset: str, checkpoint: str):
    path = eval_root / dataset / f"test_metrics_{checkpoint}.json"
    if not path.exists():
        return None
    obj = _read_json(path)
    m = obj.get("metrics", obj)

    return _format_row(
        dataset=dataset,
        model="ReCBM",
        source="recbm_eval",
        checkpoint=checkpoint,
        raw_c_acc=m.get("c_raw_acc"),
        raw_c_f1=m.get("c_raw_f1"),
        raw_y_acc=m.get("y_raw_acc"),
        raw_y_f1=m.get("y_raw_f1"),
        relation_c_acc=m.get("c_acc"),
        relation_c_f1=m.get("c_f1"),
        relation_y_acc=m.get("y_acc"),
        relation_y_f1=m.get("y_f1"),
        source_path=path,
    )


def _format_row(
    dataset,
    model,
    source,
    checkpoint,
    raw_c_acc,
    raw_c_f1,
    raw_y_acc,
    raw_y_f1,
    relation_c_acc,
    relation_c_f1,
    relation_y_acc,
    relation_y_f1,
    source_path,
):
    return [
        dataset,
        model,
        source,
        checkpoint,
        _as_float(raw_c_acc),
        _as_float(raw_c_f1),
        _as_float(raw_y_acc),
        _as_float(raw_y_f1),
        _as_float(relation_c_acc),
        _as_float(relation_c_f1),
        _as_float(relation_y_acc),
        _as_float(relation_y_f1),
        _delta(relation_c_acc, raw_c_acc),
        _delta(relation_c_f1, raw_c_f1),
        _delta(relation_y_acc, raw_y_acc),
        _delta(relation_y_f1, raw_y_f1),
        str(source_path),
    ]


def _write_tsv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Summarize clean raw and relation-plugin/refined metrics for "
            "comparison CBM-family models plus ReCBM."
        )
    )
    parser.add_argument(
        "--datasets",
        default="skin,wbc",
        help="Comma-separated dataset names, e.g. skin,wbc.",
    )
    parser.add_argument(
        "--outputs-root",
        default="comparison_experiments/outputs",
        help="Root directory containing comparison experiment outputs.",
    )
    parser.add_argument(
        "--eval-root",
        default="eval_results",
        help="Root directory containing ReCBM eval result JSONs.",
    )
    parser.add_argument(
        "--recbm-checkpoint",
        default="last",
        choices=["last", "best"],
        help="Which ReCBM test_metrics_<checkpoint>.json to include.",
    )
    parser.add_argument(
        "--out-path",
        default="comparison_experiments/outputs/relation_plugin_clean_metrics_all_models.tsv",
        help="Output TSV path.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    outputs_root = Path(args.outputs_root)
    eval_root = Path(args.eval_root)
    rows = []
    missing = []

    for dataset in datasets:
        for method_key, model_name in MODEL_ORDER:
            row = _plugin_row(outputs_root, dataset, method_key, model_name)
            if row is None:
                missing.append(f"{dataset}/{method_key}/relation_plugin/hard_flip")
            else:
                rows.append(row)
        row = _recbm_row(eval_root, dataset, args.recbm_checkpoint)
        if row is None:
            missing.append(f"{dataset}/test_metrics_{args.recbm_checkpoint}.json")
        else:
            rows.append(row)

    out_path = Path(args.out_path)
    _write_tsv(out_path, rows)
    print(f"[saved] {out_path} ({len(rows)} rows)")
    for item in missing:
        print(f"[warn] missing {item}")


if __name__ == "__main__":
    main()
