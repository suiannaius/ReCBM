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
    "c_acc",
    "c_f1",
    "y_acc",
    "y_f1",
]


def _read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _as_float(value):
    if value is None:
        return ""
    return f"{float(value):.6f}"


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


def _plugin_rows(outputs_root: Path, dataset: str, method_key: str, model_name: str):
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

    return _format_rows(
        dataset=dataset,
        model=model_name,
        raw_c_acc=raw_c_acc,
        raw_c_f1=raw_c_f1,
        raw_y_acc=raw_y_acc,
        raw_y_f1=raw_y_f1,
        relation_c_acc=relation_c_acc,
        relation_c_f1=relation_c_f1,
        relation_y_acc=relation_y_acc,
        relation_y_f1=relation_y_f1,
    )


def _recbm_rows(eval_root: Path, dataset: str, checkpoint: str):
    path = eval_root / dataset / f"test_metrics_{checkpoint}.json"
    if not path.exists():
        return None
    obj = _read_json(path)
    m = obj.get("metrics", obj)

    return _format_rows(
        dataset=dataset,
        model="ReCBM",
        raw_c_acc=m.get("c_raw_acc"),
        raw_c_f1=m.get("c_raw_f1"),
        raw_y_acc=m.get("y_raw_acc"),
        raw_y_f1=m.get("y_raw_f1"),
        relation_c_acc=m.get("c_acc"),
        relation_c_f1=m.get("c_f1"),
        relation_y_acc=m.get("y_acc"),
        relation_y_f1=m.get("y_f1"),
    )


def _format_rows(
    dataset,
    model,
    raw_c_acc,
    raw_c_f1,
    raw_y_acc,
    raw_y_f1,
    relation_c_acc,
    relation_c_f1,
    relation_y_acc,
    relation_y_f1,
):
    return [
        [
            dataset,
            model,
            "baseline",
            _as_float(raw_c_acc),
            _as_float(raw_c_f1),
            _as_float(raw_y_acc),
            _as_float(raw_y_f1),
        ],
        [
            dataset,
            model,
            "relation",
            _as_float(relation_c_acc),
            _as_float(relation_c_f1),
            _as_float(relation_y_acc),
            _as_float(relation_y_f1),
        ],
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
            method_rows = _plugin_rows(outputs_root, dataset, method_key, model_name)
            if method_rows is None:
                missing.append(f"{dataset}/{method_key}/relation_plugin/hard_flip")
            else:
                rows.extend(method_rows)
        recbm_rows = _recbm_rows(eval_root, dataset, args.recbm_checkpoint)
        if recbm_rows is None:
            missing.append(f"{dataset}/test_metrics_{args.recbm_checkpoint}.json")
        else:
            rows.extend(recbm_rows)

    out_path = Path(args.out_path)
    _write_tsv(out_path, rows)
    print(f"[saved] {out_path} ({len(rows)} rows)")
    for item in missing:
        print(f"[warn] missing {item}")


if __name__ == "__main__":
    main()
