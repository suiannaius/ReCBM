import argparse
import csv
import json
from pathlib import Path


DEFAULT_EXPERIMENTS = [
    "wbc_tune_a0",
    "wbc_tune_steps3",
    "wbc_tune_scale025",
    "cub112_tune_a0",
    "cub112_tune_steps5",
    "cub112_tune_scale025",
    "synthetic_tune_a0",
    "synthetic_tune_steps1",
    "synthetic_tune_scale025",
]

HEADER = [
    "experiment",
    "checkpoint",
    "dataset",
    "clean_gate",
    "c_acc",
    "c_raw_acc",
    "delta_c_acc",
    "c_f1",
    "c_raw_f1",
    "delta_c_f1",
    "y_acc",
    "y_raw_acc",
    "delta_y_acc",
    "y_f1",
    "y_raw_f1",
    "delta_y_f1",
    "target_note",
]


def read_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def metric(metrics, name):
    value = metrics.get(name)
    if value is None:
        raise KeyError(name)
    return float(value)


def fmt(value):
    if value is None:
        return ""
    return f"{float(value):.6f}"


def infer_dataset(obj, experiment):
    exp_name = obj.get("exp_name") or experiment
    config = obj.get("config") or {}
    data = config.get("data") or {}
    dataset = data.get("dataset")
    if dataset == "wbcatt":
        return "wbc"
    if dataset == "cub_112":
        return "cub112"
    if dataset:
        return str(dataset)
    if experiment.startswith("wbc"):
        return "wbc"
    if experiment.startswith("cub112"):
        return "cub112"
    if experiment.startswith("synthetic"):
        return "synthetic"
    return str(exp_name)


def target_note(dataset, y_acc):
    if dataset == "wbc":
        return "target>=0.9945" if y_acc >= 0.9945 else "below_wbc_old_recbm"
    if dataset == "cub112":
        return "target>=0.7270" if y_acc >= 0.7270 else "below_cub112_old_recbm"
    if dataset == "synthetic":
        return "clean_task_claim_ok" if y_acc >= 0.9970 else "prefer_robustness_claim"
    return ""


def summarize_file(experiment, checkpoint, path, c_acc_tol, c_f1_tol):
    obj = read_json(path)
    metrics = obj.get("metrics", obj)
    c_acc = metric(metrics, "c_acc")
    c_f1 = metric(metrics, "c_f1")
    y_acc = metric(metrics, "y_acc")
    y_f1 = metric(metrics, "y_f1")
    c_raw_acc = metric(metrics, "c_raw_acc")
    c_raw_f1 = metric(metrics, "c_raw_f1")
    y_raw_acc = metric(metrics, "y_raw_acc")
    y_raw_f1 = metric(metrics, "y_raw_f1")

    delta_c_acc = c_acc - c_raw_acc
    delta_c_f1 = c_f1 - c_raw_f1
    delta_y_acc = y_acc - y_raw_acc
    delta_y_f1 = y_f1 - y_raw_f1
    clean_gate = delta_c_acc >= -c_acc_tol and delta_c_f1 >= -c_f1_tol
    dataset = infer_dataset(obj, experiment)

    return [
        experiment,
        checkpoint,
        dataset,
        "PASS" if clean_gate else "FAIL",
        fmt(c_acc),
        fmt(c_raw_acc),
        fmt(delta_c_acc),
        fmt(c_f1),
        fmt(c_raw_f1),
        fmt(delta_c_f1),
        fmt(y_acc),
        fmt(y_raw_acc),
        fmt(delta_y_acc),
        fmt(y_f1),
        fmt(y_raw_f1),
        fmt(delta_y_f1),
        target_note(dataset, y_acc),
    ]


def sort_key(row):
    gate_rank = 0 if row[3] == "PASS" else 1
    dataset = row[2]
    return (dataset, gate_rank, -float(row[10]), row[0], row[1])


def write_tsv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows)


def print_table(rows):
    print("\t".join(HEADER))
    for row in rows:
        print("\t".join(row))


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Summarize ReCBM clean tuning runs and apply the clean concept gate: "
            "c_acc >= c_raw_acc - tol and c_f1 >= c_raw_f1 - tol."
        )
    )
    parser.add_argument(
        "--experiments",
        default=",".join(DEFAULT_EXPERIMENTS),
        help="Comma-separated exp_name values to read from eval_results/<exp_name>.",
    )
    parser.add_argument(
        "--eval-root",
        default="eval_results",
        help="Root directory containing test_metrics_best/last JSON files.",
    )
    parser.add_argument(
        "--checkpoints",
        default="best,last",
        help="Comma-separated checkpoint labels to summarize.",
    )
    parser.add_argument(
        "--c-acc-tol",
        type=float,
        default=0.001,
        help="Allowed c_acc drop from raw concepts.",
    )
    parser.add_argument(
        "--c-f1-tol",
        type=float,
        default=0.002,
        help="Allowed c_f1 drop from raw concepts.",
    )
    parser.add_argument(
        "--write-tsv",
        default=None,
        help="Optional TSV output path.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    eval_root = Path(args.eval_root)
    experiments = [x.strip() for x in args.experiments.split(",") if x.strip()]
    checkpoints = [x.strip() for x in args.checkpoints.split(",") if x.strip()]
    rows = []
    missing = []

    for experiment in experiments:
        for checkpoint in checkpoints:
            path = eval_root / experiment / f"test_metrics_{checkpoint}.json"
            if not path.exists():
                missing.append(str(path))
                continue
            rows.append(
                summarize_file(
                    experiment=experiment,
                    checkpoint=checkpoint,
                    path=path,
                    c_acc_tol=args.c_acc_tol,
                    c_f1_tol=args.c_f1_tol,
                )
            )

    rows.sort(key=sort_key)
    print_table(rows)
    if args.write_tsv:
        out_path = Path(args.write_tsv)
        write_tsv(out_path, rows)
        print(f"[saved] {out_path} ({len(rows)} rows)")
    for item in missing:
        print(f"[warn] missing {item}")


if __name__ == "__main__":
    main()
