import argparse
import csv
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


DEFAULT_EXPERIMENTS = [
    "hard_flip",
    "missing",
    "intervention_concept",
    "intervention_uncertainty",
    "recovery_concept",
    "recovery_uncertainty",
    "random_uncertainty_recovery",
]


EXPERIMENT_FILE_LABELS = {
    "hard_flip": "01_flip",
    "missing": "02_missing",
    "intervention_concept": "03_intervene_c",
    "intervention_uncertainty": "04_intervene_u",
    "recovery_concept": "05_recovery_c",
    "recovery_uncertainty": "06_recovery_u",
    "random_uncertainty_recovery": "07_random_recovery_u",
}


ALL_EXPERIMENTS_FILE_LABEL = "08_all_experiments"


def _experiment_file_label(experiment: str) -> str:
    return EXPERIMENT_FILE_LABELS.get(experiment, f"90_{experiment}")


def _table_path(outputs_root: Path, dataset: str, method_key: str, experiment: str) -> Path:
    return (
        outputs_root
        / dataset
        / method_key
        / "relation_plugin"
        / experiment
        / f"relation_plugin_{experiment}_sweep_table.tsv"
    )


def _read_tsv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty TSV file: {path}")
    return rows[0], rows[1:]


def _write_tsv(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def merge_one_experiment(outputs_root: Path, dataset: str, experiment: str, out_dir: Path):
    merged_header = None
    merged_rows = []
    missing = []

    for method_key, method_name in MODEL_ORDER:
        path = _table_path(outputs_root, dataset, method_key, experiment)
        if not path.exists():
            missing.append((method_name, path))
            continue

        header, rows = _read_tsv(path)
        if merged_header is None:
            merged_header = header
        elif header != merged_header:
            raise ValueError(
                "TSV headers do not match for experiment "
                f"{experiment!r}.\nFirst header: {merged_header}\n"
                f"{path}: {header}"
            )

        for row in rows:
            merged_rows.append([method_name, *row])

    if merged_header is None:
        raise FileNotFoundError(
            f"No sweep tables found for dataset={dataset!r}, experiment={experiment!r}"
        )

    out_path = out_dir / f"{_experiment_file_label(experiment)}_all_models.tsv"
    _write_tsv(out_path, ["model", *merged_header], merged_rows)
    return out_path, len(merged_rows), missing


def merge_all_experiments(outputs_root: Path, dataset: str, experiments, out_dir: Path):
    all_rows = []
    union_columns = []
    seen_columns = set()

    for experiment in experiments:
        for method_key, method_name in MODEL_ORDER:
            path = _table_path(outputs_root, dataset, method_key, experiment)
            if not path.exists():
                continue
            header, rows = _read_tsv(path)
            for col in header:
                if col not in seen_columns:
                    seen_columns.add(col)
                    union_columns.append(col)
            for row in rows:
                values = dict(zip(header, row))
                all_rows.append((experiment, method_name, values))

    if not all_rows:
        raise FileNotFoundError(f"No sweep tables found for dataset={dataset!r}")

    out_header = ["experiment", "model", *union_columns]
    out_rows = [
        [experiment, method_name, *[values.get(col, "") for col in union_columns]]
        for experiment, method_name, values in all_rows
    ]
    out_path = out_dir / f"{ALL_EXPERIMENTS_FILE_LABEL}_all_models.tsv"
    _write_tsv(out_path, out_header, out_rows)
    return out_path, len(out_rows)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Merge relation_plugin sweep TSVs across comparison models in a fixed "
            "paper-table order."
        )
    )
    parser.add_argument("--dataset", required=True, help="Dataset name under comparison_experiments/outputs, e.g. skin.")
    parser.add_argument(
        "--outputs-root",
        default="comparison_experiments/outputs",
        help="Root directory containing dataset/model outputs.",
    )
    parser.add_argument(
        "--experiments",
        default=",".join(DEFAULT_EXPERIMENTS),
        help=(
            "Comma-separated relation_plugin experiment directories to merge. "
            "Use 'all' to merge every experiment directory found for this dataset."
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help=(
            "Output directory. Defaults to "
            "comparison_experiments/outputs/<dataset>/relation_plugin_merged."
        ),
    )
    parser.add_argument(
        "--write-all",
        action="store_true",
        help="Also write one union-column TSV containing all requested experiments.",
    )
    parser.add_argument(
        "--keep-old",
        action="store_true",
        help="Do not remove old TSV files in the output directory before writing new merged files.",
    )
    return parser.parse_args()


def discover_experiments(outputs_root: Path, dataset: str):
    found = set()
    for method_key, _ in MODEL_ORDER:
        rel_root = outputs_root / dataset / method_key / "relation_plugin"
        if not rel_root.exists():
            continue
        for child in rel_root.iterdir():
            if child.is_dir():
                table = child / f"relation_plugin_{child.name}_sweep_table.tsv"
                if table.exists():
                    found.add(child.name)
    return sorted(found, key=lambda x: (_experiment_file_label(x), x))


def clean_old_outputs(out_dir: Path):
    if not out_dir.exists():
        return
    for path in out_dir.glob("*.tsv"):
        path.unlink()


def main():
    args = parse_args()
    outputs_root = Path(args.outputs_root)
    out_dir = (
        Path(args.out_dir)
        if args.out_dir is not None
        else outputs_root / args.dataset / "relation_plugin_merged"
    )

    if args.experiments.strip().lower() == "all":
        experiments = discover_experiments(outputs_root, args.dataset)
    else:
        experiments = [x.strip() for x in args.experiments.split(",") if x.strip()]

    if not experiments:
        raise ValueError("No experiments requested or discovered.")

    if not args.keep_old:
        clean_old_outputs(out_dir)

    print(f"[merge] dataset={args.dataset}")
    print("[merge] model order=" + ", ".join(name for _, name in MODEL_ORDER))
    print("[merge] experiments=" + ", ".join(experiments))

    for experiment in experiments:
        out_path, n_rows, missing = merge_one_experiment(
            outputs_root=outputs_root,
            dataset=args.dataset,
            experiment=experiment,
            out_dir=out_dir,
        )
        print(f"[saved] {out_path} ({n_rows} rows)")
        for method_name, missing_path in missing:
            print(f"[warn] missing {method_name}: {missing_path}")

    if args.write_all:
        out_path, n_rows = merge_all_experiments(
            outputs_root=outputs_root,
            dataset=args.dataset,
            experiments=experiments,
            out_dir=out_dir,
        )
        print(f"[saved] {out_path} ({n_rows} rows)")


if __name__ == "__main__":
    main()
