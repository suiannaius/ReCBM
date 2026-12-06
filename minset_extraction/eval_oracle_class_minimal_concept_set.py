"""Evaluate extracted class specific sets with binary concept annotations.

The selected dimensions receive ground truth binary concept values, while all
other dimensions remain unknown. This implements the class specific human
intervention protocol described in the main paper and Supplementary Appendix
J.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
EVAL_ROOT = os.path.join(PROJECT_ROOT, "eval_experiments")
if EVAL_ROOT not in sys.path:
    sys.path.insert(0, EVAL_ROOT)

from configs import get_configs  # noqa: E402
from eval_common import (  # noqa: E402
    build_model_and_datamodule,
    extract_raw_concepts,
    predict_y_h2,
    refine_concepts_from_prob,
    set_eval_seed,
    unpack_batch,
)
from metrics import compute_concept_metric  # noqa: E402


UNKNOWN_C_VALUE = 0.5
UNKNOWN_U_VALUE = 1.0
SELECTED_U_VALUE = 0.0
EPS = 1e-12
BATCH_SIZE = 512


SUMMARY_FIELDS = [
    "dataset",
    "subset_source",
    "select_split",
    "eval_split",
    "class_id",
    "class_name",
    "selected_concept_indices",
    "selected_concept_names",
    "set_size",
    "eval_n",
    "full_concept_acc",
    "full_concept_F1",
    "full_task_acc",
    "unknown_concept_acc",
    "unknown_concept_F1",
    "unknown_task_acc",
    "oracle_concept_acc",
    "oracle_concept_F1",
    "oracle_task_acc",
    "oracle_concept_acc_retention_ratio",
    "oracle_concept_F1_retention_ratio",
    "oracle_task_acc_retention_ratio",
]


SOURCE_DIRS = {
    "greedy": "results_class_minimal_set",
    "ranked": "results_ranked_class_minimal_set",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate class-specific minimal concept subsets with oracle ground-truth "
            "selected concept values."
        )
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--select_split", default="val", choices=["train", "val", "validation", "test"])
    parser.add_argument("--eval_split", default="test", choices=["val", "validation", "test"])
    parser.add_argument("--subset_sources", default="greedy,ranked")
    parser.add_argument(
        "--subset-summary",
        default="",
        help="Optional explicit class_minimal_set_summary.tsv path. If set, subset_sources is ignored.",
    )
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.max_samples < 0:
        raise ValueError("--max_samples must be non-negative")
    return args


def build_configs(config_path: str):
    old_argv = sys.argv[:]
    try:
        sys.argv = [sys.argv[0], "--configs", config_path]
        return get_configs()
    finally:
        sys.argv = old_argv


def setup_for_split(datamodule, split: str) -> None:
    if split in ["train", "val", "validation"]:
        datamodule.setup(stage="fit")
    elif split == "test":
        try:
            datamodule.setup(stage="test")
        except Exception:
            datamodule.setup(stage="fit")
    else:
        raise ValueError(f"Unknown split={split}")


def get_split_dataloader(datamodule, split: str):
    if split == "train":
        return datamodule.train_dataloader()
    if split in ["val", "validation"]:
        return datamodule.val_dataloader()
    if split == "test":
        return datamodule.test_dataloader()
    raise ValueError(f"Cannot get dataloader for split={split}")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def serialize_tsv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return value


def write_tsv(path: str, rows: List[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: serialize_tsv_value(row.get(key, "")) for key in fieldnames})
    pass


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def parse_json_list(value: str) -> List[Any]:
    if value is None or str(value).strip() == "":
        return []
    return list(json.loads(value))


def get_names(datamodule, n_concepts: int, n_classes: int) -> Tuple[List[str], List[str]]:
    concept_names = getattr(datamodule, "concept_list", None)
    if concept_names is None:
        concept_names = getattr(datamodule, "selected_concepts", None)
    if concept_names is None:
        concept_names = [f"concept_{idx}" for idx in range(n_concepts)]

    class_names = getattr(datamodule, "classes", None)
    if class_names is None:
        class_names = [f"class_{idx}" for idx in range(n_classes)]
    return [str(x) for x in concept_names], [str(x) for x in class_names]


def selected_names(indices: Sequence[int], concept_names: Sequence[str]) -> List[str]:
    return [
        concept_names[idx] if 0 <= int(idx) < len(concept_names) else f"concept_{idx}"
        for idx in indices
    ]


def concept_metrics(c_prob: torch.Tensor, c_true: torch.Tensor) -> Dict[str, float]:
    if c_true.numel() == 0:
        return {"concept_acc": 0.0, "concept_F1": 0.0}
    c_acc, c_f1 = compute_concept_metric(c_prob, c_true)
    return {
        "concept_acc": float(c_acc.item() if torch.is_tensor(c_acc) else c_acc),
        "concept_F1": float(c_f1.item() if torch.is_tensor(c_f1) else c_f1),
    }


def task_acc_for_class(pred: torch.Tensor, class_id: int) -> float:
    if pred.numel() == 0:
        return 0.0
    return float((pred.long() == int(class_id)).float().mean().item())


def ratio(value: float, full_value: float) -> float:
    if full_value <= EPS:
        return 0.0
    return float(value / full_value)


@torch.no_grad()
def cache_split(model, datamodule, split: str, max_samples: int, device: torch.device) -> Dict[str, torch.Tensor]:
    setup_for_split(datamodule, split)
    loader = get_split_dataloader(datamodule, split)
    ys: List[torch.Tensor] = []
    c_gts: List[torch.Tensor] = []
    p_refineds: List[torch.Tensor] = []
    pred_refineds: List[torch.Tensor] = []
    seen = 0

    for batch in loader:
        x, y, c_gt, _ = unpack_batch(batch)
        if max_samples > 0:
            remaining = max_samples - seen
            if remaining <= 0:
                break
            if y.shape[0] > remaining:
                x = x[:remaining]
                y = y[:remaining]
                c_gt = c_gt[:remaining]

        x = x.to(device)
        y = y.to(device).long()
        c_gt = c_gt.to(device).float()
        _, _, p_raw, u_raw = extract_raw_concepts(model, x)
        p_refined, _ = refine_concepts_from_prob(model, p_raw, u_raw)
        logits = predict_y_h2(model, p_refined)

        ys.append(y.detach().cpu())
        c_gts.append(c_gt.detach().cpu())
        p_refineds.append(p_refined.detach().cpu())
        pred_refineds.append(logits.argmax(dim=1).detach().cpu())

        seen += int(y.shape[0])
        if max_samples > 0 and seen >= max_samples:
            break

    if seen == 0:
        raise RuntimeError(f"No samples found for split={split}")

    return {
        "y": torch.cat(ys, dim=0).long(),
        "c_gt": torch.cat(c_gts, dim=0).float(),
        "p_refined": torch.cat(p_refineds, dim=0).float(),
        "pred_refined": torch.cat(pred_refineds, dim=0).long(),
    }


def class_subset(cache: Dict[str, torch.Tensor], class_id: int) -> Dict[str, torch.Tensor]:
    mask = cache["y"] == int(class_id)
    return {key: value[mask] for key, value in cache.items()}


def evaluate_full(subset: Dict[str, torch.Tensor], class_id: int) -> Dict[str, float]:
    metrics = concept_metrics(subset["p_refined"], subset["c_gt"])
    metrics["task_acc"] = task_acc_for_class(subset["pred_refined"], class_id)
    return metrics


@torch.no_grad()
def evaluate_oracle_set(
    model,
    subset: Dict[str, torch.Tensor],
    selected_indices: Sequence[int],
    class_id: int,
    device: torch.device,
) -> Dict[str, float]:
    n_samples = int(subset["y"].shape[0])
    n_concepts = int(subset["c_gt"].shape[1]) if subset["c_gt"].ndim == 2 else 0
    selected = [int(idx) for idx in selected_indices]
    refined_chunks: List[torch.Tensor] = []
    pred_chunks: List[torch.Tensor] = []

    if n_samples == 0:
        return {"concept_acc": 0.0, "concept_F1": 0.0, "task_acc": 0.0}

    for start in range(0, n_samples, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_samples)
        c_used = torch.full(
            (end - start, n_concepts),
            UNKNOWN_C_VALUE,
            dtype=torch.float32,
            device=device,
        )
        u_used = torch.full(
            (end - start, n_concepts),
            UNKNOWN_U_VALUE,
            dtype=torch.float32,
            device=device,
        )
        if selected:
            c_used[:, selected] = subset["c_gt"][start:end, selected].to(device)
            u_used[:, selected] = SELECTED_U_VALUE

        p_refined, _ = refine_concepts_from_prob(model, c_used, u_used)
        logits = predict_y_h2(model, p_refined)
        refined_chunks.append(p_refined.detach().cpu())
        pred_chunks.append(logits.argmax(dim=1).detach().cpu())

    p_refined_all = torch.cat(refined_chunks, dim=0)
    pred_all = torch.cat(pred_chunks, dim=0)
    metrics = concept_metrics(p_refined_all, subset["c_gt"])
    metrics["task_acc"] = task_acc_for_class(pred_all, class_id)
    return metrics


def subset_summary_path(args: argparse.Namespace, source: str) -> str:
    ckpt_stem = Path(args.checkpoint).stem
    return os.path.join(
        PROJECT_ROOT,
        "minset_extraction",
        SOURCE_DIRS[source],
        args.dataset,
        f"{args.select_split}_to_{args.eval_split}",
        ckpt_stem,
        "class_minimal_set_summary.tsv",
    )


def output_path(args: argparse.Namespace) -> str:
    ckpt_stem = Path(args.checkpoint).stem
    return os.path.join(
        PROJECT_ROOT,
        "minset_extraction",
        "results_oracle_class_minimal_set",
        args.dataset,
        f"{args.select_split}_to_{args.eval_split}",
        ckpt_stem,
        "oracle_class_minimal_set_summary.tsv",
    )


def load_subset_rows(path: str, source: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            class_id = int(row["class_id"])
            selected = [int(idx) for idx in parse_json_list(row.get("selected_concept_indices", "[]"))]
            names = parse_json_list(row.get("selected_concept_names", "[]"))
            rows.append(
                {
                    "subset_source": source,
                    "class_id": class_id,
                    "selected_concept_indices": selected,
                    "selected_concept_names": [str(name) for name in names],
                }
            )
    return rows


def discover_subset_rows(args: argparse.Namespace) -> List[Dict[str, Any]]:
    if args.subset_summary:
        path = os.path.abspath(args.subset_summary)
        if not os.path.exists(path):
            raise FileNotFoundError(f"--subset-summary not found: {path}")
        pass
        return load_subset_rows(path, "custom")

    all_rows: List[Dict[str, Any]] = []
    sources = [source.strip().lower() for source in args.subset_sources.split(",") if source.strip()]
    if not sources:
        raise ValueError("--subset_sources must contain at least one source")

    for source in sources:
        if source not in SOURCE_DIRS:
            raise ValueError(f"Unknown subset source={source!r}; expected one of {sorted(SOURCE_DIRS)}")
        path = subset_summary_path(args, source)
        if not os.path.exists(path):
            pass
            continue
        pass
        all_rows.extend(load_subset_rows(path, source))
    if not all_rows:
        raise FileNotFoundError("No subset summary rows were loaded")
    return all_rows


def build_summary_row(
    args: argparse.Namespace,
    subset_row: Dict[str, Any],
    class_names: Sequence[str],
    concept_names: Sequence[str],
    full: Dict[str, float],
    unknown: Dict[str, float],
    oracle: Dict[str, float],
    eval_n: int,
) -> Dict[str, Any]:
    class_id = int(subset_row["class_id"])
    selected = [int(idx) for idx in subset_row["selected_concept_indices"]]
    names = subset_row["selected_concept_names"] or selected_names(selected, concept_names)
    class_name = class_names[class_id] if class_id < len(class_names) else f"class_{class_id}"
    return {
        "dataset": args.dataset,
        "subset_source": subset_row["subset_source"],
        "select_split": args.select_split,
        "eval_split": args.eval_split,
        "class_id": class_id,
        "class_name": class_name,
        "selected_concept_indices": json_dumps(selected),
        "selected_concept_names": json_dumps(names),
        "set_size": len(selected),
        "eval_n": int(eval_n),
        "full_concept_acc": full["concept_acc"],
        "full_concept_F1": full["concept_F1"],
        "full_task_acc": full["task_acc"],
        "unknown_concept_acc": unknown["concept_acc"],
        "unknown_concept_F1": unknown["concept_F1"],
        "unknown_task_acc": unknown["task_acc"],
        "oracle_concept_acc": oracle["concept_acc"],
        "oracle_concept_F1": oracle["concept_F1"],
        "oracle_task_acc": oracle["task_acc"],
        "oracle_concept_acc_retention_ratio": ratio(oracle["concept_acc"], full["concept_acc"]),
        "oracle_concept_F1_retention_ratio": ratio(oracle["concept_F1"], full["concept_F1"]),
        "oracle_task_acc_retention_ratio": ratio(oracle["task_acc"], full["task_acc"]),
    }


def print_preview(rows: List[Dict[str, Any]], max_rows: int = 8) -> None:
    pass
    for row in rows[:max_rows]:
        compact = {
            "subset_source": row["subset_source"],
            "class_id": row["class_id"],
            "class_name": row["class_name"],
            "set_size": row["set_size"],
            "oracle_concept_F1": row["oracle_concept_F1"],
            "oracle_task_acc": row["oracle_task_acc"],
        }
        pass


@torch.no_grad()
def main() -> None:
    args = parse_args()
    out_path = output_path(args)
    if os.path.exists(out_path) and not args.overwrite:
        pass
        return

    set_eval_seed(args.seed)
    configs = build_configs(args.config)
    model, datamodule, device = build_model_and_datamodule(configs, args.checkpoint, args.eval_split)

    n_concepts = int(configs.data.n_concepts)
    n_classes = int(configs.data.n_classes)
    setup_for_split(datamodule, args.eval_split)
    concept_names, class_names = get_names(datamodule, n_concepts, n_classes)

    subset_rows = discover_subset_rows(args)
    pass
    eval_cache = cache_split(model, datamodule, args.eval_split, args.max_samples, device)

    full_by_class: Dict[int, Dict[str, float]] = {}
    unknown_by_class: Dict[int, Dict[str, float]] = {}
    subset_by_class: Dict[int, Dict[str, torch.Tensor]] = {}
    for class_id in range(n_classes):
        subset = class_subset(eval_cache, class_id)
        subset_by_class[class_id] = subset
        full_by_class[class_id] = evaluate_full(subset, class_id)
        unknown_by_class[class_id] = evaluate_oracle_set(model, subset, [], class_id, device)

    summary_rows: List[Dict[str, Any]] = []
    for subset_row in subset_rows:
        class_id = int(subset_row["class_id"])
        if class_id < 0 or class_id >= n_classes:
            pass
            continue
        subset = subset_by_class[class_id]
        selected = subset_row["selected_concept_indices"]
        oracle = evaluate_oracle_set(model, subset, selected, class_id, device)
        summary_rows.append(
            build_summary_row(
                args,
                subset_row,
                class_names,
                concept_names,
                full_by_class[class_id],
                unknown_by_class[class_id],
                oracle,
                int(subset["y"].numel()),
            )
        )

    summary_rows.sort(key=lambda row: (str(row["subset_source"]), int(row["class_id"])))
    write_tsv(out_path, summary_rows, SUMMARY_FIELDS)
    print_preview(summary_rows)


if __name__ == "__main__":
    main()
