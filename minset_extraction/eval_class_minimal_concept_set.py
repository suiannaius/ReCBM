"""Extract sufficient concept sets separately for each task class.

For each class, the script performs greedy selection and pruning on the
validation split using predicted raw concept probabilities. The resulting
sets are evaluated on the held out test split, as described in Supplementary
Appendix J.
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
RETENTION_THRESHOLD = 0.95
MAX_SET_SIZE = 50
EPS = 1e-12
BATCH_SIZE = 512


SUMMARY_FIELDS = [
    "dataset",
    "select_split",
    "eval_split",
    "class_id",
    "class_name",
    "retention_threshold",
    "max_samples",
    "select_n",
    "eval_n",
    "selected_concept_indices",
    "selected_concept_names",
    "set_size",
    "valid_set",
    "failure_reason",
    "select_full_concept_F1",
    "select_full_task_acc",
    "select_unknown_concept_F1",
    "select_unknown_task_acc",
    "select_final_concept_F1",
    "select_final_task_acc",
    "select_concept_F1_retention_ratio",
    "select_task_acc_retention_ratio",
    "eval_full_concept_F1",
    "eval_full_task_acc",
    "eval_unknown_concept_F1",
    "eval_unknown_task_acc",
    "eval_final_concept_F1",
    "eval_final_task_acc",
    "eval_concept_F1_retention_ratio",
    "eval_task_acc_retention_ratio",
]


PARETO_FIELDS = [
    "dataset",
    "class_id",
    "step",
    "added_concept_index",
    "added_concept_name",
    "selected_concepts_so_far",
    "full_concept_F1",
    "full_task_acc",
    "concept_F1",
    "task_acc",
    "concept_F1_retention_ratio",
    "task_acc_retention_ratio",
    "score",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Class-level minimal concept set extraction for ReCBM."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--select_split", required=True, choices=["train", "val", "validation", "test"])
    parser.add_argument("--eval_split", required=True, choices=["val", "validation", "test"])
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retention_threshold", type=float, default=RETENTION_THRESHOLD)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output-root", default=None)
    args = parser.parse_args()
    if args.retention_threshold < 0.0:
        raise ValueError("--retention_threshold must be non-negative")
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


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_tsv(path: str, rows: List[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: serialize_tsv_value(row.get(key, "")) for key in fieldnames})
    pass


def serialize_tsv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return value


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


@torch.no_grad()
def cache_split(model, datamodule, split: str, max_samples: int, device: torch.device) -> Dict[str, torch.Tensor]:
    setup_for_split(datamodule, split)
    loader = get_split_dataloader(datamodule, split)
    ys: List[torch.Tensor] = []
    c_gts: List[torch.Tensor] = []
    p_raws: List[torch.Tensor] = []
    u_raws: List[torch.Tensor] = []
    p_refineds: List[torch.Tensor] = []
    pred_refineds: List[torch.Tensor] = []
    seen = 0

    for batch in loader:
        x, y, c_gt, _ = unpack_batch(batch)
        if max_samples is not None and max_samples > 0:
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
        pred = logits.argmax(dim=1)

        ys.append(y.detach().cpu())
        c_gts.append(c_gt.detach().cpu())
        p_raws.append(p_raw.detach().cpu())
        u_raws.append(u_raw.detach().cpu())
        p_refineds.append(p_refined.detach().cpu())
        pred_refineds.append(pred.detach().cpu())

        seen += int(y.shape[0])
        if max_samples is not None and max_samples > 0 and seen >= max_samples:
            break

    if seen == 0:
        raise RuntimeError(f"No samples found for split={split}")

    return {
        "y": torch.cat(ys, dim=0).long(),
        "c_gt": torch.cat(c_gts, dim=0).float(),
        "p_raw": torch.cat(p_raws, dim=0).float(),
        "u_raw": torch.cat(u_raws, dim=0).float(),
        "p_refined": torch.cat(p_refineds, dim=0).float(),
        "pred_refined": torch.cat(pred_refineds, dim=0).long(),
    }


def concept_f1(p_refined: torch.Tensor, c_gt: torch.Tensor) -> float:
    _, f1 = compute_concept_metric(p_refined, c_gt)
    return float(f1.item() if torch.is_tensor(f1) else f1)


def task_acc_for_class(pred: torch.Tensor, class_id: int) -> float:
    if pred.numel() == 0:
        return 0.0
    return float((pred.long() == int(class_id)).float().mean().item())


def ratio(value: float, full_value: float) -> float:
    if full_value <= EPS:
        return 0.0
    return float(value / full_value)


def class_subset(cache: Dict[str, torch.Tensor], class_id: int) -> Dict[str, torch.Tensor]:
    mask = cache["y"] == int(class_id)
    return {key: value[mask] for key, value in cache.items()}


def evaluate_full(subset: Dict[str, torch.Tensor], class_id: int) -> Dict[str, float]:
    return {
        "concept_F1": concept_f1(subset["p_refined"], subset["c_gt"]) if subset["y"].numel() > 0 else 0.0,
        "task_acc": task_acc_for_class(subset["pred_refined"], class_id),
    }


@torch.no_grad()
def evaluate_with_set(
    model,
    subset: Dict[str, torch.Tensor],
    selected_indices: Sequence[int],
    class_id: int,
    device: torch.device,
) -> Dict[str, float]:
    n_samples = int(subset["y"].shape[0])
    n_concepts = int(subset["p_raw"].shape[1])
    selected = list(selected_indices)
    refined_chunks: List[torch.Tensor] = []
    pred_chunks: List[torch.Tensor] = []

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
            c_used[:, selected] = subset["p_raw"][start:end, selected].to(device)
            u_used[:, selected] = SELECTED_U_VALUE
        p_refined, _ = refine_concepts_from_prob(model, c_used, u_used)
        logits = predict_y_h2(model, p_refined)
        refined_chunks.append(p_refined.detach().cpu())
        pred_chunks.append(logits.argmax(dim=1).detach().cpu())

    p_refined_all = torch.cat(refined_chunks, dim=0)
    pred_all = torch.cat(pred_chunks, dim=0)
    return {
        "concept_F1": concept_f1(p_refined_all, subset["c_gt"]),
        "task_acc": task_acc_for_class(pred_all, class_id),
    }


def with_retention(metrics: Dict[str, float], full_metrics: Dict[str, float]) -> Dict[str, float]:
    out = dict(metrics)
    out["concept_F1_retention_ratio"] = ratio(metrics["concept_F1"], full_metrics["concept_F1"])
    out["task_acc_retention_ratio"] = ratio(metrics["task_acc"], full_metrics["task_acc"])
    out["score"] = min(out["concept_F1_retention_ratio"], out["task_acc_retention_ratio"])
    return out


def reaches_threshold(metrics: Dict[str, float], full_metrics: Dict[str, float]) -> bool:
    retained = with_retention(metrics, full_metrics)
    return (
        retained["concept_F1_retention_ratio"] + EPS >= RETENTION_THRESHOLD
        and retained["task_acc_retention_ratio"] + EPS >= RETENTION_THRESHOLD
    )


@torch.no_grad()
def greedy_extract_for_class(
    model,
    subset: Dict[str, torch.Tensor],
    full_metrics: Dict[str, float],
    class_id: int,
    concept_names: Sequence[str],
    args: argparse.Namespace,
    device: torch.device,
    pareto_rows: List[Dict[str, Any]],
) -> Tuple[List[int], Dict[str, float], bool, str]:
    n_concepts = int(subset["p_raw"].shape[1])
    selected: List[int] = []
    final_metrics = evaluate_with_set(model, subset, selected, class_id, device)

    if reaches_threshold(final_metrics, full_metrics):
        return selected, final_metrics, True, ""

    for step in range(1, MAX_SET_SIZE + 1):
        best_idx = None
        best_metrics = None
        best_retained = None

        for concept_idx in range(n_concepts):
            if concept_idx in selected:
                continue
            candidate = selected + [concept_idx]
            metrics = evaluate_with_set(model, subset, candidate, class_id, device)
            retained = with_retention(metrics, full_metrics)
            key = (
                retained["score"],
                retained["concept_F1_retention_ratio"],
                retained["task_acc_retention_ratio"],
                -concept_idx,
            )
            if best_retained is None or key > (
                best_retained["score"],
                best_retained["concept_F1_retention_ratio"],
                best_retained["task_acc_retention_ratio"],
                -int(best_idx),
            ):
                best_idx = concept_idx
                best_metrics = metrics
                best_retained = retained

        if best_idx is None or best_metrics is None or best_retained is None:
            return selected, final_metrics, False, "no_candidate_available"

        selected.append(int(best_idx))
        final_metrics = best_metrics
        pareto_rows.append(
            {
                "dataset": args.dataset,
                "class_id": class_id,
                "step": step,
                "added_concept_index": int(best_idx),
                "added_concept_name": concept_names[best_idx] if best_idx < len(concept_names) else f"concept_{best_idx}",
                "selected_concepts_so_far": json_dumps(selected),
                "full_concept_F1": full_metrics["concept_F1"],
                "full_task_acc": full_metrics["task_acc"],
                "concept_F1": best_retained["concept_F1"],
                "task_acc": best_retained["task_acc"],
                "concept_F1_retention_ratio": best_retained["concept_F1_retention_ratio"],
                "task_acc_retention_ratio": best_retained["task_acc_retention_ratio"],
                "score": best_retained["score"],
            }
        )

        if reaches_threshold(final_metrics, full_metrics):
            return selected, final_metrics, True, ""

    return selected, final_metrics, False, "max_set_size_reached_before_retention"


@torch.no_grad()
def prune_class_set(
    model,
    subset: Dict[str, torch.Tensor],
    selected: Sequence[int],
    full_metrics: Dict[str, float],
    class_id: int,
    device: torch.device,
) -> Tuple[List[int], Dict[str, float]]:
    pruned = list(selected)
    current_metrics = evaluate_with_set(model, subset, pruned, class_id, device)
    for concept_idx in list(pruned):
        trial = [idx for idx in pruned if idx != concept_idx]
        trial_metrics = evaluate_with_set(model, subset, trial, class_id, device)
        if reaches_threshold(trial_metrics, full_metrics):
            pruned = trial
            current_metrics = trial_metrics
    return pruned, current_metrics


def make_empty_summary_row(
    args: argparse.Namespace,
    class_id: int,
    class_names: Sequence[str],
    failure_reason: str,
    select_n: int = 0,
    eval_n: int = 0,
) -> Dict[str, Any]:
    class_name = class_names[class_id] if class_id < len(class_names) else f"class_{class_id}"
    return {
        "dataset": args.dataset,
        "select_split": args.select_split,
        "eval_split": args.eval_split,
        "class_id": class_id,
        "class_name": class_name,
        "retention_threshold": RETENTION_THRESHOLD,
        "max_samples": args.max_samples,
        "select_n": int(select_n),
        "eval_n": int(eval_n),
        "selected_concept_indices": json_dumps([]),
        "selected_concept_names": json_dumps([]),
        "set_size": 0,
        "valid_set": False,
        "failure_reason": failure_reason,
    }


def build_summary_row(
    args: argparse.Namespace,
    class_id: int,
    class_names: Sequence[str],
    concept_names: Sequence[str],
    selected: Sequence[int],
    valid_set: bool,
    failure_reason: str,
    select_full: Dict[str, float],
    select_unknown: Dict[str, float],
    select_final: Dict[str, float],
    eval_full: Dict[str, float],
    eval_unknown: Dict[str, float],
    eval_final: Dict[str, float],
    select_n: int,
    eval_n: int,
) -> Dict[str, Any]:
    class_name = class_names[class_id] if class_id < len(class_names) else f"class_{class_id}"
    select_retained = with_retention(select_final, select_full)
    eval_retained = with_retention(eval_final, eval_full)
    return {
        "dataset": args.dataset,
        "select_split": args.select_split,
        "eval_split": args.eval_split,
        "class_id": class_id,
        "class_name": class_name,
        "retention_threshold": RETENTION_THRESHOLD,
        "max_samples": args.max_samples,
        "select_n": int(select_n),
        "eval_n": int(eval_n),
        "selected_concept_indices": json_dumps(list(selected)),
        "selected_concept_names": json_dumps(selected_names(selected, concept_names)),
        "set_size": len(selected),
        "valid_set": bool(valid_set),
        "failure_reason": failure_reason,
        "select_full_concept_F1": select_full["concept_F1"],
        "select_full_task_acc": select_full["task_acc"],
        "select_unknown_concept_F1": select_unknown["concept_F1"],
        "select_unknown_task_acc": select_unknown["task_acc"],
        "select_final_concept_F1": select_final["concept_F1"],
        "select_final_task_acc": select_final["task_acc"],
        "select_concept_F1_retention_ratio": select_retained["concept_F1_retention_ratio"],
        "select_task_acc_retention_ratio": select_retained["task_acc_retention_ratio"],
        "eval_full_concept_F1": eval_full["concept_F1"],
        "eval_full_task_acc": eval_full["task_acc"],
        "eval_unknown_concept_F1": eval_unknown["concept_F1"],
        "eval_unknown_task_acc": eval_unknown["task_acc"],
        "eval_final_concept_F1": eval_final["concept_F1"],
        "eval_final_task_acc": eval_final["task_acc"],
        "eval_concept_F1_retention_ratio": eval_retained["concept_F1_retention_ratio"],
        "eval_task_acc_retention_ratio": eval_retained["task_acc_retention_ratio"],
    }


def build_case_rows(summary_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    case_rows: List[Dict[str, Any]] = []
    for row in summary_rows:
        valid = bool(row.get("valid_set", False))
        if valid:
            if (
                float(row.get("eval_concept_F1_retention_ratio", 0.0)) + EPS < RETENTION_THRESHOLD
                or float(row.get("eval_task_acc_retention_ratio", 0.0)) + EPS < RETENTION_THRESHOLD
            ):
                continue
        else:
            if row.get("failure_reason", "") == "":
                continue
        case_rows.append({key: row.get(key, "") for key in SUMMARY_FIELDS})
    case_rows.sort(
        key=lambda row: (
            bool(row.get("valid_set", False)),
            int(row.get("set_size", 0) or 0),
            int(row.get("class_id", 0) or 0),
        )
    )
    return case_rows


def print_preview(rows: List[Dict[str, Any]], max_rows: int = 5) -> None:
    pass
    for row in rows[:max_rows]:
        compact = {key: row.get(key, "") for key in SUMMARY_FIELDS[:10]}
        pass


@torch.no_grad()
def main() -> None:
    global RETENTION_THRESHOLD
    args = parse_args()
    RETENTION_THRESHOLD = float(args.retention_threshold)
    set_eval_seed(args.seed)
    configs = build_configs(args.config)
    model, datamodule, device = build_model_and_datamodule(
        configs, args.checkpoint, args.select_split
    )

    n_concepts = int(configs.data.n_concepts)
    n_classes = int(configs.data.n_classes)
    setup_for_split(datamodule, args.select_split)
    concept_names, class_names = get_names(datamodule, n_concepts, n_classes)

    result_base = args.output_root or os.path.join(PROJECT_ROOT, "minset_extraction", "results_class_minimal_set")
    result_dir = os.path.join(
        result_base,
        args.dataset,
        f"{args.select_split}_to_{args.eval_split}",
        Path(args.checkpoint).stem,
    )
    ensure_dir(result_dir)
    output_paths = {
        "summary": os.path.join(result_dir, "class_minimal_set_summary.tsv"),
        "pareto": os.path.join(result_dir, "class_minimal_set_pareto.tsv"),
        "cases": os.path.join(result_dir, "class_minimal_set_case_candidates.tsv"),
    }
    existing = [path for path in output_paths.values() if os.path.exists(path)]
    if existing and not args.overwrite:
        raise FileExistsError(
            f"Output files already exist: {existing}. Pass --overwrite to replace them."
        )

    pass
    select_cache = cache_split(model, datamodule, args.select_split, args.max_samples, device)
    eval_cache = cache_split(model, datamodule, args.eval_split, args.max_samples, device)

    summary_rows: List[Dict[str, Any]] = []
    pareto_rows: List[Dict[str, Any]] = []

    for class_id in range(n_classes):
        class_name = class_names[class_id] if class_id < len(class_names) else f"class_{class_id}"
        select_subset = class_subset(select_cache, class_id)
        eval_subset = class_subset(eval_cache, class_id)
        select_n = int(select_subset["y"].numel())
        eval_n = int(eval_subset["y"].numel())
        pass

        if select_subset["y"].numel() == 0:
            summary_rows.append(make_empty_summary_row(args, class_id, class_names, "no_select_samples_for_class", select_n, eval_n))
            continue
        if eval_subset["y"].numel() == 0:
            summary_rows.append(make_empty_summary_row(args, class_id, class_names, "no_eval_samples_for_class", select_n, eval_n))
            continue

        select_full = evaluate_full(select_subset, class_id)
        select_unknown = evaluate_with_set(model, select_subset, [], class_id, device)
        eval_full = evaluate_full(eval_subset, class_id)
        eval_unknown = evaluate_with_set(model, eval_subset, [], class_id, device)

        if select_full["concept_F1"] <= EPS:
            row = make_empty_summary_row(args, class_id, class_names, "zero_select_full_concept_F1", select_n, eval_n)
            row.update({
                "select_full_concept_F1": select_full["concept_F1"],
                "select_full_task_acc": select_full["task_acc"],
                "select_unknown_concept_F1": select_unknown["concept_F1"],
                "select_unknown_task_acc": select_unknown["task_acc"],
                "eval_full_concept_F1": eval_full["concept_F1"],
                "eval_full_task_acc": eval_full["task_acc"],
                "eval_unknown_concept_F1": eval_unknown["concept_F1"],
                "eval_unknown_task_acc": eval_unknown["task_acc"],
            })
            summary_rows.append(row)
            continue
        if select_full["task_acc"] <= EPS:
            row = make_empty_summary_row(args, class_id, class_names, "zero_select_full_task_acc", select_n, eval_n)
            row.update({
                "select_full_concept_F1": select_full["concept_F1"],
                "select_full_task_acc": select_full["task_acc"],
                "select_unknown_concept_F1": select_unknown["concept_F1"],
                "select_unknown_task_acc": select_unknown["task_acc"],
                "eval_full_concept_F1": eval_full["concept_F1"],
                "eval_full_task_acc": eval_full["task_acc"],
                "eval_unknown_concept_F1": eval_unknown["concept_F1"],
                "eval_unknown_task_acc": eval_unknown["task_acc"],
            })
            summary_rows.append(row)
            continue
        if eval_full["concept_F1"] <= EPS or eval_full["task_acc"] <= EPS:
            row = make_empty_summary_row(args, class_id, class_names, "zero_eval_full_baseline_metric", select_n, eval_n)
            row.update({
                "select_full_concept_F1": select_full["concept_F1"],
                "select_full_task_acc": select_full["task_acc"],
                "select_unknown_concept_F1": select_unknown["concept_F1"],
                "select_unknown_task_acc": select_unknown["task_acc"],
                "eval_full_concept_F1": eval_full["concept_F1"],
                "eval_full_task_acc": eval_full["task_acc"],
                "eval_unknown_concept_F1": eval_unknown["concept_F1"],
                "eval_unknown_task_acc": eval_unknown["task_acc"],
            })
            summary_rows.append(row)
            continue

        selected, greedy_metrics, greedy_valid, failure_reason = greedy_extract_for_class(
            model,
            select_subset,
            select_full,
            class_id,
            concept_names,
            args,
            device,
            pareto_rows,
        )

        if greedy_valid:
            selected, select_final = prune_class_set(
                model,
                select_subset,
                selected,
                select_full,
                class_id,
                device,
            )
            valid_set = reaches_threshold(select_final, select_full)
            failure_reason = "" if valid_set else "pruned_set_failed_retention"
        else:
            select_final = greedy_metrics
            valid_set = False

        eval_final = evaluate_with_set(model, eval_subset, selected, class_id, device)
        summary_rows.append(
            build_summary_row(
                args,
                class_id,
                class_names,
                concept_names,
                selected,
                valid_set,
                failure_reason,
                select_full,
                select_unknown,
                select_final,
                eval_full,
                eval_unknown,
                eval_final,
                select_n,
                eval_n,
            )
        )

    case_rows = build_case_rows(summary_rows)
    write_tsv(output_paths["summary"], summary_rows, SUMMARY_FIELDS)
    write_tsv(output_paths["pareto"], pareto_rows, PARETO_FIELDS)
    write_tsv(output_paths["cases"], case_rows, SUMMARY_FIELDS)

    pass
    print_preview(summary_rows)


if __name__ == "__main__":
    main()
