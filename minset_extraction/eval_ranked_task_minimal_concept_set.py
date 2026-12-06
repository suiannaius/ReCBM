"""Extract the global sufficient concept set described in Appendix J.

Concepts are ranked by mean absolute task logit gradient times mean anchor
value. Prefix search finds the first set satisfying concept F1 and task
accuracy retention on the validation split, after which backward pruning
removes concepts while both criteria remain satisfied.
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
    refine_concepts_from_prob,
    set_eval_seed,
    unpack_batch,
)
from metrics import compute_concept_metric  # noqa: E402


UNKNOWN_C_VALUE = 0.5
UNKNOWN_U_VALUE = 1.0
SELECTED_U_VALUE = 0.0
DEFAULT_RETENTION_THRESHOLD = 0.95
EPS = 1e-12
BATCH_SIZE = 512


SUMMARY_FIELDS = [
    "dataset",
    "select_split",
    "eval_split",
    "retention_threshold",
    "max_samples",
    "ranking_method",
    "task_gradient_target",
    "search_strategy",
    "anchor_power",
    "task_power",
    "max_prefix_size",
    "prune_enabled",
    "select_n",
    "eval_n",
    "selected_concept_indices",
    "selected_concept_names",
    "selected_ranked_scores",
    "selected_task_importance",
    "selected_anchor_need",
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


RANKING_FIELDS = [
    "dataset",
    "rank",
    "concept_index",
    "concept_name",
    "ranked_score",
    "task_importance",
    "anchor_need",
]


SEARCH_FIELDS = [
    "dataset",
    "step",
    "search_phase",
    "prefix_size",
    "set_size",
    "concept_F1",
    "task_acc",
    "concept_F1_retention_ratio",
    "task_acc_retention_ratio",
    "score",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fast ranked task-level minimal concept set extraction for ReCBM."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--select_split", required=True, choices=["train", "val", "validation", "test"])
    parser.add_argument("--eval_split", required=True, choices=["val", "validation", "test"])
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retention_threshold", type=float, default=DEFAULT_RETENTION_THRESHOLD)
    parser.add_argument("--ranking_method", default="task_grad_anchor", choices=["task_grad_anchor"])
    parser.add_argument(
        "--task_gradient_target",
        default="ground_truth",
        choices=["ground_truth", "full_prediction"],
        help="Which logit to use for task-gradient importance.",
    )
    parser.add_argument("--anchor_power", type=float, default=1.0)
    parser.add_argument("--task_power", type=float, default=1.0)
    parser.add_argument("--max_prefix_size", type=int, default=0)
    parser.add_argument("--no_prune", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output-root", default=None)
    args = parser.parse_args()
    if args.retention_threshold < 0.0:
        raise ValueError("--retention_threshold must be non-negative")
    if args.anchor_power < 0.0 or args.task_power < 0.0:
        raise ValueError("--anchor_power and --task_power must be non-negative")
    if args.max_prefix_size < 0:
        raise ValueError("--max_prefix_size must be non-negative")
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


def get_concept_names(datamodule, n_concepts: int) -> List[str]:
    concept_names = getattr(datamodule, "concept_list", None)
    if concept_names is None:
        concept_names = getattr(datamodule, "selected_concepts", None)
    if concept_names is None:
        concept_names = [f"concept_{idx}" for idx in range(n_concepts)]
    return [str(x) for x in concept_names]


def selected_names(indices: Sequence[int], concept_names: Sequence[str]) -> List[str]:
    return [
        concept_names[idx] if 0 <= int(idx) < len(concept_names) else f"concept_{idx}"
        for idx in indices
    ]


@torch.no_grad()
def predict_y_h2(model, c_prob: torch.Tensor) -> torch.Tensor:
    device = next(model.parameters()).device
    return model.task_head_refined(c_prob.to(device))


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
    anchor_gates: List[torch.Tensor] = []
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
        p_refined, rel_out = refine_concepts_from_prob(model, p_raw, u_raw)
        logits = predict_y_h2(model, p_refined)
        anchor_gate = rel_out.get("anchor_gate")
        if anchor_gate is None:
            anchor_gate = torch.ones_like(p_raw)

        ys.append(y.detach().cpu())
        c_gts.append(c_gt.detach().cpu())
        p_raws.append(p_raw.detach().cpu())
        u_raws.append(u_raw.detach().cpu())
        p_refineds.append(p_refined.detach().cpu())
        pred_refineds.append(logits.argmax(dim=1).detach().cpu())
        anchor_gates.append(anchor_gate.detach().cpu())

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
        "anchor_gate": torch.cat(anchor_gates, dim=0).float(),
    }


def concept_f1(p_refined: torch.Tensor, c_gt: torch.Tensor) -> float:
    _, f1 = compute_concept_metric(p_refined, c_gt)
    return float(f1.item() if torch.is_tensor(f1) else f1)


def task_acc(pred: torch.Tensor, y: torch.Tensor) -> float:
    if pred.numel() == 0:
        return 0.0
    return float((pred.long() == y.long()).float().mean().item())


def ratio(value: float, full_value: float) -> float:
    if full_value <= 1e-12:
        return 0.0
    return float(value / full_value)


def evaluate_full(cache: Dict[str, torch.Tensor]) -> Dict[str, float]:
    return {
        "concept_F1": concept_f1(cache["p_refined"], cache["c_gt"]) if cache["y"].numel() > 0 else 0.0,
        "task_acc": task_acc(cache["pred_refined"], cache["y"]),
    }


@torch.no_grad()
def evaluate_with_set(
    model,
    cache: Dict[str, torch.Tensor],
    selected_indices: Sequence[int],
    device: torch.device,
) -> Dict[str, float]:
    n_samples = int(cache["y"].shape[0])
    n_concepts = int(cache["p_raw"].shape[1])
    selected = list(selected_indices)
    refined_chunks: List[torch.Tensor] = []
    pred_chunks: List[torch.Tensor] = []

    for start in range(0, n_samples, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_samples)
        c_used = torch.full((end - start, n_concepts), UNKNOWN_C_VALUE, dtype=torch.float32, device=device)
        u_used = torch.full((end - start, n_concepts), UNKNOWN_U_VALUE, dtype=torch.float32, device=device)
        if selected:
            c_used[:, selected] = cache["p_raw"][start:end, selected].to(device)
            u_used[:, selected] = SELECTED_U_VALUE
        p_refined, _ = refine_concepts_from_prob(model, c_used, u_used)
        logits = predict_y_h2(model, p_refined)
        refined_chunks.append(p_refined.detach().cpu())
        pred_chunks.append(logits.argmax(dim=1).detach().cpu())

    p_refined_all = torch.cat(refined_chunks, dim=0)
    pred_all = torch.cat(pred_chunks, dim=0)
    return {
        "concept_F1": concept_f1(p_refined_all, cache["c_gt"]),
        "task_acc": task_acc(pred_all, cache["y"]),
    }


def with_retention(metrics: Dict[str, float], full_metrics: Dict[str, float]) -> Dict[str, float]:
    out = dict(metrics)
    out["concept_F1_retention_ratio"] = ratio(metrics["concept_F1"], full_metrics["concept_F1"])
    out["task_acc_retention_ratio"] = ratio(metrics["task_acc"], full_metrics["task_acc"])
    out["score"] = min(out["concept_F1_retention_ratio"], out["task_acc_retention_ratio"])
    return out


def reaches_threshold(metrics: Dict[str, float], full_metrics: Dict[str, float], threshold: float) -> bool:
    retained = with_retention(metrics, full_metrics)
    return (
        retained["concept_F1_retention_ratio"] + EPS >= threshold
        and retained["task_acc_retention_ratio"] + EPS >= threshold
    )


def task_gradient_importance(
    model,
    cache: Dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
) -> torch.Tensor:
    n_samples = int(cache["p_refined"].shape[0])
    n_concepts = int(cache["p_refined"].shape[1])
    total = torch.zeros(n_concepts, dtype=torch.float32)
    count = 0
    for start in range(0, n_samples, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_samples)
        p = cache["p_refined"][start:end].to(device).detach().requires_grad_(True)
        logits = model.task_head_refined(p)
        if args.task_gradient_target == "ground_truth":
            target = cache["y"][start:end].to(device).long()
        elif args.task_gradient_target == "full_prediction":
            target = cache["pred_refined"][start:end].to(device).long()
        else:
            raise ValueError(f"Unknown task_gradient_target={args.task_gradient_target}")
        selected_logits = logits.gather(1, target.view(-1, 1)).sum()
        grad = torch.autograd.grad(selected_logits, p, retain_graph=False, create_graph=False)[0]
        total += grad.detach().abs().sum(dim=0).cpu()
        count += int(end - start)
    return total / float(max(count, 1))


def rank_concepts(
    model,
    cache: Dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[List[int], torch.Tensor, torch.Tensor, torch.Tensor]:
    task_imp = task_gradient_importance(model, cache, args, device).clamp_min(0.0)
    anchor_need = cache["anchor_gate"].mean(dim=0).float().clamp_min(0.0)
    score = (task_imp + EPS).pow(float(args.task_power)) * (anchor_need + EPS).pow(float(args.anchor_power))
    ranked = sorted(range(int(score.numel())), key=lambda idx: (-float(score[idx]), idx))
    return ranked, score, task_imp, anchor_need


def add_search_row(
    rows: List[Dict[str, Any]],
    args: argparse.Namespace,
    step: int,
    phase: str,
    prefix_size: int,
    selected: Sequence[int],
    metrics: Dict[str, float],
    full_metrics: Dict[str, float],
) -> None:
    retained = with_retention(metrics, full_metrics)
    rows.append(
        {
            "dataset": args.dataset,
            "step": step,
            "search_phase": phase,
            "prefix_size": prefix_size,
            "set_size": len(selected),
            "concept_F1": metrics["concept_F1"],
            "task_acc": metrics["task_acc"],
            "concept_F1_retention_ratio": retained["concept_F1_retention_ratio"],
            "task_acc_retention_ratio": retained["task_acc_retention_ratio"],
            "score": retained["score"],
        }
    )


def ranked_prefix_extract(
    model,
    cache: Dict[str, torch.Tensor],
    full_metrics: Dict[str, float],
    ranking: Sequence[int],
    args: argparse.Namespace,
    device: torch.device,
    search_rows: List[Dict[str, Any]],
) -> Tuple[List[int], Dict[str, float], bool, str]:
    max_prefix = len(ranking) if args.max_prefix_size <= 0 else min(int(args.max_prefix_size), len(ranking))
    step = 0
    empty_metrics = evaluate_with_set(model, cache, [], device)
    add_search_row(search_rows, args, step, "empty", 0, [], empty_metrics, full_metrics)
    if reaches_threshold(empty_metrics, full_metrics, args.retention_threshold):
        return [], empty_metrics, True, ""
    if max_prefix <= 0:
        return [], empty_metrics, False, "max_prefix_size_zero"

    low = 0
    high = None
    prefix = 1
    last_metrics = empty_metrics
    while prefix <= max_prefix:
        selected = list(ranking[:prefix])
        metrics = evaluate_with_set(model, cache, selected, device)
        step += 1
        add_search_row(search_rows, args, step, "exponential", prefix, selected, metrics, full_metrics)
        if reaches_threshold(metrics, full_metrics, args.retention_threshold):
            high = prefix
            last_metrics = metrics
            break
        low = prefix
        last_metrics = metrics
        if prefix == max_prefix:
            break
        prefix = min(prefix * 2, max_prefix)

    if high is None:
        return list(ranking[:max_prefix]), last_metrics, False, "max_prefix_reached_before_retention"

    best_prefix = high
    best_metrics = last_metrics
    left, right = low + 1, high - 1
    while left <= right:
        mid = (left + right) // 2
        selected = list(ranking[:mid])
        metrics = evaluate_with_set(model, cache, selected, device)
        step += 1
        add_search_row(search_rows, args, step, "binary", mid, selected, metrics, full_metrics)
        if reaches_threshold(metrics, full_metrics, args.retention_threshold):
            best_prefix = mid
            best_metrics = metrics
            right = mid - 1
        else:
            left = mid + 1
    return list(ranking[:best_prefix]), best_metrics, True, ""


def prune_ranked_set(
    model,
    cache: Dict[str, torch.Tensor],
    selected: Sequence[int],
    score: torch.Tensor,
    full_metrics: Dict[str, float],
    args: argparse.Namespace,
    device: torch.device,
    search_rows: List[Dict[str, Any]],
) -> Tuple[List[int], Dict[str, float]]:
    pruned = list(selected)
    current_metrics = evaluate_with_set(model, cache, pruned, device)
    removal_order = sorted(pruned, key=lambda idx: (float(score[idx]), -int(idx)))
    step_base = len(search_rows)
    for offset, concept_idx in enumerate(removal_order, start=1):
        if concept_idx not in pruned:
            continue
        trial = [idx for idx in pruned if idx != concept_idx]
        trial_metrics = evaluate_with_set(model, cache, trial, device)
        add_search_row(search_rows, args, step_base + offset, "prune", len(trial), trial, trial_metrics, full_metrics)
        if reaches_threshold(trial_metrics, full_metrics, args.retention_threshold):
            pruned = trial
            current_metrics = trial_metrics
    return pruned, current_metrics


def values_for(indices: Sequence[int], values: torch.Tensor) -> List[float]:
    return [float(values[int(idx)]) for idx in indices]


def build_summary_row(
    args,
    concept_names,
    selected,
    score,
    task_imp,
    anchor_need,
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
):
    select_retained = with_retention(select_final, select_full)
    eval_retained = with_retention(eval_final, eval_full)
    return {
        "dataset": args.dataset,
        "select_split": args.select_split,
        "eval_split": args.eval_split,
        "retention_threshold": args.retention_threshold,
        "max_samples": args.max_samples,
        "ranking_method": args.ranking_method,
        "task_gradient_target": args.task_gradient_target,
        "search_strategy": "ranked_prefix_binary_prune" if not args.no_prune else "ranked_prefix_binary",
        "anchor_power": args.anchor_power,
        "task_power": args.task_power,
        "max_prefix_size": args.max_prefix_size,
        "prune_enabled": not args.no_prune,
        "select_n": int(select_n),
        "eval_n": int(eval_n),
        "selected_concept_indices": json_dumps(list(selected)),
        "selected_concept_names": json_dumps(selected_names(selected, concept_names)),
        "selected_ranked_scores": json_dumps(values_for(selected, score)),
        "selected_task_importance": json_dumps(values_for(selected, task_imp)),
        "selected_anchor_need": json_dumps(values_for(selected, anchor_need)),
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


def print_preview(row: Dict[str, Any]) -> None:
    pass
    compact_keys = [
        "dataset",
        "select_split",
        "eval_split",
        "retention_threshold",
        "ranking_method",
        "search_strategy",
        "select_n",
        "eval_n",
        "set_size",
        "valid_set",
        "failure_reason",
        "select_concept_F1_retention_ratio",
        "select_task_acc_retention_ratio",
        "eval_concept_F1_retention_ratio",
        "eval_task_acc_retention_ratio",
    ]
    pass


def main() -> None:
    args = parse_args()
    set_eval_seed(args.seed)
    configs = build_configs(args.config)
    model, datamodule, device = build_model_and_datamodule(configs, args.checkpoint, args.select_split)

    n_concepts = int(configs.data.n_concepts)
    setup_for_split(datamodule, args.select_split)
    concept_names = get_concept_names(datamodule, n_concepts)

    result_base = args.output_root or os.path.join(PROJECT_ROOT, "minset_extraction", "results_ranked_task_minimal_set")
    result_dir = os.path.join(
        result_base,
        args.dataset,
        f"{args.select_split}_to_{args.eval_split}",
        Path(args.checkpoint).stem,
    )
    ensure_dir(result_dir)
    output_paths = {
        "summary": os.path.join(result_dir, "task_minimal_set_summary.tsv"),
        "ranking": os.path.join(result_dir, "task_minimal_set_ranking.tsv"),
        "search": os.path.join(result_dir, "task_minimal_set_prefix_search.tsv"),
        "cases": os.path.join(result_dir, "task_minimal_set_case_candidates.tsv"),
    }
    existing = [path for path in output_paths.values() if os.path.exists(path)]
    if existing and not args.overwrite:
        raise FileExistsError(f"Output files already exist: {existing}. Pass --overwrite to replace them.")

    pass
    select_cache = cache_split(model, datamodule, args.select_split, args.max_samples, device)
    eval_cache = cache_split(model, datamodule, args.eval_split, args.max_samples, device)
    select_n = int(select_cache["y"].numel())
    eval_n = int(eval_cache["y"].numel())

    select_full = evaluate_full(select_cache)
    select_unknown = evaluate_with_set(model, select_cache, [], device)
    eval_full = evaluate_full(eval_cache)
    eval_unknown = evaluate_with_set(model, eval_cache, [], device)
    if (
        select_full["concept_F1"] <= EPS
        or select_full["task_acc"] <= EPS
        or eval_full["concept_F1"] <= EPS
        or eval_full["task_acc"] <= EPS
    ):
        raise RuntimeError(
            "Full metrics contain zero values; task-level retention ratios are not reliable. "
            f"select_full={select_full}, eval_full={eval_full}"
        )

    ranking, score, task_imp, anchor_need = rank_concepts(model, select_cache, args, device)
    ranking_rows = []
    for rank, concept_idx in enumerate(ranking, start=1):
        ranking_rows.append(
            {
                "dataset": args.dataset,
                "rank": rank,
                "concept_index": int(concept_idx),
                "concept_name": concept_names[concept_idx] if concept_idx < len(concept_names) else f"concept_{concept_idx}",
                "ranked_score": float(score[concept_idx]),
                "task_importance": float(task_imp[concept_idx]),
                "anchor_need": float(anchor_need[concept_idx]),
            }
        )

    search_rows: List[Dict[str, Any]] = []
    selected, ranked_metrics, ranked_valid, failure_reason = ranked_prefix_extract(
        model, select_cache, select_full, ranking, args, device, search_rows
    )
    if ranked_valid and not args.no_prune:
        selected, select_final = prune_ranked_set(
            model, select_cache, selected, score, select_full, args, device, search_rows
        )
        valid_set = reaches_threshold(select_final, select_full, args.retention_threshold)
        failure_reason = "" if valid_set else "pruned_set_failed_retention"
    else:
        select_final = ranked_metrics
        valid_set = ranked_valid

    eval_final = evaluate_with_set(model, eval_cache, selected, device)
    summary_row = build_summary_row(
        args,
        concept_names,
        selected,
        score,
        task_imp,
        anchor_need,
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
    case_rows = []
    eval_retained = with_retention(eval_final, eval_full)
    if (not valid_set) or eval_retained["concept_F1_retention_ratio"] + EPS < args.retention_threshold or eval_retained["task_acc_retention_ratio"] + EPS < args.retention_threshold:
        case_rows.append(summary_row)

    write_tsv(output_paths["summary"], [summary_row], SUMMARY_FIELDS)
    write_tsv(output_paths["ranking"], ranking_rows, RANKING_FIELDS)
    write_tsv(output_paths["search"], search_rows, SEARCH_FIELDS)
    write_tsv(output_paths["cases"], case_rows, SUMMARY_FIELDS)
    pass
    print_preview(summary_row)


if __name__ == "__main__":
    main()
