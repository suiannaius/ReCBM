"""Evaluate the counterfactual edits described in Supplementary Appendix I.

For each correctly classified example, concepts are ranked by the product of
their normalized task logit effect and strongest learned relation. The same
selected indices and edited values are then evaluated with uncertainty zero
and one, isolating the effect of declared reliability.
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
EVAL_ROOT = os.path.join(PROJECT_ROOT, "eval_experiments")
if EVAL_ROOT not in sys.path:
    sys.path.insert(0, EVAL_ROOT)

from configs import get_configs
from eval_common import (  # noqa: E402
    build_model_and_datamodule,
    extract_raw_concepts,
    get_eval_dataloader,
    predict_y_h2,
    refine_concepts_from_prob,
    set_eval_seed,
    unpack_batch,
)
from counterfactual_experiments.utils import (  # noqa: E402
    ensure_dir,
    json_dumps,
    make_matched_low_vs_high,
    normalize_01,
    summarize_rows,
    tensor_to_list,
    to_float,
    to_int,
    write_tsv,
)


U_LOW = 0.0
U_HIGH = 1.0
CONCEPT_THRESHOLD = 0.5
TOP_K_CONCEPTS_LIST = [1, 3, 5]
TOP_K_NEIGHBORS = 5


A_METRICS = [
    "target_success",
    "class_flip",
    "original_class_retained",
    "delta_logit_original_y",
    "delta_logit_y_cf",
    "delta_prob_original_y",
    "delta_prob_y_cf",
    "mean_abs_delta_selected_refined",
    "mean_abs_delta_neighbor_refined",
]
B_METRICS = [
    "accuracy_retention",
    "harmful_flip",
    "class_flip",
    "delta_logit_gt",
    "delta_prob_gt",
    "mean_abs_delta_selected_refined",
    "mean_abs_delta_neighbor_refined",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ReCBM counterfactual evaluation")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="test", choices=["test", "val", "validation"])
    parser.add_argument("--max_samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output-root", default=None)
    return parser.parse_args()


def build_configs(config_path: str):
    old_argv = sys.argv[:]
    try:
        sys.argv = [sys.argv[0], "--configs", config_path]
        return get_configs()
    finally:
        sys.argv = old_argv


def get_names(datamodule, n_concepts: int) -> Tuple[List[str], List[str]]:
    concept_names = getattr(datamodule, "concept_list", None)
    if concept_names is None:
        concept_names = [f"concept_{idx}" for idx in range(n_concepts)]
    class_names = getattr(datamodule, "classes", None)
    if class_names is None:
        class_names = []
    return list(concept_names), list(class_names)


@torch.no_grad()
def run_state(model, c_prob: torch.Tensor, uncertainty: torch.Tensor) -> Dict[str, torch.Tensor]:
    c_refined, relation_out = refine_concepts_from_prob(model, c_prob, uncertainty)
    logits = predict_y_h2(model, c_refined)
    probs = torch.softmax(logits, dim=1)
    pred = logits.argmax(dim=1)
    return {
        "c_refined": c_refined,
        "relation_out": relation_out,
        "logits": logits,
        "probs": probs,
        "pred": pred,
    }


def relation_strengths_and_types(
    A_co: torch.Tensor,
    A_imp: torch.Tensor,
    A_exc: torch.Tensor,
) -> Tuple[torch.Tensor, List[str]]:
    n_concepts = A_co.shape[0]
    strengths = []
    relation_types: List[str] = []
    for concept_idx in range(n_concepts):
        candidates = {
            "co": A_co[concept_idx, :].max(),
            "exc": A_exc[concept_idx, :].max(),
            "imp_out": A_imp[concept_idx, :].max(),
            "imp_in": A_imp[:, concept_idx].max(),
        }
        relation_type, relation_value = max(candidates.items(), key=lambda item: float(item[1].item()))
        strengths.append(relation_value)
        relation_types.append(relation_type)
    return torch.stack(strengths), relation_types


@torch.no_grad()
def compute_shift_scores(
    model,
    c_raw: torch.Tensor,
    u_raw: torch.Tensor,
    original_logits: torch.Tensor,
    y_original: int,
    y_cf: int,
) -> torch.Tensor:
    n_concepts = c_raw.shape[1]
    scores = []
    c_binary = (c_raw >= CONCEPT_THRESHOLD).float()
    for concept_idx in range(n_concepts):
        c_tmp = c_raw.clone()
        u_tmp = u_raw.clone()
        c_tmp[:, concept_idx] = 1.0 - c_binary[:, concept_idx]
        u_tmp[:, concept_idx] = U_LOW
        state = run_state(model, c_tmp, u_tmp)
        logits_cf = state["logits"]
        decrease_original = original_logits[0, y_original] - logits_cf[0, y_original]
        increase_cf = logits_cf[0, y_cf] - original_logits[0, y_cf]
        scores.append(torch.clamp(decrease_original + increase_cf, min=0.0))
    return torch.stack(scores)


def select_counterfactual_concepts(
    model,
    c_raw: torch.Tensor,
    u_raw: torch.Tensor,
    original_state: Dict[str, torch.Tensor],
    y_original: int,
    y_cf: int,
) -> Dict[str, Any]:
    relation_out = original_state["relation_out"]
    A_co = relation_out["A_co"].detach()
    A_imp = relation_out["A_imp"].detach()
    A_exc = relation_out["A_exc"].detach()
    relation_score, relation_types = relation_strengths_and_types(A_co, A_imp, A_exc)
    shift_score = compute_shift_scores(
        model,
        c_raw,
        u_raw,
        original_state["logits"],
        y_original,
        y_cf,
    )
    selection_score = normalize_01(relation_score) * normalize_01(shift_score)
    return {
        "relation_score": relation_score,
        "shift_score": shift_score,
        "selection_score": selection_score,
        "relation_types": relation_types,
        "A_co": A_co,
        "A_imp": A_imp,
        "A_exc": A_exc,
    }


def get_neighbors_for_selection(
    selected_indices: List[int],
    selected_relation_types: List[str],
    A_co: torch.Tensor,
    A_imp: torch.Tensor,
    A_exc: torch.Tensor,
) -> List[int]:
    neighbor_indices = set()
    for concept_idx, relation_type in zip(selected_indices, selected_relation_types):
        if relation_type == "co":
            scores = A_co[concept_idx, :].clone()
        elif relation_type == "exc":
            scores = A_exc[concept_idx, :].clone()
        elif relation_type == "imp_out":
            scores = A_imp[concept_idx, :].clone()
        elif relation_type == "imp_in":
            scores = A_imp[:, concept_idx].clone()
        else:
            continue
        scores[concept_idx] = -1.0
        k_neighbors = min(TOP_K_NEIGHBORS, scores.numel() - 1)
        if k_neighbors <= 0:
            continue
        top_indices = torch.topk(scores, k=k_neighbors).indices.detach().cpu().tolist()
        neighbor_indices.update(int(idx) for idx in top_indices if int(idx) not in selected_indices)
    return sorted(neighbor_indices)


def modify_concepts(
    c_raw: torch.Tensor,
    u_raw: torch.Tensor,
    selected_indices: List[int],
    mode: str,
    c_gt: torch.Tensor = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    c_new = c_raw.clone()
    u_new = u_raw.clone()
    c_binary = (c_raw >= CONCEPT_THRESHOLD).float()
    if mode == "original":
        return c_new, u_new
    if mode == "flip_low_u":
        c_new[:, selected_indices] = 1.0 - c_binary[:, selected_indices]
        u_new[:, selected_indices] = U_LOW
    elif mode == "flip_high_u":
        c_new[:, selected_indices] = 1.0 - c_binary[:, selected_indices]
        u_new[:, selected_indices] = U_HIGH
    elif mode == "high_u_only":
        u_new[:, selected_indices] = U_HIGH
    elif mode == "wrong_low_u":
        if c_gt is None:
            c_new[:, selected_indices] = 1.0 - c_binary[:, selected_indices]
        else:
            c_new[:, selected_indices] = 1.0 - (c_gt[:, selected_indices] >= CONCEPT_THRESHOLD).float()
        u_new[:, selected_indices] = U_LOW
    elif mode == "wrong_high_u":
        if c_gt is None:
            c_new[:, selected_indices] = 1.0 - c_binary[:, selected_indices]
        else:
            c_new[:, selected_indices] = 1.0 - (c_gt[:, selected_indices] >= CONCEPT_THRESHOLD).float()
        u_new[:, selected_indices] = U_HIGH
    else:
        raise ValueError(f"Unknown modification mode: {mode}")
    return c_new.clamp(0.0, 1.0), u_new.clamp(0.0, 1.0)


def common_detail_fields(
    args: argparse.Namespace,
    sample_index: int,
    gt_y: int,
    y_original: int,
    k_value: int,
    condition: str,
    selected_indices: List[int],
    selected_relation_types: List[str],
    concept_names: List[str],
    c_used: torch.Tensor,
    u_used: torch.Tensor,
    original_state: Dict[str, torch.Tensor],
    cf_state: Dict[str, torch.Tensor],
    neighbor_indices: List[int],
) -> Dict[str, Any]:
    selected_names = [
        concept_names[idx] if idx < len(concept_names) else f"concept_{idx}"
        for idx in selected_indices
    ]
    original_refined = original_state["c_refined"]
    cf_refined = cf_state["c_refined"]
    selected_delta = (cf_refined[:, selected_indices] - original_refined[:, selected_indices]).abs()
    if len(neighbor_indices) > 0:
        neighbor_delta = (cf_refined[:, neighbor_indices] - original_refined[:, neighbor_indices]).abs()
        mean_neighbor_delta = to_float(neighbor_delta.mean())
        original_neighbor_values = tensor_to_list(original_refined[:, neighbor_indices])
        cf_neighbor_values = tensor_to_list(cf_refined[:, neighbor_indices])
        delta_neighbor_values = tensor_to_list(cf_refined[:, neighbor_indices] - original_refined[:, neighbor_indices])
    else:
        mean_neighbor_delta = 0.0
        original_neighbor_values = []
        cf_neighbor_values = []
        delta_neighbor_values = []

    return {
        "dataset": args.dataset,
        "split": args.split,
        "sample_index": sample_index,
        "gt_y": gt_y,
        "y_original": y_original,
        "K": k_value,
        "condition": condition,
        "cf_pred_y": to_int(cf_state["pred"][0]),
        "selected_concept_indices": json_dumps(selected_indices),
        "selected_concept_names": json_dumps(selected_names),
        "selected_relation_types": json_dumps(selected_relation_types),
        "selected_concept_values": json_dumps(tensor_to_list(c_used[:, selected_indices])),
        "selected_uncertainties": json_dumps(tensor_to_list(u_used[:, selected_indices])),
        "original_logits": json_dumps(tensor_to_list(original_state["logits"])),
        "cf_logits": json_dumps(tensor_to_list(cf_state["logits"])),
        "original_probs": json_dumps(tensor_to_list(original_state["probs"])),
        "cf_probs": json_dumps(tensor_to_list(cf_state["probs"])),
        "original_refined_selected_values": json_dumps(tensor_to_list(original_refined[:, selected_indices])),
        "cf_refined_selected_values": json_dumps(tensor_to_list(cf_refined[:, selected_indices])),
        "delta_refined_selected_values": json_dumps(tensor_to_list(cf_refined[:, selected_indices] - original_refined[:, selected_indices])),
        "mean_abs_delta_selected_refined": to_float(selected_delta.mean()),
        "neighbor_concept_indices": json_dumps(neighbor_indices),
        "original_refined_neighbor_values": json_dumps(original_neighbor_values),
        "cf_refined_neighbor_values": json_dumps(cf_neighbor_values),
        "delta_refined_neighbor_values": json_dumps(delta_neighbor_values),
        "mean_abs_delta_neighbor_refined": mean_neighbor_delta,
    }


def make_a_row(
    args: argparse.Namespace,
    sample_index: int,
    gt_y: int,
    y_original: int,
    y_cf: int,
    k_value: int,
    condition: str,
    selected_indices: List[int],
    selected_relation_types: List[str],
    concept_names: List[str],
    c_used: torch.Tensor,
    u_used: torch.Tensor,
    original_state: Dict[str, torch.Tensor],
    cf_state: Dict[str, torch.Tensor],
    neighbor_indices: List[int],
) -> Dict[str, Any]:
    row = common_detail_fields(
        args,
        sample_index,
        gt_y,
        y_original,
        k_value,
        condition,
        selected_indices,
        selected_relation_types,
        concept_names,
        c_used,
        u_used,
        original_state,
        cf_state,
        neighbor_indices,
    )
    cf_pred_y = row["cf_pred_y"]
    row.update({
        "y_cf": y_cf,
        "target_success": int(cf_pred_y == y_cf),
        "class_flip": int(cf_pred_y != y_original),
        "original_class_retained": int(cf_pred_y == y_original),
        "delta_logit_original_y": to_float(cf_state["logits"][0, y_original] - original_state["logits"][0, y_original]),
        "delta_logit_y_cf": to_float(cf_state["logits"][0, y_cf] - original_state["logits"][0, y_cf]),
        "delta_prob_original_y": to_float(cf_state["probs"][0, y_original] - original_state["probs"][0, y_original]),
        "delta_prob_y_cf": to_float(cf_state["probs"][0, y_cf] - original_state["probs"][0, y_cf]),
    })
    return row


def make_b_row(
    args: argparse.Namespace,
    sample_index: int,
    gt_y: int,
    y_original: int,
    k_value: int,
    condition: str,
    selected_indices: List[int],
    selected_relation_types: List[str],
    concept_names: List[str],
    c_used: torch.Tensor,
    u_used: torch.Tensor,
    original_state: Dict[str, torch.Tensor],
    cf_state: Dict[str, torch.Tensor],
    neighbor_indices: List[int],
) -> Dict[str, Any]:
    row = common_detail_fields(
        args,
        sample_index,
        gt_y,
        y_original,
        k_value,
        condition,
        selected_indices,
        selected_relation_types,
        concept_names,
        c_used,
        u_used,
        original_state,
        cf_state,
        neighbor_indices,
    )
    cf_pred_y = row["cf_pred_y"]
    row.update({
        "accuracy_retention": int(cf_pred_y == gt_y),
        "harmful_flip": int(y_original == gt_y and cf_pred_y != gt_y),
        "class_flip": int(cf_pred_y != y_original),
        "delta_logit_gt": to_float(cf_state["logits"][0, gt_y] - original_state["logits"][0, gt_y]),
        "delta_prob_gt": to_float(cf_state["probs"][0, gt_y] - original_state["probs"][0, gt_y]),
    })
    return row


def get_y_cf(original_probs: torch.Tensor, y_original: int) -> int:
    n_classes = original_probs.shape[1]
    if n_classes == 2:
        return 1 - y_original
    ranked = torch.argsort(original_probs[0], descending=True).detach().cpu().tolist()
    for class_idx in ranked:
        if int(class_idx) != y_original:
            return int(class_idx)
    return y_original


def print_preview(name: str, rows: List[Dict[str, Any]], max_rows: int = 5) -> None:
    pass
    for row in rows[:max_rows]:
        pass


def format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    if minutes > 0:
        return f"{minutes:d}m{secs:02d}s"
    return f"{secs:d}s"


def add_experiment_column(rows: List[Dict[str, Any]], experiment: str) -> List[Dict[str, Any]]:
    return [{"experiment": experiment, **row} for row in rows]


def compact_low_vs_high_summary(
    rows: List[Dict[str, Any]],
    experiment: str,
    low_condition: str,
    high_condition: str,
    metrics: List[str],
) -> List[Dict[str, Any]]:
    del metrics
    indexed = {(row["sample_index"], row["K"], row["condition"]): row for row in rows}
    pair_keys = sorted({(row["sample_index"], row["K"]) for row in rows})
    by_k: Dict[int, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
    for sample_index, k_value in pair_keys:
        low = indexed.get((sample_index, k_value, low_condition))
        high = indexed.get((sample_index, k_value, high_condition))
        if low is None or high is None:
            continue
        by_k.setdefault(int(k_value), []).append((low, high))

    if experiment.startswith("A_"):
        effect_metric = "target_success"
        retained_metric = "original_class_retained"
        main_logit_metric = "delta_logit_y_cf"
        main_prob_metric = "delta_prob_y_cf"
    else:
        effect_metric = "harmful_flip"
        retained_metric = "accuracy_retention"
        main_logit_metric = "delta_logit_gt"
        main_prob_metric = "delta_prob_gt"

    def paired_mean(pairs, metric, side):
        pos = 0 if side == "low" else 1
        values = [float(pair[pos][metric]) for pair in pairs if metric in pair[pos]]
        if len(values) == 0:
            return 0.0
        return sum(values) / len(values)

    out_rows: List[Dict[str, Any]] = []
    for k_value, pairs in sorted(by_k.items()):
        first = pairs[0][0]
        low_effect = paired_mean(pairs, effect_metric, "low")
        high_effect = paired_mean(pairs, effect_metric, "high")
        low_retained = paired_mean(pairs, retained_metric, "low")
        high_retained = paired_mean(pairs, retained_metric, "high")
        low_logit = paired_mean(pairs, main_logit_metric, "low")
        high_logit = paired_mean(pairs, main_logit_metric, "high")
        low_prob = paired_mean(pairs, main_prob_metric, "low")
        high_prob = paired_mean(pairs, main_prob_metric, "high")
        low_selected = paired_mean(pairs, "mean_abs_delta_selected_refined", "low")
        high_selected = paired_mean(pairs, "mean_abs_delta_selected_refined", "high")
        low_neighbor = paired_mean(pairs, "mean_abs_delta_neighbor_refined", "low")
        high_neighbor = paired_mean(pairs, "mean_abs_delta_neighbor_refined", "high")
        out_rows.append({
            "experiment": experiment,
            "dataset": first["dataset"],
            "split": first["split"],
            "K": k_value,
            "n_pairs": len(pairs),
            "low_condition": low_condition,
            "high_condition": high_condition,
            "effect_rate_name": effect_metric,
            "low_effect_rate": low_effect,
            "high_effect_rate": high_effect,
            "delta_low_minus_high_effect_rate": low_effect - high_effect,
            "retained_rate_name": retained_metric,
            "low_retained_rate": low_retained,
            "high_retained_rate": high_retained,
            "delta_low_minus_high_retained_rate": low_retained - high_retained,
            "main_logit_delta_name": main_logit_metric,
            "low_main_logit_delta": low_logit,
            "high_main_logit_delta": high_logit,
            "delta_low_minus_high_main_logit_delta": low_logit - high_logit,
            "main_prob_delta_name": main_prob_metric,
            "low_main_prob_delta": low_prob,
            "high_main_prob_delta": high_prob,
            "delta_low_minus_high_main_prob_delta": low_prob - high_prob,
            "low_selected_refined_change": low_selected,
            "high_selected_refined_change": high_selected,
            "delta_low_minus_high_selected_refined_change": low_selected - high_selected,
            "low_neighbor_refined_change": low_neighbor,
            "high_neighbor_refined_change": high_neighbor,
            "delta_low_minus_high_neighbor_refined_change": low_neighbor - high_neighbor,
        })
    return out_rows


def case_candidate_fieldnames() -> List[str]:
    return [
        "experiment",
        "dataset",
        "split",
        "sample_index",
        "K",
        "low_condition",
        "high_condition",
        "y_original",
        "y_cf",
        "low_pred_y",
        "high_pred_y",
        "selected_concept_indices",
        "selected_concept_names",
        "selected_relation_types",
    ]


@torch.no_grad()
def main() -> None:
    args = parse_args()
    set_eval_seed(args.seed)
    configs = build_configs(args.config)
    model, datamodule, device = build_model_and_datamodule(configs, args.checkpoint, args.split)
    dataloader = get_eval_dataloader(datamodule, args.split)
    concept_names, _ = get_names(datamodule, int(configs.data.n_concepts))

    result_base = args.output_root or os.path.join(PROJECT_ROOT, "counterfactual_experiments", "results")
    result_dir = os.path.join(
        result_base,
        args.dataset,
        args.split,
        Path(args.checkpoint).stem,
    )
    ensure_dir(result_dir)
    output_files = [
        "counterfactual_summary.tsv",
        "counterfactual_low_vs_high.tsv",
        "case_study_candidates.tsv",
    ]
    legacy_output_files = [
        "counterfactual_A_detailed.tsv",
        "counterfactual_A_summary.tsv",
        "counterfactual_A_low_vs_high.tsv",
        "counterfactual_B_detailed.tsv",
        "counterfactual_B_summary.tsv",
        "counterfactual_B_low_vs_high.tsv",
    ]
    managed_output_files = output_files + legacy_output_files
    existing = [name for name in managed_output_files if os.path.exists(os.path.join(result_dir, name))]
    if existing and not args.overwrite:
        raise FileExistsError(
            f"Output files already exist under {result_dir}: {existing}. "
            "Pass --overwrite to replace them."
        )
    if args.overwrite:
        for name in managed_output_files:
            path = os.path.join(result_dir, name)
            if os.path.exists(path):
                os.remove(path)

    rows_a: List[Dict[str, Any]] = []
    rows_b: List[Dict[str, Any]] = []
    skipped_incorrect = 0
    skipped_zero_selection = 0
    examined = 0
    valid = 0
    total_samples = len(dataloader.dataset) if hasattr(dataloader, "dataset") else None
    progress_every = max(10, (total_samples or 1000) // 100)
    next_progress_examined = [progress_every]
    start_time = time.time()

    def emit_progress(force: bool = False) -> None:
        if not force and examined < next_progress_examined[0]:
            return
        elapsed = time.time() - start_time
        if total_samples is not None and examined > 0:
            eta = elapsed / examined * max(0, total_samples - examined)
            total_text = f"{examined}/{total_samples}"
            eta_text = format_seconds(eta)
        else:
            total_text = str(examined)
            eta_text = "unknown"
        pass
        next_progress_examined[0] = examined + progress_every

    pass

    for batch in dataloader:
        x, y, c_gt, _ = unpack_batch(batch)
        batch_size = int(y.shape[0])
        x = x.to(device)
        y = y.to(device)
        c_gt = c_gt.to(device).float()
        alpha, beta, c_raw_batch, u_raw_batch = extract_raw_concepts(model, x)
        del alpha, beta

        for batch_idx in range(batch_size):
            sample_index = examined
            examined += 1
            c_raw = c_raw_batch[batch_idx:batch_idx + 1]
            u_raw = u_raw_batch[batch_idx:batch_idx + 1]
            c_gt_one = c_gt[batch_idx:batch_idx + 1]
            gt_y = to_int(y[batch_idx])
            original_state = run_state(model, c_raw, u_raw)
            y_original = to_int(original_state["pred"][0])
            if y_original != gt_y:
                skipped_incorrect += 1
                emit_progress()
                continue

            y_cf = get_y_cf(original_state["probs"], y_original)
            selection = select_counterfactual_concepts(
                model,
                c_raw,
                u_raw,
                original_state,
                y_original,
                y_cf,
            )
            if float(selection["selection_score"].max().item()) <= 0.0:
                skipped_zero_selection += 1
                emit_progress()
                continue

            sorted_indices = torch.argsort(selection["selection_score"], descending=True).detach().cpu().tolist()
            for k_value in TOP_K_CONCEPTS_LIST:
                k_eff = min(k_value, len(sorted_indices))
                selected_indices = [int(idx) for idx in sorted_indices[:k_eff]]
                selected_relation_types = [selection["relation_types"][idx] for idx in selected_indices]
                neighbor_indices = get_neighbors_for_selection(
                    selected_indices,
                    selected_relation_types,
                    selection["A_co"],
                    selection["A_imp"],
                    selection["A_exc"],
                )

                for condition, mode in [
                    ("original", "original"),
                    ("recbm_flip_low_u", "flip_low_u"),
                    ("recbm_flip_high_u", "flip_high_u"),
                    ("recbm_high_u_only", "high_u_only"),
                ]:
                    c_used, u_used = modify_concepts(c_raw, u_raw, selected_indices, mode)
                    cf_state = original_state if condition == "original" else run_state(model, c_used, u_used)
                    rows_a.append(make_a_row(
                        args,
                        sample_index,
                        gt_y,
                        y_original,
                        y_cf,
                        k_value,
                        condition,
                        selected_indices,
                        selected_relation_types,
                        concept_names,
                        c_used,
                        u_used,
                        original_state,
                        cf_state,
                        neighbor_indices,
                    ))

                for condition, mode in [
                    ("original", "original"),
                    ("wrong_low_u", "wrong_low_u"),
                    ("wrong_high_u", "wrong_high_u"),
                ]:
                    c_used, u_used = modify_concepts(c_raw, u_raw, selected_indices, mode, c_gt=c_gt_one)
                    cf_state = original_state if condition == "original" else run_state(model, c_used, u_used)
                    rows_b.append(make_b_row(
                        args,
                        sample_index,
                        gt_y,
                        y_original,
                        k_value,
                        condition,
                        selected_indices,
                        selected_relation_types,
                        concept_names,
                        c_used,
                        u_used,
                        original_state,
                        cf_state,
                        neighbor_indices,
                    ))

            valid += 1
            emit_progress()
            if args.max_samples is not None and args.max_samples > 0 and valid >= args.max_samples:
                emit_progress(force=True)
                break
        if args.max_samples is not None and args.max_samples > 0 and valid >= args.max_samples:
            break

    emit_progress(force=True)

    summary_a = add_experiment_column(
        summarize_rows(rows_a, ["dataset", "split", "K", "condition"], A_METRICS),
        "A_reliability_conditioned_counterfactual",
    )
    summary_b = add_experiment_column(
        summarize_rows(rows_b, ["dataset", "split", "K", "condition"], B_METRICS),
        "B_resistance_to_unreliable_wrong_evidence",
    )
    compact_low_high = (
        compact_low_vs_high_summary(
            rows_a,
            "A_reliability_conditioned_counterfactual",
            "recbm_flip_low_u",
            "recbm_flip_high_u",
            A_METRICS,
        )
        + compact_low_vs_high_summary(
            rows_b,
            "B_resistance_to_unreliable_wrong_evidence",
            "wrong_low_u",
            "wrong_high_u",
            B_METRICS,
        )
    )

    index_a = {(row["sample_index"], row["K"], row["condition"]): row for row in rows_a}
    index_b = {(row["sample_index"], row["K"], row["condition"]): row for row in rows_b}
    case_rows: List[Dict[str, Any]] = []
    for row in rows_a:
        if row["condition"] != "recbm_flip_low_u":
            continue
        high = index_a.get((row["sample_index"], row["K"], "recbm_flip_high_u"))
        if high is not None and int(row["class_flip"]) == 1 and int(high["original_class_retained"]) == 1:
            case_rows.append({
                "experiment": "A",
                "dataset": row["dataset"],
                "split": row["split"],
                "sample_index": row["sample_index"],
                "K": row["K"],
                "low_condition": row["condition"],
                "high_condition": high["condition"],
                "y_original": row["y_original"],
                "y_cf": row["y_cf"],
                "low_pred_y": row["cf_pred_y"],
                "high_pred_y": high["cf_pred_y"],
                "selected_concept_indices": row["selected_concept_indices"],
                "selected_concept_names": row["selected_concept_names"],
                "selected_relation_types": row["selected_relation_types"],
            })
    for row in rows_b:
        if row["condition"] != "wrong_low_u":
            continue
        high = index_b.get((row["sample_index"], row["K"], "wrong_high_u"))
        if high is not None and int(row["harmful_flip"]) == 1 and int(high["accuracy_retention"]) == 1:
            case_rows.append({
                "experiment": "B",
                "dataset": row["dataset"],
                "split": row["split"],
                "sample_index": row["sample_index"],
                "K": row["K"],
                "low_condition": row["condition"],
                "high_condition": high["condition"],
                "y_original": row["y_original"],
                "low_pred_y": row["cf_pred_y"],
                "high_pred_y": high["cf_pred_y"],
                "selected_concept_indices": row["selected_concept_indices"],
                "selected_concept_names": row["selected_concept_names"],
                "selected_relation_types": row["selected_relation_types"],
            })

    compact_summary = summary_a + summary_b
    write_tsv(os.path.join(result_dir, "counterfactual_summary.tsv"), compact_summary)
    write_tsv(os.path.join(result_dir, "counterfactual_low_vs_high.tsv"), compact_low_high)
    write_tsv(
        os.path.join(result_dir, "case_study_candidates.tsv"),
        case_rows,
        fieldnames=case_candidate_fieldnames(),
    )

    pass
    print_preview("counterfactual_summary", compact_summary)
    print_preview("counterfactual_low_vs_high", compact_low_high)


if __name__ == "__main__":
    main()
