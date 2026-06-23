import argparse
import math
import os
from statistics import NormalDist

import numpy as np
import torch
from sklearn import metrics as sk_metrics

from eval_common import (
    parse_eval_args_common,
    set_eval_seed,
    unpack_batch,
    build_configs_from_remaining_argv,
    build_model_and_datamodule,
    get_eval_dataloader,
    save_json,
    extract_raw_concepts,
    refine_concepts_from_prob,
    concat_tensor_list,
    add_state_metrics,
)
from data import get_datamodules


def get_ordered_table_keys():
    return [
        "selected_threshold",
        "selected_high_threshold",
        "selected_low_threshold",
        "train_uncertainty_error_auroc",
        "wilson_confidence",
        "low_risk_alpha",
        "high_risk_alpha",
        "low_coverage_max",
        "high_coverage_max",
        "selected_tpr",
        "selected_fpr",
        "selected_specificity",
        "selected_high_coverage",
        "selected_high_ppv",
        "selected_high_bad_rate",
        "selected_high_risk_upper_bound",
        "selected_low_npv",
        "selected_low_wrong_rate",
        "selected_low_bad_rate",
        "selected_low_risk_upper_bound",
        "selected_low_coverage",
        "uncertainty_intervention_mode",
        "high_clamp_value",
        "low_clamp_value",
        "high_uncertainty_coverage",
        "high_uncertainty_raw_error_rate",
        "low_uncertainty_coverage",
        "low_uncertainty_raw_error_rate",
        "c_raw_acc",
        "c_raw_refined_acc",
        "c_raw_threshold_refined_acc",
        "c_raw_f1",
        "c_raw_refined_f1",
        "c_raw_threshold_refined_f1",
        "y_raw_h1_acc",
        "y_raw_refined_h2_acc",
        "y_raw_threshold_refined_h2_acc",
        "high_uncertainty_raw_wrong_count",
        "high_uncertainty_raw_correct_count",
        "high_uncertainty_wrong_to_correct_count",
        "high_uncertainty_correct_to_wrong_count",
        "high_uncertainty_net_correct_gain_count",
        "high_uncertainty_wrong_to_correct_rate",
        "high_uncertainty_correct_to_wrong_rate",
        "high_uncertainty_move_toward_gt_count",
        "high_uncertainty_move_away_from_gt_count",
        "high_uncertainty_move_toward_gt_rate",
        "high_uncertainty_move_away_from_gt_rate",
        "high_uncertainty_raw_correct_move_toward_gt_count",
        "high_uncertainty_raw_correct_move_away_from_gt_count",
        "high_uncertainty_raw_correct_move_toward_gt_rate",
        "high_uncertainty_raw_correct_move_away_from_gt_rate",
        "high_uncertainty_raw_wrong_move_toward_gt_count",
        "high_uncertainty_raw_wrong_move_away_from_gt_count",
        "high_uncertainty_raw_wrong_move_toward_gt_rate",
        "high_uncertainty_raw_wrong_move_away_from_gt_rate",
        "low_uncertainty_raw_wrong_count",
        "low_uncertainty_raw_correct_count",
        "low_uncertainty_wrong_to_correct_count",
        "low_uncertainty_correct_to_wrong_count",
        "low_uncertainty_net_correct_gain_count",
        "low_uncertainty_wrong_to_correct_rate",
        "low_uncertainty_correct_to_wrong_rate",
        "intervened_coverage",
        "intervened_raw_wrong_count",
        "intervened_raw_correct_count",
        "intervened_wrong_to_correct_count",
        "intervened_correct_to_wrong_count",
        "intervened_net_correct_gain_count",
        "intervened_wrong_to_correct_rate",
        "intervened_correct_to_wrong_rate",
        "intervened_move_toward_gt_count",
        "intervened_move_away_from_gt_count",
        "intervened_move_toward_gt_rate",
        "intervened_move_away_from_gt_rate",
        "intervened_raw_correct_move_toward_gt_count",
        "intervened_raw_correct_move_away_from_gt_count",
        "intervened_raw_correct_move_toward_gt_rate",
        "intervened_raw_correct_move_away_from_gt_rate",
        "intervened_raw_wrong_move_toward_gt_count",
        "intervened_raw_wrong_move_away_from_gt_count",
        "intervened_raw_wrong_move_toward_gt_rate",
        "intervened_raw_wrong_move_away_from_gt_rate",
    ]


def format_table_value(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return f"{float(value):.6f}"
    except (TypeError, ValueError):
        return str(value)


def save_threshold_table_tsv(summary, ordered_keys, json_save_path):
    tsv_path = os.path.splitext(json_save_path)[0] + "_table.tsv"
    save_dir = os.path.dirname(tsv_path)
    if save_dir != "":
        os.makedirs(save_dir, exist_ok=True)
    with open(tsv_path, "w", encoding="utf-8") as f:
        f.write("\t".join(ordered_keys) + "\n")
        f.write("\t".join(format_table_value(summary.get(key, None)) for key in ordered_keys) + "\n")
    print(f"[saved] {tsv_path}")


def parse_exp_args(remaining):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--threshold-configs", type=str, default=None)
    parser.add_argument("--high-threshold", type=float, default=None)
    parser.add_argument("--low-threshold", type=float, default=None)
    parser.add_argument("--wilson-confidence", type=float, default=0.95)
    parser.add_argument("--low-risk-alpha", type=float, default=0.01)
    parser.add_argument("--high-risk-alpha", type=float, default=0.20)
    parser.add_argument("--low-coverage-max", type=float, default=0.5)
    parser.add_argument("--high-coverage-max", type=float, default=0.1)
    parser.add_argument(
        "--uncertainty-intervention-mode",
        type=str,
        default="high_to_one",
        choices=["high_to_one", "low_to_zero", "both"],
    )
    parser.add_argument("--high-clamp-value", type=float, default=1.0)
    parser.add_argument("--low-clamp-value", type=float, default=0.0)
    return parser.parse_known_args(remaining)


def safe_float(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def safe_mask_mean(values: torch.Tensor, mask: torch.Tensor):
    mask = mask.bool()
    if mask.float().sum().item() == 0:
        return None
    return float(values[mask].float().mean().item())


def safe_rate(numerator_mask: torch.Tensor, denominator_mask: torch.Tensor):
    denom = denominator_mask.float().sum().item()
    if denom == 0:
        return None
    return float((numerator_mask & denominator_mask).float().sum().item() / denom)


def validate_probability_arg(name, value):
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"--{name} must be in [0, 1], got {value}")
    return value


@torch.no_grad()
def collect_train_uncertainty_error(model, train_loader, device, num_batches):
    all_uncertainty = []
    all_error = []
    for batch_idx, batch in enumerate(train_loader):
        if num_batches > 0 and batch_idx >= num_batches:
            break
        x, _, c, _ = unpack_batch(batch)
        x = x.to(device)
        c = c.to(device).float()
        _, _, c_raw, u_raw = extract_raw_concepts(model, x)
        concept_error = (c_raw >= 0.5) != (c >= 0.5)
        all_uncertainty.append(u_raw.detach().cpu().reshape(-1))
        all_error.append(concept_error.detach().cpu().reshape(-1).long())

    if len(all_uncertainty) == 0:
        raise RuntimeError("No training batches were collected for threshold selection.")
    return torch.cat(all_uncertainty).numpy(), torch.cat(all_error).numpy()


def compute_train_auroc(uncertainty, concept_error):
    positives = int(concept_error.sum())
    negatives = int((1 - concept_error).sum())
    if positives == 0 or negatives == 0:
        return None
    return float(sk_metrics.roc_auc_score(concept_error, uncertainty))


def no_low_threshold(uncertainty):
    return float(np.nextafter(float(np.min(uncertainty)), -np.inf))


def no_high_threshold(uncertainty):
    return float(np.nextafter(float(np.max(uncertainty)), np.inf))


def wilson_upper_bound_array(k, n, confidence):
    confidence = validate_probability_arg("wilson-confidence", confidence)
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    k = np.asarray(k, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    out = np.full_like(n, np.nan, dtype=np.float64)
    valid = n > 0
    phat = np.zeros_like(n, dtype=np.float64)
    phat[valid] = k[valid] / n[valid]
    denom = 1.0 + z * z / n[valid]
    center = phat[valid] + z * z / (2.0 * n[valid])
    margin = z * np.sqrt(
        phat[valid] * (1.0 - phat[valid]) / n[valid]
        + z * z / (4.0 * n[valid] * n[valid])
    )
    out[valid] = (center + margin) / denom
    return out


def build_low_wilson_table(uncertainty, concept_error, wilson_confidence):
    order = np.argsort(uncertainty, kind="mergesort")
    sorted_scores = uncertainty[order]
    sorted_error = concept_error[order].astype(np.int64)
    cumulative_wrong = np.cumsum(sorted_error)
    candidate_ends = np.nonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])[0]
    counts = candidate_ends + 1
    bad_counts = cumulative_wrong[candidate_ends]
    coverage = counts / len(uncertainty)
    bad_rate = bad_counts / counts
    risk_upper = wilson_upper_bound_array(bad_counts, counts, wilson_confidence)
    return {
        "thresholds": sorted_scores[candidate_ends].astype(np.float64),
        "counts": counts.astype(np.float64),
        "bad_counts": bad_counts.astype(np.float64),
        "coverage": coverage.astype(np.float64),
        "bad_rate": bad_rate.astype(np.float64),
        "risk_upper_bound": risk_upper.astype(np.float64),
    }


def build_high_wilson_table(uncertainty, concept_error, wilson_confidence):
    order = np.argsort(uncertainty, kind="mergesort")
    sorted_scores = uncertainty[order]
    sorted_error = concept_error[order].astype(np.int64)
    cumulative_wrong = np.cumsum(sorted_error)
    candidate_ends = np.nonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])[0]
    total = len(uncertainty)
    total_wrong = int(concept_error.sum())
    total_correct = total - total_wrong

    thresholds = [float(np.nextafter(float(np.min(uncertainty)), -np.inf))]
    counts = [float(total)]
    wrong_counts = [float(total_wrong)]
    correct_bad_counts = [float(total_correct)]
    for end in candidate_ends:
        selected_count = total - int(end + 1)
        selected_wrong = total_wrong - int(cumulative_wrong[end])
        thresholds.append(float(sorted_scores[end]))
        counts.append(float(selected_count))
        wrong_counts.append(float(selected_wrong))
        correct_bad_counts.append(float(selected_count - selected_wrong))

    thresholds = np.asarray(thresholds, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    wrong_counts = np.asarray(wrong_counts, dtype=np.float64)
    bad_counts = np.asarray(correct_bad_counts, dtype=np.float64)
    coverage = counts / float(total)
    bad_rate = np.full_like(counts, np.nan, dtype=np.float64)
    valid = counts > 0
    bad_rate[valid] = bad_counts[valid] / counts[valid]
    risk_upper = wilson_upper_bound_array(bad_counts, counts, wilson_confidence)

    tpr = np.full_like(counts, np.nan, dtype=np.float64)
    fpr = np.full_like(counts, np.nan, dtype=np.float64)
    if total_wrong > 0:
        tpr = wrong_counts / float(total_wrong)
    if total_correct > 0:
        fpr = bad_counts / float(total_correct)
    return {
        "thresholds": thresholds,
        "counts": counts,
        "bad_counts": bad_counts,
        "wrong_counts": wrong_counts,
        "coverage": coverage,
        "bad_rate": bad_rate,
        "risk_upper_bound": risk_upper,
        "tpr": tpr,
        "fpr": fpr,
    }


def feasible_wilson_indices(table, risk_alpha, coverage_max):
    risk_alpha = validate_probability_arg("risk-alpha", risk_alpha)
    coverage_max = validate_probability_arg("coverage-max", coverage_max)
    return np.nonzero(
        (table["counts"] > 0)
        & (table["coverage"] <= coverage_max)
        & (table["risk_upper_bound"] <= risk_alpha)
        & np.isfinite(table["risk_upper_bound"])
    )[0]


def select_wilson_index(table, risk_alpha, coverage_max):
    indices = feasible_wilson_indices(table, risk_alpha, coverage_max)
    if len(indices) == 0:
        return None
    coverage = table["coverage"][indices]
    max_coverage = coverage.max()
    best = indices[coverage == max_coverage]
    upper = table["risk_upper_bound"][best]
    return int(best[np.argmin(upper)])


def low_empty_selection(uncertainty, fallback):
    return {
        "mode": "train_selected",
        "threshold_rule": "wilson_set_risk",
        "selected_low_threshold": no_low_threshold(uncertainty),
        "selected_low_bad_event": "raw_wrong_in_selected_low",
        "selected_low_count": 0.0,
        "selected_low_bad_count": 0.0,
        "selected_low_bad_rate": None,
        "selected_low_risk_upper_bound": None,
        "selected_low_coverage": 0.0,
        "selected_low_npv": None,
        "selected_low_wrong_rate": None,
        "fallback": fallback,
    }


def high_empty_selection(uncertainty, fallback):
    return {
        "mode": "train_selected",
        "threshold_rule": "wilson_set_risk",
        "selected_high_threshold": no_high_threshold(uncertainty),
        "selected_high_bad_event": "raw_correct_in_selected_high",
        "selected_high_count": 0.0,
        "selected_high_bad_count": 0.0,
        "selected_high_bad_rate": None,
        "selected_high_risk_upper_bound": None,
        "selected_high_coverage": 0.0,
        "selected_high_ppv": None,
        "selected_high_tpr": 0.0,
        "selected_high_fpr": 0.0,
        "selected_high_specificity": 1.0,
        "fallback": fallback,
    }


def make_low_selection(uncertainty, concept_error, table, idx, exp_args, fallback=None):
    if idx is None:
        selection = low_empty_selection(
            uncertainty,
            fallback or "no_threshold_satisfied_wilson_low_risk_use_empty_set",
        )
    else:
        bad_rate = float(table["bad_rate"][idx])
        selection = {
            "mode": "train_selected",
            "threshold_rule": "wilson_set_risk",
            "selected_low_threshold": float(table["thresholds"][idx]),
            "selected_low_bad_event": "raw_wrong_in_selected_low",
            "selected_low_count": float(table["counts"][idx]),
            "selected_low_bad_count": float(table["bad_counts"][idx]),
            "selected_low_bad_rate": bad_rate,
            "selected_low_risk_upper_bound": float(table["risk_upper_bound"][idx]),
            "selected_low_coverage": float(table["coverage"][idx]),
            "selected_low_npv": float(1.0 - bad_rate),
            "selected_low_wrong_rate": bad_rate,
            "fallback": fallback,
        }
    selection.update(
        {
            "wilson_confidence": float(exp_args.wilson_confidence),
            "low_risk_alpha": float(exp_args.low_risk_alpha),
            "low_coverage_max": float(exp_args.low_coverage_max),
            "train_error_positive_count": int(concept_error.sum()),
            "train_error_negative_count": int((1 - concept_error).sum()),
            "train_uncertainty_error_auroc": compute_train_auroc(uncertainty, concept_error),
        }
    )
    return selection


def make_high_selection(uncertainty, concept_error, table, idx, exp_args, fallback=None):
    if idx is None:
        selection = high_empty_selection(
            uncertainty,
            fallback or "no_threshold_satisfied_wilson_high_risk_use_empty_set",
        )
    else:
        bad_rate = float(table["bad_rate"][idx])
        fpr = safe_float(table["fpr"][idx])
        selection = {
            "mode": "train_selected",
            "threshold_rule": "wilson_set_risk",
            "selected_high_threshold": float(table["thresholds"][idx]),
            "selected_high_bad_event": "raw_correct_in_selected_high",
            "selected_high_count": float(table["counts"][idx]),
            "selected_high_bad_count": float(table["bad_counts"][idx]),
            "selected_high_bad_rate": bad_rate,
            "selected_high_risk_upper_bound": float(table["risk_upper_bound"][idx]),
            "selected_high_coverage": float(table["coverage"][idx]),
            "selected_high_ppv": float(1.0 - bad_rate),
            "selected_high_tpr": safe_float(table["tpr"][idx]),
            "selected_high_fpr": fpr,
            "selected_high_specificity": None if fpr is None else float(1.0 - fpr),
            "fallback": fallback,
        }
    selection.update(
        {
            "wilson_confidence": float(exp_args.wilson_confidence),
            "high_risk_alpha": float(exp_args.high_risk_alpha),
            "high_coverage_max": float(exp_args.high_coverage_max),
            "train_error_positive_count": int(concept_error.sum()),
            "train_error_negative_count": int((1 - concept_error).sum()),
            "train_uncertainty_error_auroc": compute_train_auroc(uncertainty, concept_error),
        }
    )
    return selection


def select_low_threshold(uncertainty, concept_error, exp_args):
    table = build_low_wilson_table(uncertainty, concept_error, exp_args.wilson_confidence)
    idx = select_wilson_index(table, exp_args.low_risk_alpha, exp_args.low_coverage_max)
    return make_low_selection(uncertainty, concept_error, table, idx, exp_args)


def select_high_threshold(uncertainty, concept_error, exp_args):
    table = build_high_wilson_table(uncertainty, concept_error, exp_args.wilson_confidence)
    idx = select_wilson_index(table, exp_args.high_risk_alpha, exp_args.high_coverage_max)
    return make_high_selection(uncertainty, concept_error, table, idx, exp_args)


def select_both_thresholds(uncertainty, concept_error, exp_args):
    low_table = build_low_wilson_table(uncertainty, concept_error, exp_args.wilson_confidence)
    high_table = build_high_wilson_table(uncertainty, concept_error, exp_args.wilson_confidence)
    low_indices = list(feasible_wilson_indices(low_table, exp_args.low_risk_alpha, exp_args.low_coverage_max))
    high_indices = list(feasible_wilson_indices(high_table, exp_args.high_risk_alpha, exp_args.high_coverage_max))

    low_candidates = [(no_low_threshold(uncertainty), 0.0, None)] + [
        (float(low_table["thresholds"][idx]), float(low_table["coverage"][idx]), int(idx))
        for idx in low_indices
    ]
    high_candidates = [(no_high_threshold(uncertainty), 0.0, None)] + [
        (float(high_table["thresholds"][idx]), float(high_table["coverage"][idx]), int(idx))
        for idx in high_indices
    ]

    best_pair = None
    best_score = -1.0
    best_balance = -1.0
    for low_threshold, low_coverage, low_idx in low_candidates:
        for high_threshold, high_coverage, high_idx in high_candidates:
            if not low_threshold < high_threshold:
                continue
            score = low_coverage + high_coverage
            balance = min(low_coverage, high_coverage)
            if score > best_score or (score == best_score and balance > best_balance):
                best_score = score
                best_balance = balance
                best_pair = (low_idx, high_idx)

    if best_pair is None:
        return (
            low_empty_selection(uncertainty, "no_non_overlapping_wilson_pair_use_empty_low"),
            high_empty_selection(uncertainty, "no_non_overlapping_wilson_pair_use_empty_high"),
        )

    low_idx, high_idx = best_pair
    return (
        make_low_selection(
            uncertainty,
            concept_error,
            low_table,
            low_idx,
            exp_args,
            fallback=None if low_idx is not None else "joint_wilson_selected_empty_low",
        ),
        make_high_selection(
            uncertainty,
            concept_error,
            high_table,
            high_idx,
            exp_args,
            fallback=None if high_idx is not None else "joint_wilson_selected_empty_high",
        ),
    )


def select_thresholds_from_train(uncertainty, concept_error, intervention_mode, exp_args):
    if intervention_mode == "high_to_one":
        high = select_high_threshold(uncertainty, concept_error, exp_args)
        low = None
    elif intervention_mode == "low_to_zero":
        high = None
        low = select_low_threshold(uncertainty, concept_error, exp_args)
    elif intervention_mode == "both":
        low, high = select_both_thresholds(uncertainty, concept_error, exp_args)
    else:
        raise ValueError(f"Unknown uncertainty intervention mode: {intervention_mode}")

    auroc = None
    if high is not None:
        auroc = high.get("train_uncertainty_error_auroc")
    if auroc is None and low is not None:
        auroc = low.get("train_uncertainty_error_auroc")
    return {
        "mode": "train_selected",
        "threshold_rule": "wilson_set_risk",
        "wilson_confidence": float(exp_args.wilson_confidence),
        "low_risk_alpha": float(exp_args.low_risk_alpha),
        "high_risk_alpha": float(exp_args.high_risk_alpha),
        "low_coverage_max": float(exp_args.low_coverage_max),
        "high_coverage_max": float(exp_args.high_coverage_max),
        "train_uncertainty_error_auroc": auroc,
        "high_threshold_selection": high,
        "low_threshold_selection": low,
    }


@torch.no_grad()
def collect_eval_outputs(
    model,
    loader,
    device,
    high_threshold,
    low_threshold,
    intervention_mode,
    high_clamp_value,
    low_clamp_value,
    num_batches,
):
    buffers = {
        "y": [],
        "c": [],
        "c_raw": [],
        "u_raw": [],
        "u_thresholded": [],
        "high_uncertainty_mask": [],
        "low_uncertainty_mask": [],
        "intervened_uncertainty_mask": [],
        "c_raw_refined": [],
        "c_raw_threshold_refined": [],
    }
    for batch_idx, batch in enumerate(loader):
        if num_batches > 0 and batch_idx >= num_batches:
            break
        x, y, c, _ = unpack_batch(batch)
        x = x.to(device)
        y = y.to(device)
        c = c.to(device).float()

        _, _, c_raw, u_raw = extract_raw_concepts(model, x)
        c_raw_refined, _ = refine_concepts_from_prob(model, c_raw, u_raw)
        high_uncertainty_mask = torch.zeros_like(u_raw, dtype=torch.bool) if high_threshold is None else u_raw > float(high_threshold)
        low_uncertainty_mask = torch.zeros_like(u_raw, dtype=torch.bool) if low_threshold is None else u_raw <= float(low_threshold)
        u_thresholded = u_raw.clone()
        if intervention_mode == "high_to_one":
            if high_threshold is None:
                raise ValueError("high_to_one requires a high threshold")
            intervened_uncertainty_mask = high_uncertainty_mask
            u_thresholded[intervened_uncertainty_mask] = float(high_clamp_value)
        elif intervention_mode == "low_to_zero":
            if low_threshold is None:
                raise ValueError("low_to_zero requires a low threshold")
            intervened_uncertainty_mask = low_uncertainty_mask
            u_thresholded[intervened_uncertainty_mask] = float(low_clamp_value)
        elif intervention_mode == "both":
            if high_threshold is None or low_threshold is None:
                raise ValueError("both requires both high and low thresholds")
            if float(low_threshold) >= float(high_threshold):
                raise ValueError("both requires selected_low_threshold < selected_high_threshold")
            intervened_uncertainty_mask = high_uncertainty_mask | low_uncertainty_mask
            u_thresholded[high_uncertainty_mask] = float(high_clamp_value)
            u_thresholded[low_uncertainty_mask] = float(low_clamp_value)
        else:
            raise ValueError(f"Unknown uncertainty intervention mode: {intervention_mode}")
        u_thresholded = u_thresholded.clamp(0.0, 1.0)
        c_raw_threshold_refined, _ = refine_concepts_from_prob(model, c_raw, u_thresholded)

        for key, value in [
            ("y", y),
            ("c", c),
            ("c_raw", c_raw),
            ("u_raw", u_raw),
            ("u_thresholded", u_thresholded),
            ("high_uncertainty_mask", high_uncertainty_mask),
            ("low_uncertainty_mask", low_uncertainty_mask),
            ("intervened_uncertainty_mask", intervened_uncertainty_mask),
            ("c_raw_refined", c_raw_refined),
            ("c_raw_threshold_refined", c_raw_threshold_refined),
        ]:
            buffers[key].append(value.detach().cpu())

    if len(buffers["y"]) == 0:
        raise RuntimeError("No evaluation batches were collected.")

    data = {key: concat_tensor_list(value) for key, value in buffers.items()}
    data["high_uncertainty_mask"] = data["high_uncertainty_mask"].bool()
    data["low_uncertainty_mask"] = data["low_uncertainty_mask"].bool()
    data["intervened_uncertainty_mask"] = data["intervened_uncertainty_mask"].bool()
    return data


def add_mask_probability_diagnostics(summary, prefix, mask, raw_correct, c_raw, c_refined, c_gt_float):
    raw_wrong = ~raw_correct
    masked_raw_wrong = mask & raw_wrong
    masked_raw_correct = mask & raw_correct
    raw_l1 = (c_raw - c_gt_float).abs()
    refined_l1 = (c_refined - c_gt_float).abs()
    l1_delta = refined_l1 - raw_l1
    move_toward = refined_l1 < raw_l1
    move_away = refined_l1 > raw_l1
    no_change = refined_l1 == raw_l1

    summary[f"{prefix}_move_toward_gt_count"] = float((mask & move_toward).float().sum().item())
    summary[f"{prefix}_move_away_from_gt_count"] = float((mask & move_away).float().sum().item())
    summary[f"{prefix}_no_l1_change_count"] = float((mask & no_change).float().sum().item())
    summary[f"{prefix}_move_toward_gt_rate"] = safe_rate(move_toward, mask)
    summary[f"{prefix}_move_away_from_gt_rate"] = safe_rate(move_away, mask)
    summary[f"{prefix}_no_l1_change_rate"] = safe_rate(no_change, mask)
    summary[f"{prefix}_mean_l1_delta_gt"] = safe_mask_mean(l1_delta, mask)

    for sub_name, sub_mask in [
        ("raw_correct", masked_raw_correct),
        ("raw_wrong", masked_raw_wrong),
    ]:
        summary[f"{prefix}_{sub_name}_move_toward_gt_count"] = float(
            (sub_mask & move_toward).float().sum().item()
        )
        summary[f"{prefix}_{sub_name}_move_away_from_gt_count"] = float(
            (sub_mask & move_away).float().sum().item()
        )
        summary[f"{prefix}_{sub_name}_no_l1_change_count"] = float(
            (sub_mask & no_change).float().sum().item()
        )
        summary[f"{prefix}_{sub_name}_move_toward_gt_rate"] = safe_rate(move_toward, sub_mask)
        summary[f"{prefix}_{sub_name}_move_away_from_gt_rate"] = safe_rate(move_away, sub_mask)
        summary[f"{prefix}_{sub_name}_no_l1_change_rate"] = safe_rate(no_change, sub_mask)
        summary[f"{prefix}_{sub_name}_mean_l1_delta_gt"] = safe_mask_mean(l1_delta, sub_mask)


def add_mask_transition_diagnostics(summary, prefix, mask, raw_correct, threshold_refined_correct, c_raw, c_refined, c_gt_float):
    raw_wrong = ~raw_correct
    masked_raw_wrong = mask & raw_wrong
    masked_raw_correct = mask & raw_correct
    masked_wrong_to_correct = masked_raw_wrong & threshold_refined_correct
    masked_correct_to_wrong = masked_raw_correct & (~threshold_refined_correct)
    summary[f"{prefix}_count"] = float(mask.float().sum().item())
    summary[f"{prefix}_coverage"] = float(mask.float().mean().item())
    summary[f"{prefix}_raw_wrong_count"] = float(masked_raw_wrong.float().sum().item())
    summary[f"{prefix}_raw_correct_count"] = float(masked_raw_correct.float().sum().item())
    summary[f"{prefix}_wrong_to_correct_count"] = float(masked_wrong_to_correct.float().sum().item())
    summary[f"{prefix}_correct_to_wrong_count"] = float(masked_correct_to_wrong.float().sum().item())
    summary[f"{prefix}_net_correct_gain_count"] = float(
        masked_wrong_to_correct.float().sum().item() - masked_correct_to_wrong.float().sum().item()
    )
    summary[f"{prefix}_wrong_to_correct_rate"] = safe_rate(masked_wrong_to_correct, masked_raw_wrong)
    summary[f"{prefix}_correct_to_wrong_rate"] = safe_rate(masked_correct_to_wrong, masked_raw_correct)
    add_mask_probability_diagnostics(summary, prefix, mask, raw_correct, c_raw, c_refined, c_gt_float)


def add_mask_accuracy_diagnostics(summary, prefix, mask, raw_correct, natural_refined_correct, threshold_refined_correct, c_raw, c_refined, c_gt_float):
    raw_wrong = ~raw_correct
    summary[f"{prefix}_raw_error_rate"] = safe_mask_mean(raw_wrong, mask)
    summary[f"{prefix}_raw_acc"] = safe_mask_mean(raw_correct, mask)
    summary[f"{prefix}_natural_refined_acc"] = safe_mask_mean(natural_refined_correct, mask)
    summary[f"{prefix}_threshold_refined_acc"] = safe_mask_mean(threshold_refined_correct, mask)
    add_mask_transition_diagnostics(
        summary, prefix, mask, raw_correct, threshold_refined_correct, c_raw, c_refined, c_gt_float
    )


def add_uncertainty_diagnostics(summary, data):
    high_mask = data["high_uncertainty_mask"].bool()
    low_mask = data["low_uncertainty_mask"].bool()
    intervened_mask = data["intervened_uncertainty_mask"].bool()
    c_gt = data["c"] >= 0.5
    raw_pred = data["c_raw"] >= 0.5
    refined_pred = data["c_raw_threshold_refined"] >= 0.5
    natural_refined_pred = data["c_raw_refined"] >= 0.5

    raw_correct = raw_pred == c_gt
    threshold_refined_correct = refined_pred == c_gt
    natural_refined_correct = natural_refined_pred == c_gt

    add_mask_accuracy_diagnostics(
        summary,
        "high_uncertainty",
        high_mask,
        raw_correct,
        natural_refined_correct,
        threshold_refined_correct,
        data["c_raw"],
        data["c_raw_threshold_refined"],
        data["c"].float(),
    )
    add_mask_accuracy_diagnostics(
        summary,
        "low_uncertainty",
        low_mask,
        raw_correct,
        natural_refined_correct,
        threshold_refined_correct,
        data["c_raw"],
        data["c_raw_threshold_refined"],
        data["c"].float(),
    )
    add_mask_accuracy_diagnostics(
        summary,
        "intervened",
        intervened_mask,
        raw_correct,
        natural_refined_correct,
        threshold_refined_correct,
        data["c_raw"],
        data["c_raw_threshold_refined"],
        data["c"].float(),
    )

    outside_high_mask = ~high_mask
    summary["outside_high_uncertainty_count"] = float(outside_high_mask.float().sum().item())
    summary["outside_high_uncertainty_coverage"] = float(outside_high_mask.float().mean().item())
    summary["outside_high_uncertainty_threshold_refined_l1_drift"] = safe_mask_mean(
        (data["c_raw_threshold_refined"] - data["c_raw"]).abs(),
        outside_high_mask,
    )
    summary["outside_high_uncertainty_threshold_refined_binary_flip_rate"] = safe_mask_mean(
        refined_pred != raw_pred,
        outside_high_mask,
    )
    summary["thresholded_uncertainty_changed_fraction"] = float(
        (data["u_thresholded"] != data["u_raw"]).float().mean().item()
    )
    summary["thresholded_uncertainty_mean_delta"] = float(
        (data["u_thresholded"] - data["u_raw"]).float().mean().item()
    )
    summary["total_concept_positions"] = float(high_mask.numel())


def get_primary_threshold(intervention_mode, high_threshold, low_threshold):
    if intervention_mode == "high_to_one":
        return high_threshold
    if intervention_mode == "low_to_zero":
        return low_threshold
    return None


def build_manual_threshold_selection(exp_args, selected_high_threshold, selected_low_threshold):
    return {
        "mode": "manual",
        "threshold_rule": "manual",
        "wilson_confidence": float(exp_args.wilson_confidence),
        "low_risk_alpha": float(exp_args.low_risk_alpha),
        "high_risk_alpha": float(exp_args.high_risk_alpha),
        "low_coverage_max": float(exp_args.low_coverage_max),
        "high_coverage_max": float(exp_args.high_coverage_max),
        "train_uncertainty_error_auroc": None,
        "high_threshold_selection": None,
        "low_threshold_selection": None,
        "manual_shared_threshold": safe_float(exp_args.threshold),
        "manual_high_threshold": safe_float(exp_args.high_threshold),
        "manual_low_threshold": safe_float(exp_args.low_threshold),
        "selected_high_threshold": safe_float(selected_high_threshold),
        "selected_low_threshold": safe_float(selected_low_threshold),
    }


def main():
    common_args, remaining = parse_eval_args_common(
        "Train-selected Wilson set-risk uncertainty refinement evaluation"
    )
    set_eval_seed(common_args.seed)
    exp_args, config_remaining = parse_exp_args(remaining)
    for name in ["wilson_confidence", "low_risk_alpha", "high_risk_alpha", "low_coverage_max", "high_coverage_max"]:
        validate_probability_arg(name.replace("_", "-"), getattr(exp_args, name))

    configs = build_configs_from_remaining_argv(config_remaining)
    model, datamodule, device = build_model_and_datamodule(
        configs,
        common_args.ckpt,
        common_args.split,
    )

    needs_high_threshold = exp_args.uncertainty_intervention_mode in ("high_to_one", "both")
    needs_low_threshold = exp_args.uncertainty_intervention_mode in ("low_to_zero", "both")
    manual_high_threshold = exp_args.high_threshold if exp_args.high_threshold is not None else exp_args.threshold
    manual_low_threshold = exp_args.low_threshold if exp_args.low_threshold is not None else exp_args.threshold
    needs_train_selection = (
        (needs_high_threshold and manual_high_threshold is None)
        or (needs_low_threshold and manual_low_threshold is None)
    )

    train_selection = None
    if needs_train_selection:
        threshold_source_configs = None
        if exp_args.threshold_configs is not None:
            threshold_source_configs = build_configs_from_remaining_argv(
                ["--configs", exp_args.threshold_configs]
            )
            threshold_datamodule = get_datamodules(threshold_source_configs)
            threshold_datamodule.setup(stage="fit")
            threshold_loader = threshold_datamodule.train_dataloader()
        else:
            datamodule.setup(stage="fit")
            threshold_loader = datamodule.train_dataloader()

        train_uncertainty, train_error = collect_train_uncertainty_error(
            model,
            threshold_loader,
            device,
            common_args.num_batches,
        )
        train_selection = select_thresholds_from_train(
            train_uncertainty,
            train_error,
            exp_args.uncertainty_intervention_mode,
            exp_args,
        )
        train_selection["threshold_source_configs"] = exp_args.threshold_configs
        train_selection["threshold_source_dataset"] = None if threshold_source_configs is None else str(threshold_source_configs.data.dataset)
        train_selection["threshold_source_data_dir"] = None if threshold_source_configs is None else str(threshold_source_configs.data.data_dir)

    high_selection = None if train_selection is None else train_selection.get("high_threshold_selection")
    low_selection = None if train_selection is None else train_selection.get("low_threshold_selection")
    selected_high_threshold = None
    selected_low_threshold = None
    if needs_high_threshold:
        if manual_high_threshold is not None:
            selected_high_threshold = float(manual_high_threshold)
        elif high_selection is not None:
            selected_high_threshold = float(high_selection["selected_high_threshold"])
    if needs_low_threshold:
        if manual_low_threshold is not None:
            selected_low_threshold = float(manual_low_threshold)
        elif low_selection is not None:
            selected_low_threshold = float(low_selection["selected_low_threshold"])

    if exp_args.uncertainty_intervention_mode == "both" and selected_low_threshold is not None and selected_high_threshold is not None:
        if float(selected_low_threshold) >= float(selected_high_threshold):
            raise ValueError("both requires selected_low_threshold < selected_high_threshold")

    if not needs_train_selection:
        threshold_selection = build_manual_threshold_selection(exp_args, selected_high_threshold, selected_low_threshold)
    else:
        threshold_selection = train_selection
        threshold_selection["manual_shared_threshold"] = safe_float(exp_args.threshold)
        threshold_selection["manual_high_threshold"] = safe_float(exp_args.high_threshold)
        threshold_selection["manual_low_threshold"] = safe_float(exp_args.low_threshold)
        threshold_selection["selected_high_threshold"] = safe_float(selected_high_threshold)
        threshold_selection["selected_low_threshold"] = safe_float(selected_low_threshold)
        if exp_args.threshold is not None or exp_args.high_threshold is not None or exp_args.low_threshold is not None:
            threshold_selection["mode"] = "train_selected_with_manual_overrides"

    eval_loader = get_eval_dataloader(datamodule, common_args.split)
    data = collect_eval_outputs(
        model,
        eval_loader,
        device,
        selected_high_threshold,
        selected_low_threshold,
        exp_args.uncertainty_intervention_mode,
        exp_args.high_clamp_value,
        exp_args.low_clamp_value,
        common_args.num_batches,
    )

    high_selection = threshold_selection.get("high_threshold_selection") or {}
    low_selection = threshold_selection.get("low_threshold_selection") or {}
    selected_threshold = get_primary_threshold(
        exp_args.uncertainty_intervention_mode,
        selected_high_threshold,
        selected_low_threshold,
    )
    summary = {
        "selected_threshold": safe_float(selected_threshold),
        "selected_high_threshold": safe_float(selected_high_threshold),
        "selected_low_threshold": safe_float(selected_low_threshold),
        "train_uncertainty_error_auroc": safe_float(threshold_selection.get("train_uncertainty_error_auroc")),
        "wilson_confidence": float(exp_args.wilson_confidence),
        "low_risk_alpha": float(exp_args.low_risk_alpha),
        "high_risk_alpha": float(exp_args.high_risk_alpha),
        "low_coverage_max": float(exp_args.low_coverage_max),
        "high_coverage_max": float(exp_args.high_coverage_max),
        "selected_tpr": safe_float(high_selection.get("selected_high_tpr")),
        "selected_fpr": safe_float(high_selection.get("selected_high_fpr")),
        "selected_specificity": safe_float(high_selection.get("selected_high_specificity")),
        "selected_high_coverage": safe_float(high_selection.get("selected_high_coverage")),
        "selected_high_ppv": safe_float(high_selection.get("selected_high_ppv")),
        "selected_high_bad_rate": safe_float(high_selection.get("selected_high_bad_rate")),
        "selected_high_risk_upper_bound": safe_float(high_selection.get("selected_high_risk_upper_bound")),
        "selected_low_npv": safe_float(low_selection.get("selected_low_npv")),
        "selected_low_wrong_rate": safe_float(low_selection.get("selected_low_wrong_rate")),
        "selected_low_bad_rate": safe_float(low_selection.get("selected_low_bad_rate")),
        "selected_low_risk_upper_bound": safe_float(low_selection.get("selected_low_risk_upper_bound")),
        "selected_low_coverage": safe_float(low_selection.get("selected_low_coverage")),
        "uncertainty_intervention_mode": exp_args.uncertainty_intervention_mode,
        "high_clamp_value": float(exp_args.high_clamp_value),
        "low_clamp_value": float(exp_args.low_clamp_value),
    }
    add_state_metrics(
        summary,
        model,
        {
            "c_raw": data["c_raw"],
            "c_raw_refined": data["c_raw_refined"],
            "c_raw_threshold_refined": data["c_raw_threshold_refined"],
        },
        data["y"],
        data["c"],
    )
    add_uncertainty_diagnostics(summary, data)

    result = {
        "experiment": "uncertainty_threshold_refine",
        "threshold_rule": "wilson_set_risk",
        "config": {"common": vars(common_args), "exp": vars(exp_args)},
        "threshold_selection": threshold_selection,
        "summary": summary,
        "naming": {
            "selected_threshold": "primary threshold for single-sided modes; empty for both because high and low thresholds may differ",
            "selected_high_threshold": "tau_high used to define high_uncertainty_mask = u_raw > tau_high",
            "selected_low_threshold": "tau_low used to define low_uncertainty_mask = u_raw <= tau_low",
            "train_uncertainty_error_auroc": "AUROC on train concept positions for u_raw predicting raw concept error",
            "wilson_confidence": "confidence level used in Wilson upper confidence bounds",
            "low_risk_alpha": "upper-bound target for selected-low bad rate P(raw-wrong | u_raw <= tau_low)",
            "high_risk_alpha": "upper-bound target for selected-high bad rate P(raw-correct | u_raw > tau_high)",
            "low_coverage_max": "maximum train coverage allowed for selected-low set",
            "high_coverage_max": "maximum train coverage allowed for selected-high set",
            "selected_low_bad_rate": "observed train bad-event rate in selected-low set; bad event is raw-wrong",
            "selected_low_risk_upper_bound": "Wilson upper bound on selected-low bad-event rate",
            "selected_high_bad_rate": "observed train bad-event rate in selected-high set; bad event is raw-correct",
            "selected_high_risk_upper_bound": "Wilson upper bound on selected-high bad-event rate",
            "selected_low_npv": "train P(raw-correct | u_raw <= tau_low)",
            "selected_high_ppv": "train P(raw-wrong | u_raw > tau_high)",
            "uncertainty_intervention_mode": "how u_raw is modified before thresholded relation refinement: high_to_one, low_to_zero, or both",
            "high_clamp_value": "uncertainty value assigned to u_raw > tau_high when mode includes high_to_one",
            "low_clamp_value": "uncertainty value assigned to u_raw <= tau_low when mode includes low_to_zero",
            "c_raw_refined": "relation refinement with natural u_raw",
            "c_raw_threshold_refined": "relation refinement with u_raw modified according to uncertainty_intervention_mode",
            "y_*_h1": "task prediction through task_head_raw",
            "y_*_h2": "task prediction through task_head_refined",
            "high_uncertainty_*": "diagnostics on the selected high uncertainty set u_raw > tau_high",
            "low_uncertainty_*": "diagnostics on the selected low uncertainty set u_raw <= tau_low",
            "intervened_*": "diagnostics on positions whose uncertainty was actually changed",
        },
    }

    save_threshold_table_tsv(summary, get_ordered_table_keys(), common_args.save_path)
    save_json(result, common_args.save_path)


if __name__ == "__main__":
    main()
