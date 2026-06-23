#!/usr/bin/env python
import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import torch
from sklearn import metrics as sk_metrics

ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = ROOT / "eval_experiments"
for path in (ROOT, EVAL_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from data import get_datamodules  # noqa: E402
from eval_common import (  # noqa: E402
    build_configs_from_remaining_argv,
    build_model_and_datamodule,
    extract_raw_concepts,
    get_eval_dataloader,
    predict_y_h1,
    predict_y_h2,
    refine_concepts_from_prob,
    set_eval_seed,
    unpack_batch,
)
from metrics import compute_concept_metric, compute_task_metric  # noqa: E402


SUMMARY_KEYS = [
    "c_raw_acc", "c_natural_refined_acc", "c_high_u_refined_acc", "c_selective_refined_acc",
    "c_raw_f1", "c_natural_refined_f1", "c_high_u_refined_f1", "c_selective_refined_f1",
    "y_raw_h1_acc", "y_natural_refined_h2_acc", "y_high_u_refined_h2_acc", "y_selective_refined_h2_acc",
    "natural_wrong_to_correct_rate", "natural_correct_to_wrong_rate", "natural_net_correct_gain_count",
    "high_u_wrong_to_correct_rate", "high_u_correct_to_wrong_rate", "high_u_net_correct_gain_count",
    "selective_wrong_to_correct_rate", "selective_correct_to_wrong_rate", "selective_net_correct_gain_count",
    "high_u_move_toward_gt_rate", "high_u_move_away_from_gt_rate",
    "high_u_raw_correct_move_away_from_gt_rate", "high_u_raw_wrong_move_toward_gt_rate",
    "selected_high_threshold", "selected_low_threshold", "high_u_coverage", "low_u_coverage",
    "high_u_raw_error_rate", "low_u_raw_error_rate", "intervention_coverage", "train_uncertainty_error_auroc",
    "natural_receiver_gate_mean", "natural_anchor_gate_mean",
    "natural_evidence_mass_mean", "natural_mass_gate_mean", "natural_receiver_violation_mean",
    "natural_positive_direction_gate_mean", "natural_negative_direction_gate_mean",
    "natural_delta_total_abs",
    "high_u_receiver_gate_mean", "high_u_anchor_gate_mean",
    "high_u_evidence_mass_mean", "high_u_mass_gate_mean", "high_u_receiver_violation_mean",
    "high_u_positive_direction_gate_mean", "high_u_negative_direction_gate_mean",
    "high_u_delta_total_abs",
    "relation_scale_co_mean", "relation_scale_co_min", "relation_scale_co_max",
    "relation_scale_exc_mean", "relation_scale_exc_min", "relation_scale_exc_max",
]

MECHANISM_KEYS = [
    "receiver_gate_mean", "anchor_gate_mean", "source_gate_mean",
    "positive_evidence_mean", "negative_evidence_mean", "evidence_mass_mean", "mass_gate_mean",
    "relation_pred_mean", "receiver_violation_mean", "source_violation_mean",
    "positive_direction_evidence_mean", "negative_direction_evidence_mean",
    "positive_direction_gate_mean", "negative_direction_gate_mean",
    "delta_total", "delta_co", "delta_imp", "delta_exc",
    "positive_direction_gate", "negative_direction_gate",
    "delta_total_abs", "delta_co_abs", "delta_imp_abs", "delta_exc_abs",
    "reliable_incoming_violation_mean", "neighbor_support_mean", "initial_disagreement_score_mean",
    "initial_effective_disagreement_score_mean",
    "relation_scale_co_mean", "relation_scale_imp_mean", "relation_scale_exc_mean",
    "relation_scale_co_min", "relation_scale_imp_min", "relation_scale_exc_min",
    "relation_scale_co_max", "relation_scale_imp_max", "relation_scale_exc_max",
]

EXAMPLE_KEYS = [
    "group", "sample_index", "concept_index", "concept_name", "y", "c_gt", "u_raw",
    "c_raw", "c_natural_refined", "c_high_u_refined", "natural_delta", "high_u_delta",
    "natural_relation_delta_total", "natural_relation_delta_co", "natural_relation_delta_imp", "natural_relation_delta_exc",
    "high_relation_delta_total", "high_relation_delta_co", "high_relation_delta_imp", "high_relation_delta_exc",
    "high_positive_direction_gate", "high_negative_direction_gate",
    "raw_correct", "natural_correct", "high_u_correct", "high_u", "move_toward_gt", "move_away_from_gt",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Unified ReCBM post-training evaluation.")
    parser.add_argument("--configs", type=str, required=True)
    parser.add_argument("--threshold-configs", type=str, default=None)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["test", "val", "validation"])
    parser.add_argument("--num-batches", type=int, default=-1)
    parser.add_argument("--high-threshold", type=float, default=None)
    parser.add_argument("--low-threshold", type=float, default=None)
    parser.add_argument("--wilson-confidence", type=float, default=0.95)
    parser.add_argument("--high-risk-alpha", type=float, default=0.80)
    parser.add_argument("--low-risk-alpha", type=float, default=0.01)
    parser.add_argument("--high-coverage-max", type=float, default=0.20)
    parser.add_argument("--low-coverage-max", type=float, default=0.50)
    parser.add_argument(
        "--uncertainty-intervention-mode",
        type=str,
        default="high_to_one",
        choices=["high_to_one", "low_to_zero", "both"],
    )
    parser.add_argument("--high-clamp-value", type=float, default=1.0)
    parser.add_argument("--low-clamp-value", type=float, default=0.0)
    parser.add_argument("--save-examples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args, remaining = parser.parse_known_args()
    if len(remaining) % 2 != 0:
        raise ValueError(f"Config overrides must be key-value pairs, got: {remaining}")
    return args, remaining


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


def fmt(value):
    if value is None:
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(f) or math.isinf(f):
        return ""
    return f"{f:.6f}"


def write_single_tsv(path, row, ordered_keys):
    keys = list(ordered_keys) + [k for k in row.keys() if k not in ordered_keys]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("metric\tvalue\n")
        for key in keys:
            f.write(f"{key}\t{fmt(row.get(key))}\n")
    print(f"[saved] {path}")


def write_rows_tsv(path, rows, preferred_keys=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    preferred_keys = preferred_keys or []
    keys = []
    for k in preferred_keys:
        if k not in keys:
            keys.append(k)
    for row in rows:
        for k in row.keys():
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: fmt(row.get(k)) for k in keys})
    print(f"[saved] {path}")


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print(f"[saved] {path}")


def validate_probability(name, value):
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"--{name} must be in [0, 1], got {value}")
    return value


def wilson_upper_bound_array(k, n, confidence):
    confidence = validate_probability("wilson-confidence", confidence)
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    k = np.asarray(k, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    out = np.full_like(n, np.nan, dtype=np.float64)
    valid = n > 0
    phat = np.zeros_like(n, dtype=np.float64)
    phat[valid] = k[valid] / n[valid]
    denom = 1.0 + z * z / n[valid]
    center = phat[valid] + z * z / (2.0 * n[valid])
    margin = z * np.sqrt(phat[valid] * (1.0 - phat[valid]) / n[valid] + z * z / (4.0 * n[valid] * n[valid]))
    out[valid] = (center + margin) / denom
    return out


@torch.no_grad()
def collect_train_uncertainty_error(model, train_loader, device, num_batches):
    all_u, all_error = [], []
    for batch_idx, batch in enumerate(train_loader):
        if num_batches > 0 and batch_idx >= num_batches:
            break
        x, _, c, concept_mask = unpack_batch(batch)
        x = x.to(device)
        c = c.to(device).float()
        concept_mask = concept_mask.to(device).bool()
        _, _, c_raw, u_raw = extract_raw_concepts(model, x)
        error = (c_raw >= 0.5) != (c >= 0.5)
        all_u.append(u_raw[concept_mask].detach().cpu().reshape(-1))
        all_error.append(error[concept_mask].detach().cpu().reshape(-1).long())
    if not all_u:
        raise RuntimeError("No training batches collected for threshold selection.")
    return torch.cat(all_u).numpy(), torch.cat(all_error).numpy()


def train_auroc(uncertainty, concept_error):
    positives = int(concept_error.sum())
    negatives = int((1 - concept_error).sum())
    if positives == 0 or negatives == 0:
        return None
    return float(sk_metrics.roc_auc_score(concept_error, uncertainty))


def select_high_threshold(uncertainty, concept_error, args):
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
    bad_counts = [float(total_correct)]
    for end in candidate_ends:
        selected_count = total - int(end + 1)
        selected_wrong = total_wrong - int(cumulative_wrong[end])
        thresholds.append(float(sorted_scores[end]))
        counts.append(float(selected_count))
        wrong_counts.append(float(selected_wrong))
        bad_counts.append(float(selected_count - selected_wrong))
    thresholds = np.asarray(thresholds, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    wrong_counts = np.asarray(wrong_counts, dtype=np.float64)
    bad_counts = np.asarray(bad_counts, dtype=np.float64)
    coverage = counts / float(total)
    bad_rate = np.full_like(counts, np.nan, dtype=np.float64)
    valid = counts > 0
    bad_rate[valid] = bad_counts[valid] / counts[valid]
    risk_upper = wilson_upper_bound_array(bad_counts, counts, args.wilson_confidence)
    tpr = wrong_counts / float(total_wrong) if total_wrong > 0 else np.full_like(counts, np.nan)
    fpr = bad_counts / float(total_correct) if total_correct > 0 else np.full_like(counts, np.nan)
    indices = np.nonzero((counts > 0) & (coverage <= args.high_coverage_max) & (risk_upper <= args.high_risk_alpha) & np.isfinite(risk_upper))[0]
    auroc = train_auroc(uncertainty, concept_error)
    if len(indices) == 0:
        threshold = float(np.nextafter(float(np.max(uncertainty)), np.inf))
        return {
            "selected_high_threshold": threshold,
            "selected_high_coverage": 0.0,
            "selected_high_bad_rate": None,
            "selected_high_risk_upper_bound": None,
            "selected_high_tpr": 0.0,
            "selected_high_fpr": 0.0,
            "selected_high_specificity": 1.0,
            "train_uncertainty_error_auroc": auroc,
            "fallback": "no_threshold_satisfied_wilson_high_risk_use_empty_set",
        }
    max_coverage = coverage[indices].max()
    best = indices[coverage[indices] == max_coverage]
    idx = int(best[np.argmin(risk_upper[best])])
    return {
        "selected_high_threshold": float(thresholds[idx]),
        "selected_high_coverage": float(coverage[idx]),
        "selected_high_bad_rate": safe_float(bad_rate[idx]),
        "selected_high_risk_upper_bound": safe_float(risk_upper[idx]),
        "selected_high_tpr": safe_float(tpr[idx]),
        "selected_high_fpr": safe_float(fpr[idx]),
        "selected_high_specificity": None if safe_float(fpr[idx]) is None else float(1.0 - fpr[idx]),
        "train_uncertainty_error_auroc": auroc,
        "fallback": None,
    }



def select_low_threshold(uncertainty, concept_error, args):
    order = np.argsort(uncertainty, kind="mergesort")
    sorted_scores = uncertainty[order]
    sorted_error = concept_error[order].astype(np.int64)
    cumulative_wrong = np.cumsum(sorted_error)
    candidate_ends = np.nonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])[0]
    total = len(uncertainty)
    total_wrong = int(concept_error.sum())
    total_correct = total - total_wrong
    thresholds = [float(np.nextafter(float(np.min(uncertainty)), -np.inf))]
    counts = [0.0]
    wrong_counts = [0.0]
    bad_counts = [0.0]
    for end in candidate_ends:
        selected_count = int(end + 1)
        selected_wrong = int(cumulative_wrong[end])
        thresholds.append(float(sorted_scores[end]))
        counts.append(float(selected_count))
        wrong_counts.append(float(selected_wrong))
        bad_counts.append(float(selected_wrong))
    thresholds = np.asarray(thresholds, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    wrong_counts = np.asarray(wrong_counts, dtype=np.float64)
    bad_counts = np.asarray(bad_counts, dtype=np.float64)
    coverage = counts / float(total)
    bad_rate = np.full_like(counts, np.nan, dtype=np.float64)
    valid = counts > 0
    bad_rate[valid] = bad_counts[valid] / counts[valid]
    risk_upper = wilson_upper_bound_array(bad_counts, counts, args.wilson_confidence)
    tnr = (counts - wrong_counts) / float(total_correct) if total_correct > 0 else np.full_like(counts, np.nan)
    fnr = wrong_counts / float(total_wrong) if total_wrong > 0 else np.full_like(counts, np.nan)
    indices = np.nonzero((counts > 0) & (coverage <= args.low_coverage_max) & (risk_upper <= args.low_risk_alpha) & np.isfinite(risk_upper))[0]
    auroc = train_auroc(uncertainty, concept_error)
    if len(indices) == 0:
        threshold = float(np.nextafter(float(np.min(uncertainty)), -np.inf))
        return {
            "selected_low_threshold": threshold,
            "selected_low_coverage": 0.0,
            "selected_low_bad_rate": None,
            "selected_low_risk_upper_bound": None,
            "selected_low_tnr": 0.0,
            "selected_low_fnr": 0.0,
            "selected_low_npv": None,
            "train_uncertainty_error_auroc": auroc,
            "low_fallback": "no_threshold_satisfied_wilson_low_risk_use_empty_set",
        }
    max_coverage = coverage[indices].max()
    best = indices[coverage[indices] == max_coverage]
    idx = int(best[np.argmin(risk_upper[best])])
    bad = safe_float(bad_rate[idx])
    return {
        "selected_low_threshold": float(thresholds[idx]),
        "selected_low_coverage": float(coverage[idx]),
        "selected_low_bad_rate": bad,
        "selected_low_risk_upper_bound": safe_float(risk_upper[idx]),
        "selected_low_tnr": safe_float(tnr[idx]),
        "selected_low_fnr": safe_float(fnr[idx]),
        "selected_low_npv": None if bad is None else float(1.0 - bad),
        "train_uncertainty_error_auroc": auroc,
        "low_fallback": None,
    }


def needs_high_threshold(args):
    return args.uncertainty_intervention_mode in ("high_to_one", "both")


def needs_low_threshold(args):
    return args.uncertainty_intervention_mode in ("low_to_zero", "both")


def build_intervention_mask(high_mask, low_mask, mode):
    if mode == "high_to_one":
        return high_mask
    if mode == "low_to_zero":
        return low_mask
    if mode == "both":
        return high_mask | low_mask
    raise ValueError(f"Unknown uncertainty intervention mode: {mode}")


def get_concept_names(datamodule, n_concepts):
    names = getattr(datamodule, "concept_list", None) or getattr(datamodule, "concept_names", None)
    if names is None:
        return [f"concept_{i}" for i in range(n_concepts)]
    return list(names)


def mean_scalar(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        return safe_float(value.detach().float().mean().cpu().item())
    return safe_float(value)


def metric_dict(prefix, c_prob, c_true, y_prob, y_true):
    c_acc, c_f1 = compute_concept_metric(c_prob, c_true)
    y_acc, y_f1 = compute_task_metric(y_prob, y_true)
    return {
        f"c_{prefix}_acc": safe_float(c_acc),
        f"c_{prefix}_f1": safe_float(c_f1),
        f"y_{prefix}_acc": safe_float(y_acc),
        f"y_{prefix}_f1": safe_float(y_f1),
    }


def rate(mask, denom_mask):
    denom = denom_mask.float().sum()
    if denom <= 0:
        return None
    return safe_float((mask.float() * denom_mask.float()).sum().item() / denom.item())


def count(mask):
    return safe_float(mask.float().sum().item())


def transition_summary(prefix, select_mask, raw_correct, refined_correct, raw_p, refined_p, c_true):
    raw_wrong = ~raw_correct
    refined_wrong = ~refined_correct
    wrong_to_correct = select_mask & raw_wrong & refined_correct
    correct_to_wrong = select_mask & raw_correct & refined_wrong
    raw_correct_mask = select_mask & raw_correct
    raw_wrong_mask = select_mask & raw_wrong
    l1_raw = (raw_p - c_true).abs()
    l1_refined = (refined_p - c_true).abs()
    move_toward = select_mask & (l1_refined < l1_raw)
    move_away = select_mask & (l1_refined > l1_raw)
    return {
        f"{prefix}_count": count(select_mask),
        f"{prefix}_coverage": safe_float(select_mask.float().mean().item()),
        f"{prefix}_raw_error_rate": rate(raw_wrong, select_mask),
        f"{prefix}_raw_wrong_count": count(select_mask & raw_wrong),
        f"{prefix}_raw_correct_count": count(select_mask & raw_correct),
        f"{prefix}_wrong_to_correct_count": count(wrong_to_correct),
        f"{prefix}_correct_to_wrong_count": count(correct_to_wrong),
        f"{prefix}_net_correct_gain_count": count(wrong_to_correct) - count(correct_to_wrong),
        f"{prefix}_wrong_to_correct_rate": rate(wrong_to_correct, raw_wrong_mask),
        f"{prefix}_correct_to_wrong_rate": rate(correct_to_wrong, raw_correct_mask),
        f"{prefix}_move_toward_gt_count": count(move_toward),
        f"{prefix}_move_away_from_gt_count": count(move_away),
        f"{prefix}_move_toward_gt_rate": rate(move_toward, select_mask),
        f"{prefix}_move_away_from_gt_rate": rate(move_away, select_mask),
        f"{prefix}_raw_correct_move_away_from_gt_rate": rate(move_away, raw_correct_mask),
        f"{prefix}_raw_correct_move_toward_gt_rate": rate(move_toward, raw_correct_mask),
        f"{prefix}_raw_wrong_move_away_from_gt_rate": rate(move_away, raw_wrong_mask),
        f"{prefix}_raw_wrong_move_toward_gt_rate": rate(move_toward, raw_wrong_mask),
    }


def add_group(name, select_mask, raw_correct, refined_correct, raw_p, refined_p, c_true, relation_out=None):
    row = {"group": name}
    prefixed = transition_summary("group", select_mask, raw_correct, refined_correct, raw_p, refined_p, c_true)
    row.update({k[len("group_"):]: v for k, v in prefixed.items()})
    if relation_out is not None:
        for key in MECHANISM_KEYS:
            if key in relation_out:
                v = relation_out[key]
                if torch.is_tensor(v) and v.shape == raw_p.shape:
                    row[key] = safe_float(v[select_mask].float().mean().item()) if select_mask.any() else None
                else:
                    row[key] = mean_scalar(v)
    return row


@torch.no_grad()
def collect_outputs(
    model,
    loader,
    device,
    high_threshold,
    low_threshold,
    high_clamp_value,
    low_clamp_value,
    intervention_mode,
    num_batches,
):
    data = {k: [] for k in [
        "y", "c", "c_raw", "u_raw", "c_natural", "c_high", "y_raw_h1", "y_natural_h2", "y_high_h2"
    ]}
    natural_rel = []
    high_rel = []
    sample_offsets = []
    offset = 0
    for batch_idx, batch in enumerate(loader):
        if num_batches > 0 and batch_idx >= num_batches:
            break
        x, y, c, _ = unpack_batch(batch)
        x = x.to(device)
        y = y.to(device)
        c = c.to(device).float()
        _, _, c_raw, u_raw = extract_raw_concepts(model, x)
        c_natural, rel_nat = refine_concepts_from_prob(model, c_raw, u_raw)
        high_mask = torch.zeros_like(u_raw, dtype=torch.bool) if high_threshold is None else u_raw > float(high_threshold)
        low_mask = torch.zeros_like(u_raw, dtype=torch.bool) if low_threshold is None else u_raw <= float(low_threshold)
        u_high = u_raw.clone()
        if intervention_mode in ("high_to_one", "both"):
            u_high[high_mask] = float(high_clamp_value)
        if intervention_mode in ("low_to_zero", "both"):
            u_high[low_mask] = float(low_clamp_value)
        u_high = u_high.clamp(0.0, 1.0)
        c_high, rel_high = refine_concepts_from_prob(model, c_raw, u_high)
        data["y"].append(y.detach().cpu())
        data["c"].append(c.detach().cpu())
        data["c_raw"].append(c_raw.detach().cpu())
        data["u_raw"].append(u_raw.detach().cpu())
        data["c_natural"].append(c_natural.detach().cpu())
        data["c_high"].append(c_high.detach().cpu())
        data["y_raw_h1"].append(torch.softmax(predict_y_h1(model, c_raw), dim=-1).detach().cpu())
        data["y_natural_h2"].append(torch.softmax(predict_y_h2(model, c_natural), dim=-1).detach().cpu())
        data["y_high_h2"].append(torch.softmax(predict_y_h2(model, c_high), dim=-1).detach().cpu())
        natural_rel.append({k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in rel_nat.items()})
        high_rel.append({k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in rel_high.items()})
        sample_offsets.extend(range(offset, offset + x.shape[0]))
        offset += x.shape[0]
    if not data["y"]:
        raise RuntimeError("No eval batches collected.")
    out = {k: torch.cat(v, dim=0) for k, v in data.items()}
    return out, natural_rel, high_rel, sample_offsets


def merge_relation_stats(rel_list):
    merged = {}
    for key in MECHANISM_KEYS:
        vals = [r[key] for r in rel_list if key in r]
        if not vals:
            continue
        if torch.is_tensor(vals[0]) and vals[0].dim() > 0:
            merged[key] = torch.cat(vals, dim=0)
        else:
            nums = [mean_scalar(v) for v in vals]
            nums = [v for v in nums if v is not None]
            merged[key] = None if not nums else float(np.mean(nums))
    return merged


def build_concept_rows(concept_names, c_true, c_raw, u_raw, c_natural, c_high, c_selective, high_mask, low_mask, intervention_mask):
    rows = []
    gt = c_true >= 0.5
    raw_pred = c_raw >= 0.5
    natural_pred = c_natural >= 0.5
    high_pred = c_high >= 0.5
    selective_pred = c_selective >= 0.5
    for j in range(c_true.shape[1]):
        raw_correct = raw_pred[:, j] == gt[:, j]
        natural_correct = natural_pred[:, j] == gt[:, j]
        high_correct = high_pred[:, j] == gt[:, j]
        selective_correct = selective_pred[:, j] == gt[:, j]
        high_j = high_mask[:, j]
        low_j = low_mask[:, j]
        intervention_j = intervention_mask[:, j]
        row = {
            "concept_index": j,
            "concept_name": concept_names[j] if j < len(concept_names) else f"concept_{j}",
            "gt_prevalence": safe_float(gt[:, j].float().mean().item()),
            "raw_acc": safe_float(raw_correct.float().mean().item()),
            "natural_refined_acc": safe_float(natural_correct.float().mean().item()),
            "high_u_refined_acc": safe_float(high_correct.float().mean().item()),
            "selective_refined_acc": safe_float(selective_correct.float().mean().item()),
            "natural_wrong_to_correct_count": count((~raw_correct) & natural_correct),
            "natural_correct_to_wrong_count": count(raw_correct & (~natural_correct)),
            "selective_wrong_to_correct_count": count((~raw_correct) & selective_correct),
            "selective_correct_to_wrong_count": count(raw_correct & (~selective_correct)),
            "high_u_count": count(high_j),
            "low_u_count": count(low_j),
            "intervention_count": count(intervention_j),
            "high_u_wrong_to_correct_count": count(high_j & (~raw_correct) & high_correct),
            "high_u_correct_to_wrong_count": count(high_j & raw_correct & (~high_correct)),
            "mean_u_raw": safe_float(u_raw[:, j].float().mean().item()),
        }
        row["natural_net_correct_gain_count"] = row["natural_wrong_to_correct_count"] - row["natural_correct_to_wrong_count"]
        row["selective_net_correct_gain_count"] = row["selective_wrong_to_correct_count"] - row["selective_correct_to_wrong_count"]
        row["high_u_net_correct_gain_count"] = row["high_u_wrong_to_correct_count"] - row["high_u_correct_to_wrong_count"]
        rows.append(row)
    return rows


def relation_value(relation_out, key, bi, ci):
    if relation_out is None or key not in relation_out:
        return None
    value = relation_out[key]
    if torch.is_tensor(value) and value.dim() == 2:
        return safe_float(value[bi, ci].item())
    return None


def build_examples(
    concept_names,
    y,
    c_true,
    c_raw,
    u_raw,
    c_natural,
    c_high,
    high_mask,
    limit,
    natural_rel=None,
    high_rel=None,
):
    if limit <= 0:
        return []
    gt = c_true >= 0.5
    raw_pred = c_raw >= 0.5
    nat_pred = c_natural >= 0.5
    high_pred = c_high >= 0.5
    raw_correct = raw_pred == gt
    nat_correct = nat_pred == gt
    high_correct = high_pred == gt
    groups = {
        "high_u_correct_to_wrong": high_mask & raw_correct & (~high_correct),
        "high_u_wrong_to_correct": high_mask & (~raw_correct) & high_correct,
        "high_u_move_away": high_mask & ((c_high - c_true).abs() > (c_raw - c_true).abs()),
        "natural_correct_to_wrong": raw_correct & (~nat_correct),
        "natural_wrong_to_correct": (~raw_correct) & nat_correct,
    }
    rows = []
    for group, mask in groups.items():
        idx = mask.nonzero(as_tuple=False)
        scored = []
        for bi, ci in idx:
            bi = int(bi.item())
            ci = int(ci.item())
            score = float((c_high[bi, ci] - c_raw[bi, ci]).abs().item())
            scored.append((score, bi, ci))
        for _, bi, ci in sorted(scored, reverse=True)[:limit]:
            rows.append({
                "group": group,
                "sample_index": bi,
                "concept_index": ci,
                "concept_name": concept_names[ci] if ci < len(concept_names) else f"concept_{ci}",
                "y": int(y[bi].item()),
                "c_gt": safe_float(c_true[bi, ci].item()),
                "u_raw": safe_float(u_raw[bi, ci].item()),
                "c_raw": safe_float(c_raw[bi, ci].item()),
                "c_natural_refined": safe_float(c_natural[bi, ci].item()),
                "c_high_u_refined": safe_float(c_high[bi, ci].item()),
                "natural_delta": safe_float((c_natural[bi, ci] - c_raw[bi, ci]).item()),
                "high_u_delta": safe_float((c_high[bi, ci] - c_raw[bi, ci]).item()),
                "natural_relation_delta_total": relation_value(natural_rel, "delta_total", bi, ci),
                "natural_relation_delta_co": relation_value(natural_rel, "delta_co", bi, ci),
                "natural_relation_delta_imp": relation_value(natural_rel, "delta_imp", bi, ci),
                "natural_relation_delta_exc": relation_value(natural_rel, "delta_exc", bi, ci),
                "high_relation_delta_total": relation_value(high_rel, "delta_total", bi, ci),
                "high_relation_delta_co": relation_value(high_rel, "delta_co", bi, ci),
                "high_relation_delta_imp": relation_value(high_rel, "delta_imp", bi, ci),
                "high_relation_delta_exc": relation_value(high_rel, "delta_exc", bi, ci),
                "high_positive_direction_gate": relation_value(high_rel, "positive_direction_gate", bi, ci),
                "high_negative_direction_gate": relation_value(high_rel, "negative_direction_gate", bi, ci),
                "raw_correct": float(raw_correct[bi, ci].item()),
                "natural_correct": float(nat_correct[bi, ci].item()),
                "high_u_correct": float(high_correct[bi, ci].item()),
                "high_u": float(high_mask[bi, ci].item()),
                "move_toward_gt": float(((c_high[bi, ci] - c_true[bi, ci]).abs() < (c_raw[bi, ci] - c_true[bi, ci]).abs()).item()),
                "move_away_from_gt": float(((c_high[bi, ci] - c_true[bi, ci]).abs() > (c_raw[bi, ci] - c_true[bi, ci]).abs()).item()),
            })
    return rows


def main():
    args, remaining = parse_args()
    set_eval_seed(args.seed)
    for name in ["wilson_confidence", "high_risk_alpha", "low_risk_alpha", "high_coverage_max", "low_coverage_max", "high_clamp_value", "low_clamp_value"]:
        validate_probability(name.replace("_", "-"), getattr(args, name))
    configs = build_configs_from_remaining_argv(["--configs", args.configs] + remaining)
    model, datamodule, device = build_model_and_datamodule(configs, args.ckpt, args.split)

    selected_high_threshold = args.high_threshold if needs_high_threshold(args) else None
    selected_low_threshold = args.low_threshold if needs_low_threshold(args) else None
    threshold_selection = {
        "uncertainty_intervention_mode": args.uncertainty_intervention_mode,
        "high_clamp_value": float(args.high_clamp_value),
        "low_clamp_value": float(args.low_clamp_value),
        "high_risk_alpha": float(args.high_risk_alpha),
        "low_risk_alpha": float(args.low_risk_alpha),
        "high_coverage_max": float(args.high_coverage_max),
        "low_coverage_max": float(args.low_coverage_max),
    }
    needs_auto_high = needs_high_threshold(args) and selected_high_threshold is None
    needs_auto_low = needs_low_threshold(args) and selected_low_threshold is None
    if needs_auto_high or needs_auto_low:
        threshold_cfg = args.threshold_configs or args.configs
        threshold_configs = build_configs_from_remaining_argv(["--configs", threshold_cfg] + remaining)
        threshold_dm = get_datamodules(threshold_configs)
        threshold_dm.setup(stage="fit")
        train_u, train_error = collect_train_uncertainty_error(model, threshold_dm.train_dataloader(), device, args.num_batches)
        auroc = train_auroc(train_u, train_error)
        threshold_selection["train_uncertainty_error_auroc"] = safe_float(auroc)
        threshold_selection["threshold_source_configs"] = threshold_cfg
        if needs_auto_high:
            high_selection = select_high_threshold(train_u, train_error, args)
            selected_high_threshold = float(high_selection["selected_high_threshold"])
            threshold_selection.update(high_selection)
        if needs_auto_low:
            low_selection = select_low_threshold(train_u, train_error, args)
            selected_low_threshold = float(low_selection["selected_low_threshold"])
            threshold_selection.update(low_selection)
    else:
        threshold_selection["train_uncertainty_error_auroc"] = None
        threshold_selection["threshold_rule"] = "manual"
    threshold_selection["selected_high_threshold"] = safe_float(selected_high_threshold)
    threshold_selection["selected_low_threshold"] = safe_float(selected_low_threshold)

    loader = get_eval_dataloader(datamodule, args.split)
    data, natural_rel_list, high_rel_list, _ = collect_outputs(
        model,
        loader,
        device,
        selected_high_threshold,
        selected_low_threshold,
        args.high_clamp_value,
        args.low_clamp_value,
        args.uncertainty_intervention_mode,
        args.num_batches,
    )
    c_true = data["c"]
    c_raw = data["c_raw"]
    u_raw = data["u_raw"]
    c_natural = data["c_natural"]
    c_high = data["c_high"]
    high_mask = torch.zeros_like(u_raw, dtype=torch.bool) if selected_high_threshold is None else u_raw > float(selected_high_threshold)
    low_mask = torch.zeros_like(u_raw, dtype=torch.bool) if selected_low_threshold is None else u_raw <= float(selected_low_threshold)
    intervention_mask = build_intervention_mask(high_mask, low_mask, args.uncertainty_intervention_mode)
    c_selective = torch.where(intervention_mask, c_high, c_raw)
    y_selective_h2 = torch.softmax(predict_y_h2(model, c_selective), dim=-1).detach().cpu()
    all_mask = torch.ones_like(high_mask, dtype=torch.bool)
    raw_correct = (c_raw >= 0.5) == (c_true >= 0.5)
    natural_correct = (c_natural >= 0.5) == (c_true >= 0.5)
    high_correct = (c_high >= 0.5) == (c_true >= 0.5)
    selective_correct = (c_selective >= 0.5) == (c_true >= 0.5)
    natural_rel = merge_relation_stats(natural_rel_list)
    high_rel = merge_relation_stats(high_rel_list)

    summary = {}
    summary.update(metric_dict("raw", c_raw, c_true, data["y_raw_h1"], data["y"]))
    summary.update(metric_dict("natural_refined", c_natural, c_true, data["y_natural_h2"], data["y"]))
    summary.update(metric_dict("high_u_refined", c_high, c_true, data["y_high_h2"], data["y"]))
    summary.update(metric_dict("selective_refined", c_selective, c_true, y_selective_h2, data["y"]))
    summary["y_raw_h1_acc"] = summary.pop("y_raw_acc")
    summary["y_raw_h1_f1"] = summary.pop("y_raw_f1")
    summary["y_natural_refined_h2_acc"] = summary.pop("y_natural_refined_acc")
    summary["y_natural_refined_h2_f1"] = summary.pop("y_natural_refined_f1")
    summary["y_high_u_refined_h2_acc"] = summary.pop("y_high_u_refined_acc")
    summary["y_high_u_refined_h2_f1"] = summary.pop("y_high_u_refined_f1")
    summary["y_selective_refined_h2_acc"] = summary.pop("y_selective_refined_acc")
    summary["y_selective_refined_h2_f1"] = summary.pop("y_selective_refined_f1")
    summary.update(transition_summary("natural", all_mask, raw_correct, natural_correct, c_raw, c_natural, c_true))
    summary.update(transition_summary("high_u", high_mask, raw_correct, high_correct, c_raw, c_high, c_true))
    summary.update(transition_summary("low_u", low_mask, raw_correct, high_correct, c_raw, c_high, c_true))
    summary.update(transition_summary("intervention", intervention_mask, raw_correct, high_correct, c_raw, c_high, c_true))
    summary.update(transition_summary("selective", all_mask, raw_correct, selective_correct, c_raw, c_selective, c_true))
    summary["selected_high_threshold"] = safe_float(selected_high_threshold)
    summary["selected_low_threshold"] = safe_float(selected_low_threshold)
    summary["intervention_coverage"] = safe_float(intervention_mask.float().mean().item())
    summary["train_uncertainty_error_auroc"] = safe_float(threshold_selection.get("train_uncertainty_error_auroc"))
    for k, v in threshold_selection.items():
        if k.startswith("selected_high_") and k not in summary:
            summary[k] = safe_float(v)
        if k.startswith("selected_low_") and k not in summary:
            summary[k] = safe_float(v)
    for prefix, rel in [("natural", natural_rel), ("high_u", high_rel)]:
        for key, value in rel.items():
            if torch.is_tensor(value):
                summary[f"{prefix}_{key}"] = safe_float(value.float().mean().item())
            else:
                summary[f"{prefix}_{key}"] = safe_float(value)
    for key in ["relation_scale_co_mean", "relation_scale_co_min", "relation_scale_co_max", "relation_scale_exc_mean", "relation_scale_exc_min", "relation_scale_exc_max"]:
        summary[key] = summary.get(f"natural_{key}")

    groups = [
        add_group("natural_all", all_mask, raw_correct, natural_correct, c_raw, c_natural, c_true, natural_rel),
        add_group("high_u_all", high_mask, raw_correct, high_correct, c_raw, c_high, c_true, high_rel),
        add_group("selective_all", all_mask, raw_correct, selective_correct, c_raw, c_selective, c_true, high_rel),
        add_group("intervention_all", intervention_mask, raw_correct, high_correct, c_raw, c_high, c_true, high_rel),
        add_group("low_u_all", low_mask, raw_correct, high_correct, c_raw, c_high, c_true, high_rel),
        add_group("correct_high_u", high_mask & raw_correct, raw_correct, high_correct, c_raw, c_high, c_true, high_rel),
        add_group("wrong_high_u", high_mask & (~raw_correct), raw_correct, high_correct, c_raw, c_high, c_true, high_rel),
        add_group("correct_high_u_selective", high_mask & raw_correct, raw_correct, selective_correct, c_raw, c_selective, c_true, high_rel),
        add_group("wrong_high_u_selective", high_mask & (~raw_correct), raw_correct, selective_correct, c_raw, c_selective, c_true, high_rel),
        add_group("correct_selected_low_u", low_mask & raw_correct, raw_correct, high_correct, c_raw, c_high, c_true, high_rel),
        add_group("wrong_selected_low_u", low_mask & (~raw_correct), raw_correct, high_correct, c_raw, c_high, c_true, high_rel),
        add_group("correct_selected_low_u_selective", low_mask & raw_correct, raw_correct, selective_correct, c_raw, c_selective, c_true, high_rel),
        add_group("wrong_selected_low_u_selective", low_mask & (~raw_correct), raw_correct, selective_correct, c_raw, c_selective, c_true, high_rel),
        add_group("correct_low_u", (~high_mask) & raw_correct, raw_correct, high_correct, c_raw, c_high, c_true, high_rel),
        add_group("wrong_low_u", (~high_mask) & (~raw_correct), raw_correct, high_correct, c_raw, c_high, c_true, high_rel),
        add_group("correct_low_u_selective", (~high_mask) & raw_correct, raw_correct, selective_correct, c_raw, c_selective, c_true, high_rel),
        add_group("wrong_low_u_selective", (~high_mask) & (~raw_correct), raw_correct, selective_correct, c_raw, c_selective, c_true, high_rel),
    ]
    concept_names = get_concept_names(datamodule, c_true.shape[1])
    concepts = build_concept_rows(concept_names, c_true, c_raw, u_raw, c_natural, c_high, c_selective, high_mask, low_mask, intervention_mask)
    examples = build_examples(
        concept_names,
        data["y"],
        c_true,
        c_raw,
        u_raw,
        c_natural,
        c_high,
        high_mask,
        args.save_examples,
        natural_rel=natural_rel,
        high_rel=high_rel,
    )

    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)
    result = {
        "experiment": "unified_recbm_evaluation",
        "config": vars(args),
        "threshold_selection": threshold_selection,
        "summary": summary,
        "groups": groups,
        "concepts": concepts,
        "examples": examples,
    }
    save_json(result, os.path.join(save_dir, "summary.json"))
    write_single_tsv(os.path.join(save_dir, "summary.tsv"), summary, SUMMARY_KEYS)
    write_rows_tsv(os.path.join(save_dir, "groups.tsv"), groups, ["group"])
    write_rows_tsv(os.path.join(save_dir, "concepts.tsv"), concepts, ["concept_index", "concept_name"])
    if examples:
        write_rows_tsv(os.path.join(save_dir, "examples.tsv"), examples, EXAMPLE_KEYS)

    print("\n[key metrics]")
    for key in SUMMARY_KEYS[:24]:
        print(f"{key}={fmt(summary.get(key))}")


if __name__ == "__main__":
    main()
