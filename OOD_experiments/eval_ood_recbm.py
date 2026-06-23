#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as transforms

ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = ROOT / "eval_experiments"
TOOLS_ROOT = ROOT / "tools"
for path in (ROOT, EVAL_ROOT, TOOLS_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from corruptions import OODCorruption, iter_corruption_grid, parse_csv_list, parse_severities  # noqa: E402
from data import get_datamodules  # noqa: E402
from eval_common import (  # noqa: E402
    build_configs_from_remaining_argv,
    build_model_and_datamodule,
    get_eval_dataloader,
    predict_y_h2,
    refine_concepts_from_prob,
    set_eval_seed,
)
from evaluate_recbm import (  # noqa: E402
    build_intervention_mask,
    collect_outputs,
    collect_train_uncertainty_error,
    fmt,
    needs_high_threshold,
    needs_low_threshold,
    safe_float,
    select_high_threshold,
    select_low_threshold,
    transition_summary,
    train_auroc,
    validate_probability,
)
from metrics import compute_concept_metric, compute_task_metric  # noqa: E402


COMPACT_KEYS = [
    "corruption",
    "severity",
    "c_raw_acc",
    "c_selective_refined_acc",
    "delta_c_acc",
    "y_raw_h1_acc",
    "y_selective_refined_h2_acc",
    "delta_y_acc",
    "ood_uncertainty_error_auroc",
    "top_uncertainty_ratio",
    "high_u_coverage",
    "selected_ratio",
    "high_u_count",
    "high_u_raw_wrong_count",
    "high_u_raw_correct_count",
    "high_u_wrong_to_correct_count",
    "high_u_correct_to_wrong_count",
    "high_u_wrong_to_correct_rate",
    "high_u_correct_to_wrong_rate",
    "high_u_raw_error_rate",
    "selective_net_correct_gain_count",
]

GROUP_KEYS = [
    "corruption",
    "severity",
    "group",
    "is_relevant_group",
    "n_group_concepts",
    "group_c_raw_acc",
    "group_c_selective_refined_acc",
    "group_delta_c_acc",
    "group_c_raw_f1",
    "group_c_selective_refined_f1",
    "group_delta_c_f1",
    "group_ood_uncertainty_error_auroc",
    "group_high_u_count",
    "group_high_u_coverage",
    "group_high_u_raw_error_rate",
    "group_high_u_wrong_to_correct_count",
    "group_high_u_correct_to_wrong_count",
    "group_high_u_net_correct_gain_count",
]

GROUP_RULES = {
    "color": ["_color", "primary_color"],
    "pattern": ["_pattern"],
    "shape_size": ["shape", "size", "length"],
    "bill": ["bill_", "bill_shape", "bill_length", "bill_color"],
    "wing": ["wing_"],
    "tail": ["tail_"],
    "head_face": ["head_", "forehead", "nape", "crown", "throat", "eye_"],
    "body": ["breast", "belly", "back", "upperparts", "underparts"],
}

RELEVANT_GROUPS = {
    "brightness_down": {"color"},
    "contrast_down": {"color", "pattern"},
    "gaussian_blur": {"pattern", "shape_size"},
    "jpeg": {"pattern", "shape_size"},
    "center_occlusion": {"shape_size", "bill", "wing", "tail", "head_face", "body"},
}


def parse_args():
    parser = argparse.ArgumentParser(description="CUB112 OOD corruption evaluation for ReCBM.")
    parser.add_argument("--configs", type=str, required=True)
    parser.add_argument("--threshold-configs", type=str, default=None)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--save-dir", type=str, default="OOD_experiments/results")
    parser.add_argument("--split", type=str, default="test", choices=["test", "val", "validation"])
    parser.add_argument("--num-batches", type=int, default=-1)
    parser.add_argument(
        "--corruptions",
        type=str,
        default="gaussian_blur,brightness_down,contrast_down,jpeg,center_occlusion",
    )
    parser.add_argument("--severities", type=str, default="1,2,3,4,5")
    parser.add_argument("--high-threshold", type=float, default=None)
    parser.add_argument("--low-threshold", type=float, default=None)
    parser.add_argument(
        "--top-uncertainty-ratio",
        type=float,
        default=None,
        help=(
            "Diagnostic mode: select the top ratio of concept entries by OOD uncertainty "
            "as high-u targets for each corruption/severity. Example: 0.01 selects the "
            "top 1%% most uncertain sample-concept entries."
        ),
    )
    parser.add_argument("--wilson-confidence", type=float, default=0.95)
    parser.add_argument("--high-risk-alpha", type=float, default=0.60)
    parser.add_argument("--low-risk-alpha", type=float, default=0.01)
    parser.add_argument("--high-coverage-max", type=float, default=0.02)
    parser.add_argument("--low-coverage-max", type=float, default=0.50)
    parser.add_argument(
        "--uncertainty-intervention-mode",
        type=str,
        default="high_to_one",
        choices=["high_to_one", "low_to_zero", "both"],
    )
    parser.add_argument("--high-clamp-value", type=float, default=0.8)
    parser.add_argument("--low-clamp-value", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args, remaining = parser.parse_known_args()
    if len(remaining) % 2 != 0:
        raise ValueError(f"Config overrides must be key-value pairs, got: {remaining}")
    return args, remaining


def write_rows_tsv(path, rows, ordered_keys):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(ordered_keys)
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(keys) + "\n")
        for row in rows:
            f.write("\t".join(fmt(row.get(key)) for key in keys) + "\n")
    print(f"[saved] {path}")


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print(f"[saved] {path}")


def get_concept_names(datamodule, n_concepts):
    names = getattr(datamodule, "concept_list", None) or getattr(datamodule, "concept_names", None)
    if names is None:
        return [f"concept_{i}" for i in range(n_concepts)]
    return list(names)


def build_group_indices(concept_names):
    groups = {}
    lowered = [name.lower() for name in concept_names]
    for group, keywords in GROUP_RULES.items():
        idx = [i for i, name in enumerate(lowered) if any(keyword in name for keyword in keywords)]
        if idx:
            groups[group] = idx
    groups["all"] = list(range(len(concept_names)))
    return groups


def make_group_mask(base_mask, indices):
    mask = torch.zeros_like(base_mask, dtype=torch.bool)
    if indices:
        mask[:, indices] = True
    return mask


def concept_metrics_for_indices(c_prob, c_true, indices):
    if not indices:
        return {"acc": None, "f1": None}
    c_acc, c_f1 = compute_concept_metric(c_prob[:, indices], c_true[:, indices])
    return {"acc": safe_float(c_acc), "f1": safe_float(c_f1)}


def group_uncertainty_auroc(u_raw, raw_correct, indices):
    if not indices:
        return None
    concept_error = (~raw_correct[:, indices]).long().reshape(-1).numpy()
    uncertainty = u_raw[:, indices].reshape(-1).numpy()
    return safe_float(train_auroc(uncertainty, concept_error))


def build_group_rows(corruption, severity, concept_groups, c_true, c_raw, u_raw, c_high, c_selective, high_mask):
    raw_correct = (c_raw >= 0.5) == (c_true >= 0.5)
    high_correct = (c_high >= 0.5) == (c_true >= 0.5)
    selective_correct = (c_selective >= 0.5) == (c_true >= 0.5)
    relevant = RELEVANT_GROUPS.get(corruption, set())
    rows = []
    for group, indices in concept_groups.items():
        group_mask = make_group_mask(high_mask, indices)
        high_group_mask = high_mask & group_mask
        raw_metrics = concept_metrics_for_indices(c_raw, c_true, indices)
        selective_metrics = concept_metrics_for_indices(c_selective, c_true, indices)
        high_summary = transition_summary("group_high_u", high_group_mask, raw_correct, high_correct, c_raw, c_high, c_true)
        group_total = float(c_true.shape[0] * max(1, len(indices)))
        group_selected_ratio = None if not indices else safe_float(high_group_mask.float().sum().item() / group_total)
        rows.append({
            "corruption": corruption,
            "severity": int(severity),
            "group": group,
            "is_relevant_group": float(group in relevant or group == "all"),
            "n_group_concepts": int(len(indices)),
            "group_c_raw_acc": raw_metrics["acc"],
            "group_c_selective_refined_acc": selective_metrics["acc"],
            "group_delta_c_acc": finite_delta(selective_metrics["acc"], raw_metrics["acc"]),
            "group_c_raw_f1": raw_metrics["f1"],
            "group_c_selective_refined_f1": selective_metrics["f1"],
            "group_delta_c_f1": finite_delta(selective_metrics["f1"], raw_metrics["f1"]),
            "group_ood_uncertainty_error_auroc": group_uncertainty_auroc(u_raw, raw_correct, indices),
            "group_high_u_count": high_summary["group_high_u_count"],
            "group_high_u_coverage": group_selected_ratio,
            "group_high_u_raw_error_rate": high_summary["group_high_u_raw_error_rate"],
            "group_high_u_wrong_to_correct_count": high_summary["group_high_u_wrong_to_correct_count"],
            "group_high_u_correct_to_wrong_count": high_summary["group_high_u_correct_to_wrong_count"],
            "group_high_u_net_correct_gain_count": high_summary["group_high_u_net_correct_gain_count"],
        })
    return rows


def metric_pair(c_prob, c_true, y_prob, y_true):
    c_acc, c_f1 = compute_concept_metric(c_prob, c_true)
    y_acc, y_f1 = compute_task_metric(y_prob, y_true)
    return {
        "c_acc": safe_float(c_acc),
        "c_f1": safe_float(c_f1),
        "y_acc": safe_float(y_acc),
        "y_f1": safe_float(y_f1),
    }


def build_cub112_ood_transform(configs, corruption, severity):
    if getattr(configs.data, "dataset", "").lower() != "cub_112":
        raise ValueError("OOD_experiments/eval_ood_recbm.py v1 supports only configs with data.dataset=cub_112")
    return transforms.Compose([
        transforms.CenterCrop(configs.data.img_size),
        OODCorruption(corruption, severity),
        transforms.ToTensor(),
        transforms.Normalize(mean=configs.data.img_mean, std=configs.data.img_std),
    ])


def apply_eval_transform(datamodule, split, transform):
    if split == "test":
        datamodule.test_dataset.transform = transform
    elif split in ("val", "validation"):
        datamodule.valid_dataset.transform = transform
    else:
        raise ValueError(f"Unsupported split={split}")


def select_thresholds(args, remaining, configs, model, device):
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
        train_u, train_error = collect_train_uncertainty_error(
            model, threshold_dm.train_dataloader(), device, args.num_batches
        )
        threshold_selection["train_uncertainty_error_auroc"] = safe_float(train_auroc(train_u, train_error))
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
    return selected_high_threshold, selected_low_threshold, threshold_selection


def finite_delta(after, before):
    if after is None or before is None:
        return None
    return safe_float(float(after) - float(before))


def build_top_uncertainty_mask(u_raw, ratio):
    ratio = float(ratio)
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"--top-uncertainty-ratio must be in [0, 1], got {ratio}")
    flat = u_raw.reshape(-1)
    total = int(flat.numel())
    k = int(round(total * ratio))
    if ratio > 0.0:
        k = max(1, k)
    k = min(k, total)
    mask = torch.zeros(total, dtype=torch.bool)
    if k > 0:
        _, idx = torch.topk(flat, k=k, largest=True, sorted=False)
        mask[idx] = True
    return mask.reshape_as(u_raw)


@torch.no_grad()
def refine_with_mask(model, c_raw, u_raw, high_mask, high_clamp_value, batch_size=256):
    refined = []
    device = next(model.parameters()).device
    for start in range(0, c_raw.shape[0], batch_size):
        end = min(start + batch_size, c_raw.shape[0])
        c_batch = c_raw[start:end].to(device)
        u_batch = u_raw[start:end].to(device)
        mask_batch = high_mask[start:end].to(device)
        u_high = u_batch.clone()
        u_high[mask_batch] = float(high_clamp_value)
        c_high, _ = refine_concepts_from_prob(model, c_batch, u_high.clamp(0.0, 1.0))
        refined.append(c_high.detach().cpu())
    return torch.cat(refined, dim=0)


def evaluate_one(args, configs, model, datamodule, device, corruption, severity, selected_high_threshold, selected_low_threshold, concept_groups):
    apply_eval_transform(datamodule, args.split, build_cub112_ood_transform(configs, corruption, severity))
    loader = get_eval_dataloader(datamodule, args.split)
    high_threshold_for_collect = None if args.top_uncertainty_ratio is not None else selected_high_threshold
    data, _, _, _ = collect_outputs(
        model,
        loader,
        device,
        high_threshold_for_collect,
        selected_low_threshold,
        args.high_clamp_value,
        args.low_clamp_value,
        args.uncertainty_intervention_mode,
        args.num_batches,
    )
    c_true = data["c"]
    c_raw = data["c_raw"]
    u_raw = data["u_raw"]
    c_high = data["c_high"]
    y_true = data["y"]

    if args.top_uncertainty_ratio is not None:
        high_mask = build_top_uncertainty_mask(u_raw, args.top_uncertainty_ratio)
        c_high = refine_with_mask(model, c_raw, u_raw, high_mask, args.high_clamp_value)
    else:
        high_mask = torch.zeros_like(u_raw, dtype=torch.bool) if selected_high_threshold is None else u_raw > float(selected_high_threshold)
    low_mask = torch.zeros_like(u_raw, dtype=torch.bool) if selected_low_threshold is None else u_raw <= float(selected_low_threshold)
    intervention_mask = build_intervention_mask(high_mask, low_mask, args.uncertainty_intervention_mode)
    c_selective = torch.where(intervention_mask, c_high, c_raw)
    y_selective_h2 = torch.softmax(predict_y_h2(model, c_selective), dim=-1).detach().cpu()

    raw_metrics = metric_pair(c_raw, c_true, data["y_raw_h1"], y_true)
    selective_metrics = metric_pair(c_selective, c_true, y_selective_h2, y_true)
    raw_correct = (c_raw >= 0.5) == (c_true >= 0.5)
    high_correct = (c_high >= 0.5) == (c_true >= 0.5)
    selective_correct = (c_selective >= 0.5) == (c_true >= 0.5)
    concept_error = (~raw_correct).long().reshape(-1).numpy()
    uncertainty = u_raw.reshape(-1).numpy()
    ood_auroc = train_auroc(uncertainty, concept_error)
    high_summary = transition_summary("high_u", high_mask, raw_correct, high_correct, c_raw, c_high, c_true)
    selective_summary = transition_summary(
        "selective", torch.ones_like(high_mask, dtype=torch.bool), raw_correct, selective_correct, c_raw, c_selective, c_true
    )

    group_rows = build_group_rows(corruption, severity, concept_groups, c_true, c_raw, u_raw, c_high, c_selective, high_mask)

    row = {
        "corruption": corruption,
        "severity": int(severity),
        "corruption_value": None if corruption == "clean" else OODCorruption(corruption, severity).value,
        "n_samples": int(c_true.shape[0]),
        "n_concepts": int(c_true.shape[1]),
        "c_raw_acc": raw_metrics["c_acc"],
        "c_raw_f1": raw_metrics["c_f1"],
        "c_selective_refined_acc": selective_metrics["c_acc"],
        "c_selective_refined_f1": selective_metrics["c_f1"],
        "delta_c_acc": finite_delta(selective_metrics["c_acc"], raw_metrics["c_acc"]),
        "delta_c_f1": finite_delta(selective_metrics["c_f1"], raw_metrics["c_f1"]),
        "y_raw_h1_acc": raw_metrics["y_acc"],
        "y_raw_h1_f1": raw_metrics["y_f1"],
        "y_selective_refined_h2_acc": selective_metrics["y_acc"],
        "y_selective_refined_h2_f1": selective_metrics["y_f1"],
        "delta_y_acc": finite_delta(selective_metrics["y_acc"], raw_metrics["y_acc"]),
        "delta_y_f1": finite_delta(selective_metrics["y_f1"], raw_metrics["y_f1"]),
        "ood_uncertainty_error_auroc": safe_float(ood_auroc),
        "top_uncertainty_ratio": safe_float(args.top_uncertainty_ratio),
        "high_u_coverage": high_summary["high_u_coverage"],
        "selected_ratio": high_summary["high_u_coverage"],
        "high_u_count": high_summary["high_u_count"],
        "high_u_raw_wrong_count": high_summary["high_u_raw_wrong_count"],
        "high_u_raw_correct_count": high_summary["high_u_raw_correct_count"],
        "high_u_wrong_to_correct_count": high_summary["high_u_wrong_to_correct_count"],
        "high_u_correct_to_wrong_count": high_summary["high_u_correct_to_wrong_count"],
        "high_u_wrong_to_correct_rate": high_summary["high_u_wrong_to_correct_rate"],
        "high_u_correct_to_wrong_rate": high_summary["high_u_correct_to_wrong_rate"],
        "high_u_raw_error_rate": high_summary["high_u_raw_error_rate"],
        "selective_net_correct_gain_count": selective_summary["selective_net_correct_gain_count"],
    }
    return row, group_rows


def main():
    args, remaining = parse_args()
    set_eval_seed(args.seed)
    for name in [
        "wilson_confidence",
        "high_risk_alpha",
        "low_risk_alpha",
        "high_coverage_max",
        "low_coverage_max",
        "high_clamp_value",
        "low_clamp_value",
    ]:
        validate_probability(name.replace("_", "-"), getattr(args, name))
    if args.top_uncertainty_ratio is not None:
        validate_probability("top-uncertainty-ratio", args.top_uncertainty_ratio)
        if args.uncertainty_intervention_mode != "high_to_one":
            raise ValueError("--top-uncertainty-ratio currently supports only --uncertainty-intervention-mode high_to_one")

    configs = build_configs_from_remaining_argv(["--configs", args.configs] + remaining)
    model, datamodule, device = build_model_and_datamodule(configs, args.ckpt, args.split)
    if args.top_uncertainty_ratio is not None:
        selected_high_threshold = None
        selected_low_threshold = None
        threshold_selection = {
            "threshold_rule": "top_uncertainty_ratio_per_ood_split",
            "top_uncertainty_ratio": float(args.top_uncertainty_ratio),
            "uncertainty_intervention_mode": args.uncertainty_intervention_mode,
            "high_clamp_value": float(args.high_clamp_value),
        }
    else:
        selected_high_threshold, selected_low_threshold, threshold_selection = select_thresholds(
            args, remaining, configs, model, device
        )

    concept_names = get_concept_names(datamodule, configs.data.n_concepts)
    concept_groups = build_group_indices(concept_names)
    corruptions = parse_csv_list(args.corruptions)
    severities = parse_severities(args.severities)
    rows = []
    group_rows = []
    for corruption, severity in iter_corruption_grid(corruptions, severities):
        print(f"[ood] evaluating corruption={corruption} severity={severity}")
        row, current_group_rows = evaluate_one(
            args,
            configs,
            model,
            datamodule,
            device,
            corruption,
            severity,
            selected_high_threshold,
            selected_low_threshold,
            concept_groups,
        )
        rows.append(row)
        group_rows.extend(current_group_rows)
        run_dir = os.path.join(args.save_dir, f"{corruption}_s{severity}")
        save_json(
            {
                "experiment": "cub112_ood_recbm",
                "config": vars(args),
                "threshold_selection": threshold_selection,
                "summary": row,
            },
            os.path.join(run_dir, "summary.json"),
        )
        write_rows_tsv(os.path.join(run_dir, "summary.tsv"), [row], COMPACT_KEYS)
        write_rows_tsv(os.path.join(run_dir, "group_summary.tsv"), current_group_rows, GROUP_KEYS)

    write_rows_tsv(os.path.join(args.save_dir, "ood_summary.tsv"), rows, COMPACT_KEYS)
    write_rows_tsv(os.path.join(args.save_dir, "ood_group_summary.tsv"), group_rows, GROUP_KEYS)
    save_json(
        {
            "experiment": "cub112_ood_recbm_grid",
            "config": vars(args),
            "threshold_selection": threshold_selection,
            "rows": rows,
            "group_rows": group_rows,
            "concept_groups": concept_groups,
        },
        os.path.join(args.save_dir, "ood_summary.json"),
    )

    print("\n[key metrics]")
    for row in rows:
        print(
            f"{row['corruption']} s{row['severity']}: "
            f"c_raw={fmt(row['c_raw_acc'])}, c_sel={fmt(row['c_selective_refined_acc'])}, "
            f"delta_c={fmt(row['delta_c_acc'])}, auroc={fmt(row['ood_uncertainty_error_auroc'])}, "
            f"high_err={fmt(row['high_u_raw_error_rate'])}, net={fmt(row['selective_net_correct_gain_count'])}"
        )


if __name__ == "__main__":
    main()
