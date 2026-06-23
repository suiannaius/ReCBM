import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import torch

from eval_common import (
    parse_eval_args_common,
    set_eval_seed,
    unpack_batch,
    build_configs_from_remaining_argv,
    build_model_and_datamodule,
    get_eval_dataloader,
    save_json,
    save_table_tsv,
    extract_raw_concepts,
    refine_concepts_from_prob,
    relation_violation_metrics_global,
    add_state_metrics,
    concat_tensor_list,
    run_quiet_subprocess,
)


def use_default_save_path_with_exp_name(common_args):
    has_explicit_save_path = (
        "--save-path" in sys.argv
        or any(arg.startswith("--save-path=") for arg in sys.argv[1:])
    )
    if has_explicit_save_path or common_args.dataset is None:
        return

    script_name = os.path.splitext(os.path.basename(sys.argv[0]))[0]
    save_name = script_name.replace("eval_", "")
    result_group = common_args.exp_name if common_args.exp_name is not None else common_args.dataset
    common_args.save_path = f"eval_results/{result_group}/{save_name}.json"


def get_ordered_table_keys():
    return [
        "y_raw_h1_acc",
        "y_raw_refined_h1_acc",
        "y_raw_refined_h2_acc",
        "y_raw_intervene_on_u_refined_h1_acc",
        "y_raw_intervene_on_u_refined_h2_acc",
        "c_raw_f1",
        "c_raw_refined_f1",
        "c_raw_intervene_on_u_refined_f1",
        "raw_wrong_ratio",
        "eligible_wrong_ratio",
        "selected_wrong_ratio",
        "raw_correct_ratio",
        "eligible_correct_ratio",
        "selected_correct_ratio",
    ]


def print_table_metrics(summary):
    ordered_keys = get_ordered_table_keys()
    print("\n" + "=" * 100)
    print("[recovery_uncertainty_intervention] Ordered Table Metrics")
    print("=" * 100)
    for key in ordered_keys:
        value = summary.get(key, None)
        if value is None:
            print(f"{key:85s}: MISSING")
        elif isinstance(value, float):
            print(f"{key:85s}: {value:.6f}")
        else:
            print(f"{key:85s}: {value}")
    print("-" * 100)
    print("TSV values:")
    print("\t".join("" if summary.get(key, None) is None else f"{float(summary[key]):.6f}" for key in ordered_keys))
    print("=" * 100 + "\n")


def _ratio_tag(ratio):
    return str(ratio).replace(".", "p").replace("-", "m")


def _strip_arg(argv, name, has_value=True):
    out = []
    skip_next = False
    for idx, item in enumerate(argv):
        if skip_next:
            skip_next = False
            continue
        if item == name:
            if has_value and idx + 1 < len(argv):
                skip_next = True
            continue
        out.append(item)
    return out


def run_ratio_sweep(common_args, exp_args):
    ratios = [float(x.strip()) for x in exp_args.sweep_ratios.split(",") if x.strip() != ""]
    if len(ratios) == 0:
        raise ValueError("--sweep-ratios was provided but no ratios were parsed.")

    base_root, base_ext = os.path.splitext(common_args.save_path)
    if base_ext == "":
        base_ext = ".json"

    child_argv_base = sys.argv[1:]
    for arg_name in [
        "--sweep-ratios",
        "--wrong-prediction-intervention-ratio",
        "--correct-prediction-intervention-ratio",
        "--save-path",
    ]:
        child_argv_base = _strip_arg(child_argv_base, arg_name, has_value=True)

    ratio_arg_names = []
    if exp_args.intervention_mode in ["increase", "both"]:
        ratio_arg_names.append("--wrong-prediction-intervention-ratio")
    if exp_args.intervention_mode in ["decrease", "both"]:
        ratio_arg_names.append("--correct-prediction-intervention-ratio")

    header = None
    rows = []
    tmp_dir = tempfile.mkdtemp(prefix="ReCBM_uncertainty_intervention_sweep_")
    try:
        for ratio in ratios:
            ratio_path = os.path.join(tmp_dir, f"ratio_{_ratio_tag(ratio)}{base_ext}")
            cmd = [sys.executable, __file__, *child_argv_base]
            for ratio_arg_name in ratio_arg_names:
                cmd.extend([ratio_arg_name, str(ratio)])
            cmd.extend(["--save-path", ratio_path])

            # print("\n" + "=" * 100)
            print(f"[sweep] running intervention_ratio={ratio}")
            # print("=" * 100)
            run_quiet_subprocess(cmd)

            table_path = os.path.splitext(ratio_path)[0] + "_table.tsv"
            with open(table_path, "r", encoding="utf-8") as f:
                table_lines = [line.rstrip("\n") for line in f.readlines()]
            if len(table_lines) < 2:
                raise RuntimeError(f"Invalid table file: {table_path}")
            if header is None:
                header = table_lines[0].split("\t")
            rows.append([str(ratio)] + table_lines[1].split("\t"))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    sweep_path = f"{base_root}_sweep_table.tsv"
    os.makedirs(os.path.dirname(sweep_path), exist_ok=True)
    with open(sweep_path, "w", encoding="utf-8") as f:
        f.write("\t".join(["ratio"] + header) + "\n")
        for row in rows:
            f.write("\t".join(row) + "\n")
    print(f"[saved] {sweep_path}")


@torch.no_grad()
def sample_corruption_mask_from_candidates(candidate_mask: torch.Tensor, sample_ratio: float) -> torch.Tensor:
    """Sample corruption only from positions that satisfy the recovery protocol."""
    return sample_subset_from_mask(candidate_mask, sample_ratio)


@torch.no_grad()
def sample_subset_from_mask(base_mask: torch.Tensor, sample_ratio: float) -> torch.Tensor:
    """
    Randomly sample a subset from a boolean mask with Bernoulli(sample_ratio).

    Always consume one random tensor, including at ratios 0 and 1, so sweep runs
    keep the same downstream RNG trajectory across intervention ratios.
    """
    sample_ratio = max(0.0, min(1.0, float(sample_ratio)))
    rand = torch.rand_like(base_mask.float())
    sampled_mask = rand < sample_ratio
    return base_mask.bool() & sampled_mask.bool()


@torch.no_grad()
def apply_partial_uncertainty_intervention(
    raw_uncertainty: torch.Tensor,
    eligible_wrong_mask: torch.Tensor,
    eligible_correct_mask: torch.Tensor,
    intervention_mode: str = "both",
    wrong_prediction_intervention_ratio: float = 0.3,
    correct_prediction_intervention_ratio: float = 0.3,
    increase_uncertainty_mode: str = "set",
    increase_uncertainty_target: float = 1.0,
    increase_uncertainty_delta: float = 0.5,
    decrease_uncertainty_mode: str = "set",
    decrease_uncertainty_target: float = 0.0,
    decrease_uncertainty_delta: float = 0.5,
):
    """
    Apply sparse oracle uncertainty intervention:
      - increase uncertainty on a sampled subset of raw-wrong concepts whose
        uncertainty is already suspiciously low
      - decrease uncertainty on a sampled subset of raw-correct concepts whose
        uncertainty is already suspiciously high
    """
    intervened_uncertainty = raw_uncertainty.clone()

    selected_wrong_mask = torch.zeros_like(eligible_wrong_mask, dtype=torch.bool)
    selected_correct_mask = torch.zeros_like(eligible_correct_mask, dtype=torch.bool)

    if intervention_mode in ["increase", "both"]:
        selected_wrong_mask = sample_subset_from_mask(
            eligible_wrong_mask,
            wrong_prediction_intervention_ratio,
        )

        if increase_uncertainty_mode == "set":
            intervened_uncertainty[selected_wrong_mask] = increase_uncertainty_target
        elif increase_uncertainty_mode == "max":
            intervened_uncertainty[selected_wrong_mask] = torch.maximum(
                intervened_uncertainty[selected_wrong_mask],
                torch.full_like(
                    intervened_uncertainty[selected_wrong_mask],
                    increase_uncertainty_target,
                ),
            )
        elif increase_uncertainty_mode == "add":
            intervened_uncertainty[selected_wrong_mask] = (
                intervened_uncertainty[selected_wrong_mask] + increase_uncertainty_delta
            ).clamp(0.0, 1.0)
        else:
            raise ValueError(f"Unknown increase_uncertainty_mode: {increase_uncertainty_mode}")

    if intervention_mode in ["decrease", "both"]:
        selected_correct_mask = sample_subset_from_mask(
            eligible_correct_mask,
            correct_prediction_intervention_ratio,
        )

        if decrease_uncertainty_mode == "set":
            intervened_uncertainty[selected_correct_mask] = decrease_uncertainty_target
        elif decrease_uncertainty_mode == "min":
            intervened_uncertainty[selected_correct_mask] = torch.minimum(
                intervened_uncertainty[selected_correct_mask],
                torch.full_like(
                    intervened_uncertainty[selected_correct_mask],
                    decrease_uncertainty_target,
                ),
            )
        elif decrease_uncertainty_mode == "sub":
            intervened_uncertainty[selected_correct_mask] = (
                intervened_uncertainty[selected_correct_mask] - decrease_uncertainty_delta
            ).clamp(0.0, 1.0)
        else:
            raise ValueError(f"Unknown decrease_uncertainty_mode: {decrease_uncertainty_mode}")

    return (
        intervened_uncertainty.clamp(0.0, 1.0),
        selected_wrong_mask,
        selected_correct_mask,
    )


@torch.no_grad()
def compute_subset_transition_metrics(
    baseline_refined_concepts: torch.Tensor,
    intervened_refined_concepts: torch.Tensor,
    concept_ground_truth: torch.Tensor,
    subset_mask: torch.Tensor,
    metric_name_prefix: str,
):
    """
    Compare baseline refinement vs intervened refinement on a specific subset.
    """
    if subset_mask.sum() == 0:
        return {
            f"{metric_name_prefix}_count": 0.0,
            f"{metric_name_prefix}_baseline_refined_acc": 0.0,
            f"{metric_name_prefix}_intervened_refined_acc": 0.0,
            f"{metric_name_prefix}_refined_acc_gain": 0.0,
            f"{metric_name_prefix}_baseline_refined_l1_to_gt": 0.0,
            f"{metric_name_prefix}_intervened_refined_l1_to_gt": 0.0,
            f"{metric_name_prefix}_refined_l1_gain_to_gt": 0.0,
        }

    gt_binary = (concept_ground_truth >= 0.5).float()
    baseline_refined_binary = (baseline_refined_concepts >= 0.5).float()
    intervened_refined_binary = (intervened_refined_concepts >= 0.5).float()

    baseline_refined_acc = (
        baseline_refined_binary[subset_mask] == gt_binary[subset_mask]
    ).float().mean().item()
    intervened_refined_acc = (
        intervened_refined_binary[subset_mask] == gt_binary[subset_mask]
    ).float().mean().item()

    baseline_refined_l1_to_gt = (
        baseline_refined_concepts[subset_mask] - concept_ground_truth[subset_mask]
    ).abs().mean().item()
    intervened_refined_l1_to_gt = (
        intervened_refined_concepts[subset_mask] - concept_ground_truth[subset_mask]
    ).abs().mean().item()

    return {
        f"{metric_name_prefix}_count": float(subset_mask.float().sum().item()),
        f"{metric_name_prefix}_baseline_refined_acc": float(baseline_refined_acc),
        f"{metric_name_prefix}_intervened_refined_acc": float(intervened_refined_acc),
        f"{metric_name_prefix}_refined_acc_gain": float(
            intervened_refined_acc - baseline_refined_acc
        ),
        f"{metric_name_prefix}_baseline_refined_l1_to_gt": float(baseline_refined_l1_to_gt),
        f"{metric_name_prefix}_intervened_refined_l1_to_gt": float(intervened_refined_l1_to_gt),
        f"{metric_name_prefix}_refined_l1_gain_to_gt": float(
            baseline_refined_l1_to_gt - intervened_refined_l1_to_gt
        ),
    }


@torch.no_grad()
def corrupt_for_recovery(c_prob, mask, mode="hard"):
    corrupted = c_prob.clone()
    selected = corrupted[mask]
    if mode == "hard":
        corrupted[mask] = torch.where(selected >= 0.5, torch.zeros_like(selected), torch.ones_like(selected))
    elif mode == "invert":
        corrupted[mask] = 1.0 - selected
    elif mode == "swap_side":
        corrupted[mask] = (1.0 - 0.7 * selected).clamp(0.05, 0.95)
    else:
        raise ValueError(f"Unknown corruption mode: {mode}")
    return corrupted.clamp(1e-6, 1.0 - 1e-6)


def print_key_metrics_uncertainty(summary: dict, experiment: str = "recovery_uncertainty_intervention"):
    print("\n" + "=" * 100)
    print(f"[{experiment}] Key Metrics")
    print("=" * 100)

    groups = [
        ("Performance", [
            "y_raw_h1_acc",
            "y_raw_refined_h1_acc",
            "y_raw_refined_h2_acc",
            "y_raw_intervene_on_u_refined_h1_acc",
            "y_raw_intervene_on_u_refined_h2_acc",
            "c_raw_f1",
            "c_raw_refined_f1",
            "c_raw_intervene_on_u_refined_f1",
        ]),
        ("Intervention coverage", [
            "raw_wrong_ratio",
            "eligible_wrong_ratio",
            "selected_wrong_ratio",
            "raw_correct_ratio",
            "eligible_correct_ratio",
            "selected_correct_ratio",
        ]),
    ]

    for title, keys in groups:
        print("-" * 100)
        print(f"[{title}]")
        print("-" * 100)
        for key in keys:
            if key in summary:
                value = summary[key]
                if isinstance(value, float):
                    print(f"{key:50s}: {value:.6f}")
                else:
                    print(f"{key:50s}: {value}")

    print("=" * 100 + "\n")


def main():
    common_args, remaining = parse_eval_args_common("Recovery uncertainty intervention after hard-flip corruption")
    use_default_save_path_with_exp_name(common_args)

    parser = argparse.ArgumentParser(add_help=False)

    parser.add_argument(
        "--intervention-mode",
        type=str,
        default="both",
        choices=["increase", "decrease", "both"],
        help="Increase uncertainty for constructed wrong-low-u concepts, decrease it for constructed correct-high-u concepts, or do both.",
    )
    parser.add_argument(
        "--corruption-ratio",
        type=float,
        default=0.5,
        help="Fraction of eligible clean-correct, low-uncertainty concept predictions to corrupt before recovery intervention.",
    )
    parser.add_argument(
        "--corruption-mode",
        type=str,
        default="hard",
        choices=["hard", "invert", "swap_side"],
        help="How to corrupt selected concept probabilities before recovery intervention.",
    )

    parser.add_argument(
        "--wrong-prediction-intervention-ratio",
        type=float,
        default=0.3,
        help="Sampling ratio for intervention among raw-wrong concept positions."
    )
    parser.add_argument(
        "--correct-prediction-intervention-ratio",
        type=float,
        default=0.3,
        help="Sampling ratio for intervention among raw-correct concept positions."
    )

    parser.add_argument(
        "--increase-uncertainty-mode",
        type=str,
        default="set",
        choices=["set", "max", "add"]
    )
    parser.add_argument("--increase-uncertainty-target", type=float, default=1.0)
    parser.add_argument("--increase-uncertainty-delta", type=float, default=0.5)

    parser.add_argument(
        "--decrease-uncertainty-mode",
        type=str,
        default="set",
        choices=["set", "min", "sub"]
    )
    parser.add_argument("--decrease-uncertainty-target", type=float, default=0.0)
    parser.add_argument("--decrease-uncertainty-delta", type=float, default=0.5)
    parser.add_argument(
        "--wrong-low-uncertainty-threshold",
        type=float,
        default=0.2,
        help="Only increase uncertainty for raw-wrong concept positions whose raw uncertainty is <= this threshold.",
    )
    parser.add_argument(
        "--correct-high-uncertainty-threshold",
        type=float,
        default=0.8,
        help="Only decrease uncertainty for raw-correct concept positions whose raw uncertainty is >= this threshold.",
    )
    parser.add_argument(
        "--sweep-ratios",
        type=str,
        default=None,
        help="Comma-separated intervention ratios. For increase/decrease it sweeps the active ratio; "
             "for both it sets both wrong and correct ratios to the same value.",
    )

    exp_args, config_remaining = parser.parse_known_args(remaining)
    set_eval_seed(common_args.seed)
    if exp_args.sweep_ratios is not None:
        run_ratio_sweep(common_args, exp_args)
        return

    configs = build_configs_from_remaining_argv(config_remaining)
    model, datamodule, device = build_model_and_datamodule(
        configs, common_args.ckpt, common_args.split
    )
    loader = get_eval_dataloader(datamodule, common_args.split)

    all_labels = []
    all_concept_gt = []

    all_raw_concept_prob = []
    all_baseline_refined_concept_prob = []
    all_intervened_refined_concept_prob = []

    all_raw_uncertainty = []
    all_intervened_uncertainty = []

    all_raw_prediction_wrong_mask = []
    all_raw_prediction_correct_mask = []
    all_eligible_wrong_mask = []
    all_eligible_correct_mask = []
    all_selected_wrong_mask = []
    all_selected_correct_mask = []

    relation_matrix_co = None
    relation_matrix_imp = None
    relation_matrix_exc = None

    for batch_idx, batch in enumerate(loader):
        if common_args.num_batches > 0 and batch_idx >= common_args.num_batches:
            break

        x, y, c, _ = unpack_batch(batch)
        x = x.to(device)
        y = y.to(device)
        c = c.to(device).float()

        _, _, clean_concept_prob, raw_uncertainty = extract_raw_concepts(model, x)
        clean_concept_binary = (clean_concept_prob >= 0.5).float()
        concept_gt_binary = (c >= 0.5).float()
        clean_prediction_correct_mask = clean_concept_binary == concept_gt_binary
        clean_prediction_wrong_mask = ~clean_prediction_correct_mask
        low_uncertainty_mask = raw_uncertainty <= exp_args.wrong_low_uncertainty_threshold
        high_uncertainty_mask = raw_uncertainty >= exp_args.correct_high_uncertainty_threshold
        wrong_recovery_candidate_mask = clean_prediction_correct_mask & low_uncertainty_mask
        correct_recovery_candidate_mask = clean_prediction_wrong_mask & high_uncertainty_mask
        wrong_recovery_corruption_mask = sample_corruption_mask_from_candidates(
            wrong_recovery_candidate_mask,
            exp_args.corruption_ratio,
        )
        correct_recovery_corruption_mask = sample_corruption_mask_from_candidates(
            correct_recovery_candidate_mask,
            exp_args.corruption_ratio,
        )
        corruption_mask = wrong_recovery_corruption_mask | correct_recovery_corruption_mask
        raw_concept_prob = corrupt_for_recovery(clean_concept_prob, corruption_mask, exp_args.corruption_mode)

        baseline_refined_concept_prob, baseline_relation_out = refine_concepts_from_prob(
            model,
            raw_concept_prob,
            raw_uncertainty,
        )

        if relation_matrix_co is None:
            relation_matrix_co = baseline_relation_out["A_co"].detach()
            relation_matrix_imp = baseline_relation_out["A_imp"].detach()
            relation_matrix_exc = baseline_relation_out["A_exc"].detach()

        raw_concept_binary = (raw_concept_prob >= 0.5).float()
        raw_prediction_wrong_mask = (raw_concept_binary != concept_gt_binary)
        raw_prediction_correct_mask = (raw_concept_binary == concept_gt_binary)
        eligible_wrong_mask = corruption_mask & raw_prediction_wrong_mask
        eligible_correct_mask = corruption_mask & raw_prediction_correct_mask

        (
            intervened_uncertainty,
            selected_wrong_mask,
            selected_correct_mask,
        ) = apply_partial_uncertainty_intervention(
            raw_uncertainty=raw_uncertainty,
            eligible_wrong_mask=eligible_wrong_mask,
            eligible_correct_mask=eligible_correct_mask,
            intervention_mode=exp_args.intervention_mode,
            wrong_prediction_intervention_ratio=exp_args.wrong_prediction_intervention_ratio,
            correct_prediction_intervention_ratio=exp_args.correct_prediction_intervention_ratio,
            increase_uncertainty_mode=exp_args.increase_uncertainty_mode,
            increase_uncertainty_target=exp_args.increase_uncertainty_target,
            increase_uncertainty_delta=exp_args.increase_uncertainty_delta,
            decrease_uncertainty_mode=exp_args.decrease_uncertainty_mode,
            decrease_uncertainty_target=exp_args.decrease_uncertainty_target,
            decrease_uncertainty_delta=exp_args.decrease_uncertainty_delta,
        )

        # Refinement using intervened uncertainty
        intervened_refined_concept_prob, _ = refine_concepts_from_prob(
            model,
            raw_concept_prob,
            intervened_uncertainty,
        )

        all_labels.append(y.detach().cpu())
        all_concept_gt.append(c.detach().cpu())

        all_raw_concept_prob.append(raw_concept_prob.detach().cpu())
        all_baseline_refined_concept_prob.append(baseline_refined_concept_prob.detach().cpu())
        all_intervened_refined_concept_prob.append(intervened_refined_concept_prob.detach().cpu())

        all_raw_uncertainty.append(raw_uncertainty.detach().cpu())
        all_intervened_uncertainty.append(intervened_uncertainty.detach().cpu())

        all_raw_prediction_wrong_mask.append(raw_prediction_wrong_mask.detach().cpu())
        all_raw_prediction_correct_mask.append(raw_prediction_correct_mask.detach().cpu())
        all_eligible_wrong_mask.append(eligible_wrong_mask.detach().cpu())
        all_eligible_correct_mask.append(eligible_correct_mask.detach().cpu())
        all_selected_wrong_mask.append(selected_wrong_mask.detach().cpu())
        all_selected_correct_mask.append(selected_correct_mask.detach().cpu())

    labels_all = concat_tensor_list(all_labels)
    concept_gt_all = concat_tensor_list(all_concept_gt)

    raw_concept_prob_all = concat_tensor_list(all_raw_concept_prob)
    baseline_refined_concept_prob_all = concat_tensor_list(all_baseline_refined_concept_prob)
    intervened_refined_concept_prob_all = concat_tensor_list(all_intervened_refined_concept_prob)

    raw_uncertainty_all = concat_tensor_list(all_raw_uncertainty)
    intervened_uncertainty_all = concat_tensor_list(all_intervened_uncertainty)

    raw_prediction_wrong_mask_all = concat_tensor_list(all_raw_prediction_wrong_mask).bool()
    raw_prediction_correct_mask_all = concat_tensor_list(all_raw_prediction_correct_mask).bool()
    eligible_wrong_mask_all = concat_tensor_list(all_eligible_wrong_mask).bool()
    eligible_correct_mask_all = concat_tensor_list(all_eligible_correct_mask).bool()
    selected_wrong_mask_all = concat_tensor_list(all_selected_wrong_mask).bool()
    selected_correct_mask_all = concat_tensor_list(all_selected_correct_mask).bool()

    summary = {}
    add_state_metrics(
        summary,
        model,
        {
            "c_raw": raw_concept_prob_all,
            "c_raw_refined": baseline_refined_concept_prob_all,
            "c_raw_intervene_on_u_refined": intervened_refined_concept_prob_all,
        },
        labels_all,
        concept_gt_all,
    )

    summary.update({
        "gain_y_raw_intervene_on_u_refined_h1_minus_y_raw_h1_acc": (
            summary["y_raw_intervene_on_u_refined_h1_acc"] - summary["y_raw_h1_acc"]
        ),
        "gain_y_raw_intervene_on_u_refined_h1_minus_y_raw_h1_f1": (
            summary["y_raw_intervene_on_u_refined_h1_f1"] - summary["y_raw_h1_f1"]
        ),
        "gain_y_raw_intervene_on_u_refined_h2_minus_y_raw_refined_h2_acc": (
            summary["y_raw_intervene_on_u_refined_h2_acc"] - summary["y_raw_refined_h2_acc"]
        ),
        "gain_y_raw_intervene_on_u_refined_h2_minus_y_raw_refined_h2_f1": (
            summary["y_raw_intervene_on_u_refined_h2_f1"] - summary["y_raw_refined_h2_f1"]
        ),
        "gain_c_raw_intervene_on_u_refined_minus_c_raw_refined_acc": (
            summary["c_raw_intervene_on_u_refined_acc"] - summary["c_raw_refined_acc"]
        ),
        "gain_c_raw_intervene_on_u_refined_minus_c_raw_refined_f1": (
            summary["c_raw_intervene_on_u_refined_f1"] - summary["c_raw_refined_f1"]
        ),
    })

    baseline_relation_violation = relation_violation_metrics_global(
        baseline_refined_concept_prob_all,
        relation_matrix_co.cpu(),
        relation_matrix_imp.cpu(),
        relation_matrix_exc.cpu(),
        threshold=common_args.relation_threshold,
    )
    intervened_relation_violation = relation_violation_metrics_global(
        intervened_refined_concept_prob_all,
        relation_matrix_co.cpu(),
        relation_matrix_imp.cpu(),
        relation_matrix_exc.cpu(),
        threshold=common_args.relation_threshold,
    )

    summary.update({
        "baseline_refined_implication_violation": baseline_relation_violation["imp_violation"],
        "intervened_refined_implication_violation": intervened_relation_violation["imp_violation"],
        "baseline_refined_coexistence_violation": baseline_relation_violation["co_violation"],
        "intervened_refined_coexistence_violation": intervened_relation_violation["co_violation"],
        "baseline_refined_exclusion_violation": baseline_relation_violation["exc_violation"],
        "intervened_refined_exclusion_violation": intervened_relation_violation["exc_violation"],
    })

    summary.update({
        "raw_wrong_ratio": float(raw_prediction_wrong_mask_all.float().mean().item()),
        "raw_correct_ratio": float(raw_prediction_correct_mask_all.float().mean().item()),
        "eligible_wrong_ratio": float(eligible_wrong_mask_all.float().mean().item()),
        "eligible_correct_ratio": float(eligible_correct_mask_all.float().mean().item()),
        "selected_wrong_ratio": float(selected_wrong_mask_all.float().mean().item()),
        "selected_correct_ratio": float(selected_correct_mask_all.float().mean().item()),
        "mean_raw_uncertainty": float(raw_uncertainty_all.mean().item()),
        "mean_intervened_uncertainty": float(intervened_uncertainty_all.mean().item()),
        "mean_raw_uncertainty_on_raw_wrong_positions": float(
            raw_uncertainty_all[raw_prediction_wrong_mask_all].mean().item()
        ) if raw_prediction_wrong_mask_all.any() else 0.0,
        "mean_intervened_uncertainty_on_raw_wrong_positions": float(
            intervened_uncertainty_all[raw_prediction_wrong_mask_all].mean().item()
        ) if raw_prediction_wrong_mask_all.any() else 0.0,
        "mean_raw_uncertainty_on_raw_correct_positions": float(
            raw_uncertainty_all[raw_prediction_correct_mask_all].mean().item()
        ) if raw_prediction_correct_mask_all.any() else 0.0,
        "mean_intervened_uncertainty_on_raw_correct_positions": float(
            intervened_uncertainty_all[raw_prediction_correct_mask_all].mean().item()
        ) if raw_prediction_correct_mask_all.any() else 0.0,
    })

    overall_transition_metrics = compute_subset_transition_metrics(
        baseline_refined_concept_prob_all,
        intervened_refined_concept_prob_all,
        concept_gt_all,
        torch.ones_like(raw_prediction_wrong_mask_all, dtype=torch.bool),
        "all_concept_positions",
    )
    raw_wrong_transition_metrics = compute_subset_transition_metrics(
        baseline_refined_concept_prob_all,
        intervened_refined_concept_prob_all,
        concept_gt_all,
        raw_prediction_wrong_mask_all,
        "raw_prediction_wrong_positions",
    )
    raw_correct_transition_metrics = compute_subset_transition_metrics(
        baseline_refined_concept_prob_all,
        intervened_refined_concept_prob_all,
        concept_gt_all,
        raw_prediction_correct_mask_all,
        "raw_prediction_correct_positions",
    )

    summary.update(overall_transition_metrics)
    summary.update(raw_wrong_transition_metrics)
    summary.update(raw_correct_transition_metrics)

    result = {
        "experiment": "recovery_uncertainty_intervention",
        "config": {
            "common": vars(common_args),
            "exp": vars(exp_args),
        },
        "naming": {
            "c_raw": "hard-flipped raw concept probabilities after corruption",
            "c_raw_refined": "relation network output from g(c_raw, u_raw)",
            "c_raw_intervene_on_u_refined": "relation network output from g(c_raw, u_intervened)",
            "y_*_h1": "task prediction from the corresponding concept state through task_head_raw",
        },
        "summary": summary,
        "notes": {
            "protocol": (
                "Raw concept predictions are corrupted on two targeted candidate sets: clean-correct low-uncertainty "
                "positions (to construct wrong low-uncertainty concepts) and clean-wrong high-uncertainty positions "
                "(to construct correct high-uncertainty concepts). "
                "We compare baseline refinement g(p_raw, u_raw) with intervened refinement "
                "g(p_raw, u_intervened). "
                "The intervention only changes uncertainty on sampled corrupted positions: "
                "increase uncertainty for corrupted positions that are wrong after corruption, "
                "and decrease uncertainty for corrupted positions that are correct after corruption. Raw task metrics "
            ),
            "caveat": (
                "This is an oracle diagnostic experiment because concept ground truth is used "
                "to define raw-wrong and raw-correct positions. "
                "It evaluates whether the uncertainty-gated refinement mechanism responds in the intended direction."
            ),
        },
    }

    print_key_metrics_uncertainty(
        summary,
        experiment="recovery_uncertainty_intervention",
    )
    save_table_tsv(summary, get_ordered_table_keys(), common_args.save_path)
    save_json(result, common_args.save_path)


if __name__ == "__main__":
    main()
