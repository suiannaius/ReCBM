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


EXPERIMENT = "random_uncertainty_recovery"


def get_ordered_table_keys():
    return [
        "y_raw_h1_acc",
        "y_raw_refined_h1_acc",
        "y_raw_refined_h2_acc",
        "y_raw_random_u_refined_h1_acc",
        "y_raw_random_u_refined_h2_acc",
        "c_raw_f1",
        "c_raw_refined_f1",
        "c_raw_random_u_refined_f1",
        "all_concepts_raw_to_random_u_refined_wrong_to_correct_rate",
        "all_concepts_raw_to_random_u_refined_correct_to_wrong_rate",
    ]


def print_table_metrics(summary):
    ordered_keys = get_ordered_table_keys()
    print("\n" + "=" * 100)
    print(f"[{EXPERIMENT}] Ordered Table Metrics")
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


def print_key_metrics(summary):
    print("\n" + "=" * 100)
    print(f"[{EXPERIMENT}] Key Metrics")
    print("=" * 100)
    for key in get_ordered_table_keys():
        if key in summary:
            print(f"{key:65s}: {summary[key]:.6f}")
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
        "--uncertainty-ratio",
        "--wrong-prediction-uncertainty-ratio",
        "--correct-prediction-uncertainty-ratio",
        "--correct-prediction-ratio-scale",
        "--save-path",
    ]:
        child_argv_base = _strip_arg(child_argv_base, arg_name, has_value=True)

    header = None
    rows = []
    tmp_dir = tempfile.mkdtemp(prefix="ReCBM_random_uncertainty_recovery_sweep_")
    try:
        for ratio in ratios:
            wrong_ratio = max(0.0, min(1.0, float(ratio)))
            correct_ratio = max(
                0.0,
                min(1.0, wrong_ratio * float(exp_args.correct_prediction_ratio_scale)),
            )
            ratio_path = os.path.join(tmp_dir, f"ratio_{_ratio_tag(ratio)}{base_ext}")
            cmd = [
                sys.executable,
                __file__,
                *child_argv_base,
                "--wrong-prediction-uncertainty-ratio",
                str(wrong_ratio),
                "--correct-prediction-uncertainty-ratio",
                str(correct_ratio),
                "--save-path",
                ratio_path,
            ]

            # print("\n" + "=" * 100)
            print(
                f"[sweep] running wrong_uncertainty_ratio={wrong_ratio}, "
                f"correct_uncertainty_ratio={correct_ratio}"
            )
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
def sample_random_concept_mask(base: torch.Tensor, sample_ratio: float) -> torch.Tensor:
    sample_ratio = max(0.0, min(1.0, float(sample_ratio)))
    rand = torch.rand_like(base.float())
    return rand < sample_ratio


@torch.no_grad()
def corrupt_for_recovery(c_prob: torch.Tensor, mask: torch.Tensor, mode: str = "hard") -> torch.Tensor:
    corrupted = c_prob.clone()
    selected = corrupted[mask]
    if mode == "hard":
        corrupted[mask] = torch.where(
            selected >= 0.5,
            torch.zeros_like(selected),
            torch.ones_like(selected),
        )
    elif mode == "invert":
        corrupted[mask] = 1.0 - selected
    elif mode == "swap_side":
        corrupted[mask] = (1.0 - 0.7 * selected).clamp(0.05, 0.95)
    else:
        raise ValueError(f"Unknown corruption mode: {mode}")
    return corrupted.clamp(1e-6, 1.0 - 1e-6)


@torch.no_grad()
def sample_biased_uncertainty_mask(
    c_prob: torch.Tensor,
    c_gt: torch.Tensor,
    wrong_ratio: float,
    correct_ratio: float,
):
    pred_binary = c_prob >= 0.5
    target_binary = c_gt >= 0.5
    wrong_mask = pred_binary != target_binary
    correct_mask = pred_binary == target_binary
    selected_wrong_mask = sample_random_concept_mask(c_prob, wrong_ratio) & wrong_mask
    selected_correct_mask = sample_random_concept_mask(c_prob, correct_ratio) & correct_mask
    return selected_wrong_mask | selected_correct_mask, selected_wrong_mask, selected_correct_mask


def resolve_uncertainty_ratios(exp_args):
    wrong_ratio = exp_args.wrong_prediction_uncertainty_ratio
    if wrong_ratio is None:
        wrong_ratio = exp_args.uncertainty_ratio
    correct_ratio = exp_args.correct_prediction_uncertainty_ratio
    if correct_ratio is None:
        correct_ratio = float(wrong_ratio) * float(exp_args.correct_prediction_ratio_scale)
    return (
        max(0.0, min(1.0, float(wrong_ratio))),
        max(0.0, min(1.0, float(correct_ratio))),
    )


@torch.no_grad()
def add_transition_rates(summary, before_state, after_state, c_before, c_after, c_gt, mask, prefix):
    mask = mask.bool()
    target = (c_gt >= 0.5).float()
    pred_before = (c_before >= 0.5).float()
    pred_after = (c_after >= 0.5).float()

    before_correct = pred_before == target
    after_correct = pred_after == target
    wrong_before = mask & (~before_correct)
    correct_before = mask & before_correct
    wrong_to_correct = wrong_before & after_correct
    correct_to_wrong = correct_before & (~after_correct)

    wrong_before_count = float(wrong_before.float().sum().item())
    correct_before_count = float(correct_before.float().sum().item())
    wrong_to_correct_count = float(wrong_to_correct.float().sum().item())
    correct_to_wrong_count = float(correct_to_wrong.float().sum().item())

    metric_prefix = f"{prefix}_{before_state}_to_{after_state}"
    summary[f"{metric_prefix}_wrong_before_count"] = wrong_before_count
    summary[f"{metric_prefix}_correct_before_count"] = correct_before_count
    summary[f"{metric_prefix}_wrong_to_correct_count"] = wrong_to_correct_count
    summary[f"{metric_prefix}_correct_to_wrong_count"] = correct_to_wrong_count
    summary[f"{metric_prefix}_wrong_to_correct_rate"] = (
        wrong_to_correct_count / wrong_before_count if wrong_before_count > 0 else 0.0
    )
    summary[f"{metric_prefix}_correct_to_wrong_rate"] = (
        correct_to_wrong_count / correct_before_count if correct_before_count > 0 else 0.0
    )


def use_default_save_path_with_exp_name(common_args):
    has_explicit_save_path = (
        "--save-path" in sys.argv
        or any(arg.startswith("--save-path=") for arg in sys.argv[1:])
    )
    if has_explicit_save_path or common_args.dataset is None:
        return

    result_group = common_args.exp_name if common_args.exp_name is not None else common_args.dataset
    common_args.save_path = f"eval_results/{result_group}/{EXPERIMENT}.json"


def main():
    common_args, remaining = parse_eval_args_common(
        "Random uncertainty recovery without oracle concept correctness labels"
    )
    use_default_save_path_with_exp_name(common_args)

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--uncertainty-ratio",
        type=float,
        default=0.3,
        help="Backward-compatible alias for --wrong-prediction-uncertainty-ratio.",
    )
    parser.add_argument(
        "--wrong-prediction-uncertainty-ratio",
        type=float,
        default=None,
        help="Random sampling ratio for raw-wrong concept predictions to be flagged uncertain.",
    )
    parser.add_argument(
        "--correct-prediction-uncertainty-ratio",
        type=float,
        default=None,
        help="Random sampling ratio for raw-correct concept predictions to be flagged uncertain. "
             "If omitted, uses wrong_ratio * --correct-prediction-ratio-scale.",
    )
    parser.add_argument(
        "--correct-prediction-ratio-scale",
        type=float,
        default=0.33,
        help="Scale from wrong-prediction uncertainty ratio to correct-prediction uncertainty ratio.",
    )
    parser.add_argument(
        "--uncertainty-target",
        type=float,
        default=1.0,
        help="Uncertainty value assigned to randomly selected concept entries.",
    )
    parser.add_argument(
        "--corruption-ratio",
        type=float,
        default=0.3,
        help="Random concept corruption ratio applied before uncertainty recovery.",
    )
    parser.add_argument(
        "--corruption-mode",
        type=str,
        default="hard",
        choices=["hard", "invert", "swap_side"],
        help="How selected clean concept probabilities are corrupted before recovery.",
    )
    parser.add_argument(
        "--sweep-ratios",
        type=str,
        default=None,
        help="Comma-separated random uncertainty ratios.",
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
        corruption_mask = sample_random_concept_mask(clean_concept_prob, exp_args.corruption_ratio)
        raw_concept_prob = corrupt_for_recovery(
            clean_concept_prob,
            corruption_mask,
            exp_args.corruption_mode,
        )

        baseline_refined_concept_prob, baseline_relation_out = refine_concepts_from_prob(
            model,
            raw_concept_prob,
            raw_uncertainty,
        )

        if relation_matrix_co is None:
            relation_matrix_co = baseline_relation_out["A_co"].detach()
            relation_matrix_imp = baseline_relation_out["A_imp"].detach()
            relation_matrix_exc = baseline_relation_out["A_exc"].detach()

        wrong_uncertainty_ratio, correct_uncertainty_ratio = resolve_uncertainty_ratios(exp_args)
        (
            selected_mask,
            selected_wrong_mask,
            selected_correct_mask,
        ) = sample_biased_uncertainty_mask(
            raw_concept_prob,
            c,
            wrong_uncertainty_ratio,
            correct_uncertainty_ratio,
        )
        intervened_uncertainty = raw_uncertainty.clone()
        intervened_uncertainty[selected_mask] = float(exp_args.uncertainty_target)
        intervened_uncertainty = intervened_uncertainty.clamp(0.0, 1.0)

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

    labels_all = concat_tensor_list(all_labels)
    concept_gt_all = concat_tensor_list(all_concept_gt)
    raw_concept_prob_all = concat_tensor_list(all_raw_concept_prob)
    baseline_refined_concept_prob_all = concat_tensor_list(all_baseline_refined_concept_prob)
    intervened_refined_concept_prob_all = concat_tensor_list(all_intervened_refined_concept_prob)
    summary = {}
    add_state_metrics(
        summary,
        model,
        {
            "c_raw": raw_concept_prob_all,
            "c_raw_refined": baseline_refined_concept_prob_all,
            "c_raw_random_u_refined": intervened_refined_concept_prob_all,
        },
        labels_all,
        concept_gt_all,
    )

    summary.update({
        "gain_y_raw_random_u_refined_h1_minus_y_raw_h1_acc": (
            summary["y_raw_random_u_refined_h1_acc"] - summary["y_raw_h1_acc"]
        ),
        "gain_y_raw_random_u_refined_h2_minus_y_raw_refined_h2_acc": (
            summary["y_raw_random_u_refined_h2_acc"] - summary["y_raw_refined_h2_acc"]
        ),
        "gain_c_raw_random_u_refined_minus_c_raw_refined_f1": (
            summary["c_raw_random_u_refined_f1"] - summary["c_raw_refined_f1"]
        ),
    })

    all_positions_mask = torch.ones_like(raw_concept_prob_all, dtype=torch.bool)
    add_transition_rates(
        summary,
        "raw",
        "random_u_refined",
        raw_concept_prob_all,
        intervened_refined_concept_prob_all,
        concept_gt_all,
        all_positions_mask,
        "all_concepts",
    )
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

    result = {
        "experiment": EXPERIMENT,
        "config": {
            "common": vars(common_args),
            "exp": vars(exp_args),
        },
        "naming": {
            "c_raw": "corrupted concept probabilities produced from the concept encoder output",
            "c_raw_refined": "relation network output from g(c_corrupted, u_raw)",
            "c_raw_random_u_refined": "relation network output from g(c_corrupted, u_random_intervened)",
            "y_*_h1": "task prediction from the corresponding concept state through task_head_raw",
            "y_*_h2": "task prediction from the corresponding concept state through task_head_refined",
        },
        "summary": summary,
        "notes": {
            "protocol": (
                "This experiment first corrupts raw concept predictions, then simulates a realistic uncertainty "
                "detector by randomly sampling corrupted-wrong concept predictions with a higher probability "
                "than corrupted-correct predictions. Only the selected entries' uncertainty is overwritten. "
                "Ground-truth correctness is used only to simulate the detector's error-enriched selection "
                "distribution, not to provide corrected concept values."
            ),
            "motivation": (
                "This models a deployment setting where an external source can flag uncertain concept entries "
                "with imperfect precision: flagged entries are more likely to be wrong, but some correct "
                "concept predictions are also flagged."
            ),
        },
    }

    save_table_tsv(summary, get_ordered_table_keys(), common_args.save_path)
    save_json(result, common_args.save_path)


if __name__ == "__main__":
    main()
