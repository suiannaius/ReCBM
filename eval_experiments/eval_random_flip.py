import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import torch

from eval_common import (
    parse_eval_args_common,
    build_configs_from_remaining_argv,
    build_model_and_datamodule,
    get_eval_dataloader,
    save_json,
    save_table_tsv,
    full_clean_forward,
    predict_y_h1,
    predict_y_h2,
    refine_concepts_from_prob,
    build_uncertainty_for_corruption,
    concat_tensor_list,
    add_state_metrics,
    add_masked_transition_rates,
    add_masked_transition_metrics,
    add_unmasked_collateral_metrics,
    add_margin_delta_decomposition,
    add_groupwise_refinement_gate_metrics,
    add_violation_metrics,
    print_key_metrics,
    set_eval_seed,
)


def get_ordered_table_keys():
    return [
        "y_raw_h1_acc",
        "y_raw_corrupted_h1_acc",
        "y_raw_corrupted_refined_h1_acc",
        "y_raw_corrupted_refined_h2_acc",
        "y_raw_refined_h2_acc",
        "c_raw_acc",
        "c_raw_corrupted_acc",
        "c_raw_corrupted_refined_acc",
        "c_raw_refined_acc",
        "c_raw_f1",
        "c_raw_corrupted_f1",
        "c_raw_corrupted_refined_f1",
        "c_raw_refined_f1",
        "masked_c_raw_corrupted_to_c_raw_corrupted_refined_wrong_to_correct_rate",
        "masked_c_raw_corrupted_to_c_raw_corrupted_refined_correct_to_wrong_rate",
        "masked_c_raw_corrupted_acc",
        "masked_c_raw_corrupted_l1_gt",
        "masked_c_raw_corrupted_refined_acc",
        "masked_c_raw_corrupted_refined_l1_gt",
        "c_raw_corrupted_task_weighted_l1_gt",
        "c_raw_corrupted_refined_task_weighted_l1_gt",
        "c_raw_corrupted_to_c_raw_corrupted_refined_unmasked_correct_to_wrong_rate",
        "c_raw_corrupted_to_c_raw_corrupted_refined_unmasked_l1_drift",
        "y_raw_corrupted_h1_margin_mean",
        "y_raw_corrupted_refined_h1_margin_mean",
        "y_raw_corrupted_refined_h2_margin_mean",
        "y_c_raw_corrupted_to_c_raw_corrupted_refined_h1_margin_delta_mean",
        "y_c_raw_corrupted_to_c_raw_corrupted_refined_h1_masked_margin_delta_mean",
        "y_c_raw_corrupted_to_c_raw_corrupted_refined_h1_unmasked_margin_delta_mean",
        "raw_corrupted_refine_flipped_wrong_count",
        "raw_corrupted_refine_flipped_wrong_initial_disagreement_mean",
        "raw_corrupted_refine_flipped_wrong_final_disagreement_mean",
        "raw_corrupted_refine_flipped_wrong_initial_neighbor_support_mean",
        "raw_corrupted_refine_flipped_wrong_final_neighbor_support_mean",
        "raw_corrupted_refine_flipped_wrong_initial_effective_disagreement_mean",
        "raw_corrupted_refine_flipped_wrong_final_effective_disagreement_mean",
        "raw_corrupted_refine_flipped_wrong_final_receiver_gate_mean",
        "raw_corrupted_refine_flipped_wrong_anchor_gate_mean",
        "raw_corrupted_refine_flipped_wrong_internal_l1_move_mean",
        "raw_corrupted_refine_flipped_wrong_final_l1_move_mean",
        "raw_corrupted_refine_unmasked_correct_count",
        "raw_corrupted_refine_unmasked_correct_initial_disagreement_mean",
        "raw_corrupted_refine_unmasked_correct_final_disagreement_mean",
        "raw_corrupted_refine_unmasked_correct_initial_neighbor_support_mean",
        "raw_corrupted_refine_unmasked_correct_final_neighbor_support_mean",
        "raw_corrupted_refine_unmasked_correct_initial_effective_disagreement_mean",
        "raw_corrupted_refine_unmasked_correct_final_effective_disagreement_mean",
        "raw_corrupted_refine_unmasked_correct_final_receiver_gate_mean",
        "raw_corrupted_refine_unmasked_correct_anchor_gate_mean",
        "raw_corrupted_refine_unmasked_correct_internal_l1_move_mean",
        "raw_corrupted_refine_unmasked_correct_final_l1_move_mean",
    ]


def print_table_metrics(summary):
    ordered_keys = get_ordered_table_keys()
    print("\n" + "=" * 100)
    print("[random_flip] Ordered Table Metrics")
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
    print("CSV values:")
    print(",".join("" if summary.get(key, None) is None else f"{float(summary[key]):.6f}" for key in ordered_keys))
    print("TSV values:")
    print("\t".join("" if summary.get(key, None) is None else f"{float(summary[key]):.6f}" for key in ordered_keys))
    print("=" * 100 + "\n")


@torch.no_grad()
def corrupt_concepts_random_flip(
    c_input: torch.Tensor,
    flip_ratio: float = 0.3,
    mode: str = "invert",
    threshold: float = 0.5,
    candidate_mask=None,
):
    device = c_input.device
    if candidate_mask is None:
        candidate_mask = torch.ones_like(c_input, dtype=torch.bool, device=device)

    random_mask = torch.rand_like(c_input) < flip_ratio
    mask = candidate_mask & random_mask
    c_corrupted = c_input.clone()

    if mode == "invert":
        c_corrupted[mask] = 1.0 - c_corrupted[mask]
    elif mode == "hard":
        selected = c_corrupted[mask]
        c_corrupted[mask] = torch.where(
            selected >= threshold,
            torch.full_like(selected, 0.1),
            torch.full_like(selected, 0.9),
        )
    elif mode == "swap_side":
        selected = c_corrupted[mask]
        c_corrupted[mask] = (1.0 - 0.7 * selected).clamp(0.05, 0.95)
    else:
        raise ValueError(f"Unknown flip mode: {mode}")

    return c_corrupted.clamp(1e-6, 1.0 - 1e-6), mask


def parse_bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {value}")


def parse_exp_args(remaining):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--flip-ratio", type=float, default=0.3)
    parser.add_argument("--sweep-ratios", type=str, default=None)
    parser.add_argument("--flip-mode", type=str, default="invert", choices=["invert", "hard", "swap_side"])
    parser.add_argument("--uncertainty-target", type=float, default=0.95)
    parser.add_argument("--raw-unchanged-uncertainty", type=str, default="keep", choices=["keep", "zero", "constant"])
    parser.add_argument("--refined-unchanged-uncertainty", type=str, default="zero", choices=["keep", "zero", "constant"])
    parser.add_argument("--unchanged-uncertainty-value", type=float, default=0.0)
    parser.add_argument("--high-unc-only", action="store_true")
    parser.add_argument(
        "--correct-only",
        type=parse_bool,
        default=False,
        help="If true, only correctly predicted concepts are eligible for random flipping.",
    )
    parser.add_argument("--unc-threshold", type=float, default=0.5)

    parser.add_argument("--run-refined-corruption", action="store_true")
    parser.add_argument("--run-refined-protocol", action="store_true")

    return parser.parse_known_args(remaining)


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

    base_save_path = common_args.save_path
    base_root, base_ext = os.path.splitext(base_save_path)
    if base_ext == "":
        base_ext = ".json"

    child_argv_base = sys.argv[1:]
    for arg_name in ["--sweep-ratios", "--flip-ratio", "--save-path"]:
        child_argv_base = _strip_arg(child_argv_base, arg_name, has_value=True)

    header = None
    rows = []
    tmp_dir = tempfile.mkdtemp(prefix="ReCBM_flip_sweep_")
    try:
        for ratio in ratios:
            ratio_path = os.path.join(tmp_dir, f"ratio_{_ratio_tag(ratio)}{base_ext}")
            cmd = [
                sys.executable,
                __file__,
                *child_argv_base,
                "--flip-ratio",
                str(ratio),
                "--save-path",
                ratio_path,
            ]
            print("\n" + "=" * 100)
            print(f"[sweep] running flip_ratio={ratio}")
            print("=" * 100)
            subprocess.run(cmd, check=True)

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


def main():
    common_args, remaining = parse_eval_args_common(
        "Random concept flip evaluation with explicit c-state names"
    )
    set_eval_seed(common_args.seed)
    exp_args, config_remaining = parse_exp_args(remaining)
    if exp_args.sweep_ratios is not None:
        run_ratio_sweep(common_args, exp_args)
        return
    configs = build_configs_from_remaining_argv(config_remaining)

    run_refined_corruption = bool(exp_args.run_refined_corruption or exp_args.run_refined_protocol)

    model, datamodule, device = build_model_and_datamodule(configs, common_args.ckpt, common_args.split)
    
    loader = get_eval_dataloader(datamodule, common_args.split)

    buffers = {k: [] for k in [
        "y", "c",
        "c_raw", "c_raw_refined", "u_raw",
        "c_raw_corrupted", "c_raw_corrupted_refined", "u_raw_corrupted", "raw_mask",
        "raw_corrupted_rel_p_internal", "raw_corrupted_rel_p_refined",
        "raw_corrupted_rel_initial_disagreement", "raw_corrupted_rel_final_disagreement",
        "raw_corrupted_rel_initial_neighbor_support", "raw_corrupted_rel_final_neighbor_support",
        "raw_corrupted_rel_initial_effective_disagreement", "raw_corrupted_rel_final_effective_disagreement",
        "raw_corrupted_rel_receiver_gate", "raw_corrupted_rel_anchor_gate",
        "c_raw_refined_corrupted", "c_raw_refined_corrupted_refined", "u_raw_refined_corrupted", "raw_refined_mask",
    ]}

    A_co_global, A_imp_global, A_exc_global = None, None, None

    for batch_idx, batch in enumerate(loader):
        if common_args.num_batches > 0 and batch_idx >= common_args.num_batches:
            break

        x, y, c = batch
        x = x.to(device)
        y = y.to(device)
        c = c.to(device).float()

        clean = full_clean_forward(model, x)
        c_raw = clean["c_raw"]
        u_raw = clean["u_raw"]
        c_raw_refined = clean["c_raw_refined"]
        rel_clean = clean["relation_out"]

        if A_co_global is None:
            A_co_global = rel_clean["A_co"].detach().cpu()
            A_imp_global = rel_clean["A_imp"].detach().cpu()
            A_exc_global = rel_clean["A_exc"].detach().cpu()

        raw_candidate_mask = (
            u_raw >= exp_args.unc_threshold
            if exp_args.high_unc_only
            else torch.ones_like(c_raw, dtype=torch.bool)
        )
        if exp_args.correct_only:
            raw_correct_mask = (c_raw >= 0.5) == (c >= 0.5)
            raw_candidate_mask = raw_candidate_mask & raw_correct_mask

        c_raw_corrupted, raw_mask = corrupt_concepts_random_flip(
            c_raw,
            flip_ratio=exp_args.flip_ratio,
            mode=exp_args.flip_mode,
            candidate_mask=raw_candidate_mask,
        )

        u_raw_corrupted = build_uncertainty_for_corruption(
            u_raw,
            raw_mask,
            changed_value=exp_args.uncertainty_target,
            unchanged_mode=exp_args.raw_unchanged_uncertainty,
            unchanged_value=exp_args.unchanged_uncertainty_value,
        )

        c_raw_corrupted_refined, rel_corrupted = refine_concepts_from_prob(model, c_raw_corrupted, u_raw_corrupted)

        c_raw_refined_corrupted = torch.empty_like(c_raw_refined)
        c_raw_refined_corrupted_refined = torch.empty_like(c_raw_refined)
        u_raw_refined_corrupted = torch.empty_like(u_raw)
        raw_refined_mask = torch.zeros_like(c_raw_refined, dtype=torch.bool)

        if run_refined_corruption:
            refined_candidate_mask = torch.ones_like(c_raw_refined, dtype=torch.bool)
            if exp_args.correct_only:
                refined_correct_mask = (c_raw_refined >= 0.5) == (c >= 0.5)
                refined_candidate_mask = refined_candidate_mask & refined_correct_mask

            c_raw_refined_corrupted, raw_refined_mask = corrupt_concepts_random_flip(
                c_raw_refined,
                flip_ratio=exp_args.flip_ratio,
                mode=exp_args.flip_mode,
                candidate_mask=refined_candidate_mask,
            )

            u_raw_refined_corrupted = build_uncertainty_for_corruption(
                u_raw,
                raw_refined_mask,
                changed_value=exp_args.uncertainty_target,
                unchanged_mode=exp_args.refined_unchanged_uncertainty,
                unchanged_value=exp_args.unchanged_uncertainty_value,
            )

            c_raw_refined_corrupted_refined, _ = refine_concepts_from_prob(
                model,
                c_raw_refined_corrupted,
                u_raw_refined_corrupted,
            )

        print(
            f"[batch {batch_idx}] "
            f"raw_mask_ratio={raw_mask.float().mean().item():.4f}, "
            f"y_raw_h1_acc={(predict_y_h1(model, c_raw).argmax(1) == y).float().mean().item():.4f}, "
            f"y_raw_corrupted_h1_acc={(predict_y_h1(model, c_raw_corrupted).argmax(1) == y).float().mean().item():.4f}, "
            f"y_raw_corrupted_refined_h1_acc={(predict_y_h1(model, c_raw_corrupted_refined).argmax(1) == y).float().mean().item():.4f}, "
            f"y_raw_corrupted_refined_h2_acc={(predict_y_h2(model, c_raw_corrupted_refined).argmax(1) == y).float().mean().item():.4f}, "
        )

        for key, value in [
            ("y", y), ("c", c),
            ("c_raw", c_raw), ("c_raw_refined", c_raw_refined), ("u_raw", u_raw),
            ("c_raw_corrupted", c_raw_corrupted),
            ("c_raw_corrupted_refined", c_raw_corrupted_refined),
            ("u_raw_corrupted", u_raw_corrupted), ("raw_mask", raw_mask),
            ("raw_corrupted_rel_p_internal", rel_corrupted["p_internal"]),
            ("raw_corrupted_rel_p_refined", rel_corrupted["p_refined"]),
            ("raw_corrupted_rel_initial_disagreement", rel_corrupted["initial_disagreement_score"]),
            ("raw_corrupted_rel_final_disagreement", rel_corrupted["final_disagreement_score"]),
            ("raw_corrupted_rel_initial_neighbor_support", rel_corrupted["initial_neighbor_support"]),
            ("raw_corrupted_rel_final_neighbor_support", rel_corrupted["final_neighbor_support"]),
            ("raw_corrupted_rel_initial_effective_disagreement", rel_corrupted["initial_effective_disagreement_score"]),
            ("raw_corrupted_rel_final_effective_disagreement", rel_corrupted["final_effective_disagreement_score"]),
            ("raw_corrupted_rel_receiver_gate", rel_corrupted["receiver_gate"]),
            ("raw_corrupted_rel_anchor_gate", rel_corrupted["anchor_gate"]),
            ("c_raw_refined_corrupted", c_raw_refined_corrupted),
            ("c_raw_refined_corrupted_refined", c_raw_refined_corrupted_refined),
            ("u_raw_refined_corrupted", u_raw_refined_corrupted),
            ("raw_refined_mask", raw_refined_mask),
        ]:
            buffers[key].append(value.detach().cpu())

    data = {k: concat_tensor_list(v) for k, v in buffers.items() if len(v) > 0}
    data["raw_mask"] = data["raw_mask"].bool()
    data["raw_refined_mask"] = data["raw_refined_mask"].bool()

    summary = {}
    summary["raw_flip_ratio_actual"] = float(data["raw_mask"].float().mean().item())

    if run_refined_corruption:
        summary["raw_refined_flip_ratio_actual"] = float(data["raw_refined_mask"].float().mean().item())

    state_to_c = {
        "c_raw": data["c_raw"],
        "c_raw_refined": data["c_raw_refined"],
        "c_raw_corrupted": data["c_raw_corrupted"],
        "c_raw_corrupted_refined": data["c_raw_corrupted_refined"],
    }

    if run_refined_corruption:
        state_to_c.update({
            "c_raw_refined_corrupted": data["c_raw_refined_corrupted"],
            "c_raw_refined_corrupted_refined": data["c_raw_refined_corrupted_refined"],
        })

    add_state_metrics(summary, model, state_to_c, data["y"], data["c"])

    add_masked_transition_rates(
        summary,
        before_state="c_raw_corrupted",
        after_state="c_raw_corrupted_refined",
        c_before=data["c_raw_corrupted"],
        c_after=data["c_raw_corrupted_refined"],
        c_gt=data["c"],
        mask=data["raw_mask"],
    )

    add_unmasked_collateral_metrics(
        summary,
        c_before=data["c_raw_corrupted"],
        c_after=data["c_raw_corrupted_refined"],
        c_gt=data["c"],
        mask=data["raw_mask"],
        prefix="c_raw_corrupted_to_c_raw_corrupted_refined",
    )

    add_margin_delta_decomposition(
        summary,
        model=model,
        before_state="c_raw_corrupted",
        after_state="c_raw_corrupted_refined",
        c_before=data["c_raw_corrupted"],
        c_after=data["c_raw_corrupted_refined"],
        y_gt=data["y"],
        mask=data["raw_mask"],
        head="h1",
    )

    add_groupwise_refinement_gate_metrics(
        summary,
        relation_out={
            "p_internal": data["raw_corrupted_rel_p_internal"],
            "p_refined": data["raw_corrupted_rel_p_refined"],
            "initial_disagreement_score": data["raw_corrupted_rel_initial_disagreement"],
            "final_disagreement_score": data["raw_corrupted_rel_final_disagreement"],
            "initial_neighbor_support": data["raw_corrupted_rel_initial_neighbor_support"],
            "final_neighbor_support": data["raw_corrupted_rel_final_neighbor_support"],
            "initial_effective_disagreement_score": data["raw_corrupted_rel_initial_effective_disagreement"],
            "final_effective_disagreement_score": data["raw_corrupted_rel_final_effective_disagreement"],
            "receiver_gate": data["raw_corrupted_rel_receiver_gate"],
            "anchor_gate": data["raw_corrupted_rel_anchor_gate"],
        },
        c_input=data["c_raw_corrupted"],
        c_gt=data["c"],
        mask=data["raw_mask"],
        prefix="raw_corrupted_refine",
    )

    add_masked_transition_metrics(
        summary,
        before_state="c_raw_corrupted",
        after_state="c_raw_corrupted_refined",
        c_before=data["c_raw_corrupted"],
        c_after=data["c_raw_corrupted_refined"],
        c_gt=data["c"],
        mask=data["raw_mask"],
        reference_clean=data["c_raw"],
    )

    if run_refined_corruption:
        add_masked_transition_rates(
            summary,
            before_state="c_raw_refined_corrupted",
            after_state="c_raw_refined_corrupted_refined",
            c_before=data["c_raw_refined_corrupted"],
            c_after=data["c_raw_refined_corrupted_refined"],
            c_gt=data["c"],
            mask=data["raw_refined_mask"],
        )

        add_masked_transition_metrics(
            summary,
            before_state="c_raw_refined_corrupted",
            after_state="c_raw_refined_corrupted_refined",
            c_before=data["c_raw_refined_corrupted"],
            c_after=data["c_raw_refined_corrupted_refined"],
            c_gt=data["c"],
            mask=data["raw_refined_mask"],
            reference_clean=data["c_raw_refined"],
        )

    for c_state, c_prob in state_to_c.items():
        add_violation_metrics(
            summary,
            c_state,
            c_prob,
            A_co_global,
            A_imp_global,
            A_exc_global,
            common_args.relation_threshold,
        )

    result = {
        "experiment": "random_flip",
        "config": {"common": vars(common_args), "exp": vars(exp_args)},
        "naming": {
            "c_*": "concept prediction state; metric suffixes are _acc/_f1",
            "y_*_h1": "task prediction from the corresponding concept state through task_head_raw",
            "gain_A_minus_B_metric": "A_metric - B_metric",
            "masked_wrong_to_correct_rate": "wrong_to_correct_count / wrong_before_count",
            "masked_correct_to_wrong_rate": "correct_to_wrong_count / correct_before_count",
            "masked_*_rate_over_masked": "transition_count / all_masked_count",
            "relation_violation_gain": "before_violation - after_violation; positive means violation decreased",
        },
        "summary": summary,
    }

    print_table_metrics(summary)
    # print_key_metrics(summary, experiment="random_flip")
    save_table_tsv(summary, get_ordered_table_keys(), common_args.save_path)
    save_json(result, common_args.save_path)


if __name__ == "__main__":
    main()
