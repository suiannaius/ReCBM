"""Evaluate recovery after the missing concept corruption in Appendix D.

Selected concept entries are replaced by the unknown state ``(p, u) =
(0.5, 1)`` before the fixed number of relational refinement iterations.
"""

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
    add_violation_metrics,
    print_key_metrics,
    set_eval_seed,
    unpack_batch,
    mask_fingerprint,
    run_quiet_subprocess,
)


def get_ordered_table_keys():
    return [
        "y_raw_h1_acc",
        "y_raw_missing_h1_acc",
        "y_raw_missing_refined_h1_acc",
        "y_raw_missing_h2_acc",
        "y_raw_missing_refined_h2_acc",
        "y_raw_refined_h2_acc",
        "c_raw_acc",
        "c_raw_missing_acc",
        "c_raw_missing_refined_acc",
        "c_raw_refined_acc",
        "c_raw_f1",
        "c_raw_missing_f1",
        "c_raw_missing_refined_f1",
        "c_raw_refined_f1",
        "masked_c_raw_missing_to_c_raw_missing_refined_wrong_to_correct_count_per_sample",
        "masked_c_raw_missing_to_c_raw_missing_refined_correct_to_wrong_count_per_sample",
        "masked_c_raw_missing_acc",
        "masked_c_raw_missing_l1_gt",
        "masked_c_raw_missing_refined_acc",
        "masked_c_raw_missing_refined_l1_gt",
    ]


def print_table_metrics(summary):
    ordered_keys = get_ordered_table_keys()
    pass
    for key in ordered_keys:
        value = summary.get(key, None)
        if value is None:
            pass
        elif isinstance(value, float):
            pass
        else:
            pass
    pass


@torch.no_grad()
def corrupt_concepts_missing(
    c_input: torch.Tensor,
    missing_ratio: float = 0.3,
    missing_value: float = 0.5,
    candidate_mask=None,
):
    device = c_input.device
    if candidate_mask is None:
        candidate_mask = torch.ones_like(c_input, dtype=torch.bool, device=device)

    random_mask = torch.rand_like(c_input) < missing_ratio
    mask = candidate_mask & random_mask
    c_missing = c_input.clone()
    c_missing[mask] = float(missing_value)
    return c_missing.clamp(1e-6, 1.0 - 1e-6), mask


@torch.no_grad()
def corrupt_high_confidence_concepts_missing(
    c_input: torch.Tensor,
    missing_ratio: float = 0.3,
    high_threshold: float = 0.7,
    missing_value: float = 0.5,
    candidate_mask=None,
):
    candidate = c_input >= high_threshold
    if candidate_mask is not None:
        candidate = candidate & candidate_mask

    random_mask = torch.rand_like(c_input) < missing_ratio
    mask = candidate & random_mask
    c_missing = c_input.clone()
    c_missing[mask] = float(missing_value)
    return c_missing.clamp(1e-6, 1.0 - 1e-6), mask


def parse_exp_args(remaining):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--missing-ratio", type=float, default=0.3)
    parser.add_argument("--sweep-ratios", type=str, default=None)
    parser.add_argument("--missing-value", type=float, default=0.5)
    parser.add_argument("--high-conf-only", action="store_true")
    parser.add_argument("--high-threshold", type=float, default=0.7)
    parser.add_argument("--uncertainty-target", type=float, default=0.95)
    parser.add_argument(
        "--changed-uncertainty-mode",
        type=str,
        default="set",
        choices=["set", "keep"],
        help="Use 'keep' to preserve the model's original uncertainty at missing positions.",
    )
    parser.add_argument("--raw-unchanged-uncertainty", type=str, default="keep", choices=["keep", "zero", "constant"])
    parser.add_argument("--refined-unchanged-uncertainty", type=str, default="zero", choices=["keep", "zero", "constant"])
    parser.add_argument("--unchanged-uncertainty-value", type=float, default=0.0)
    parser.add_argument("--high-unc-only", action="store_true")
    parser.add_argument("--unc-threshold", type=float, default=0.5)

    parser.add_argument("--run-refined-missing", action="store_true")
    parser.add_argument("--run-refined-protocol", action="store_true")

    return parser.parse_known_args(remaining)


def _ratio_tag(ratio):
    return str(ratio).replace(".", "p").replace("-", "m")


def _file_value_tag(value):
    return str(float(value)).rstrip("0").rstrip(".").replace(".", "")


def _append_missing_value_to_save_root(base_root, missing_value):
    tag = _file_value_tag(missing_value)
    suffix = f"_{tag}"
    if base_root.endswith(suffix):
        return base_root
    return f"{base_root}{suffix}"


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
    base_root = _append_missing_value_to_save_root(base_root, exp_args.missing_value)

    child_argv_base = sys.argv[1:]
    for arg_name in ["--sweep-ratios", "--missing-ratio", "--save-path"]:
        child_argv_base = _strip_arg(child_argv_base, arg_name, has_value=True)

    header = None
    rows = []
    tmp_dir = tempfile.mkdtemp(prefix="ReCBM_missing_sweep_")
    try:
        for ratio in ratios:
            ratio_path = os.path.join(tmp_dir, f"ratio_{_ratio_tag(ratio)}{base_ext}")
            cmd = [
                sys.executable,
                __file__,
                *child_argv_base,
                "--missing-ratio",
                str(ratio),
                "--save-path",
                ratio_path,
            ]
            pass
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
    pass


def apply_missing(c_input, exp_args, candidate_mask=None):
    if exp_args.high_conf_only:
        return corrupt_high_confidence_concepts_missing(
            c_input,
            missing_ratio=exp_args.missing_ratio,
            high_threshold=exp_args.high_threshold,
            missing_value=exp_args.missing_value,
            candidate_mask=candidate_mask,
        )

    return corrupt_concepts_missing(
        c_input,
        missing_ratio=exp_args.missing_ratio,
        missing_value=exp_args.missing_value,
        candidate_mask=candidate_mask,
    )


def main():
    common_args, remaining = parse_eval_args_common(
        "Concept missing evaluation with explicit c-state names"
    )
    set_eval_seed(common_args.seed)
    exp_args, config_remaining = parse_exp_args(remaining)
    if exp_args.sweep_ratios is not None:
        run_ratio_sweep(common_args, exp_args)
        return
    configs = build_configs_from_remaining_argv(config_remaining)

    run_refined_missing = bool(exp_args.run_refined_missing or exp_args.run_refined_protocol)

    model, datamodule, device = build_model_and_datamodule(configs, common_args.ckpt, common_args.split)
    loader = get_eval_dataloader(datamodule, common_args.split)

    buffers = {k: [] for k in [
        "y", "c",
        "c_raw", "c_raw_refined", "u_raw",
        "c_raw_missing", "c_raw_missing_refined", "u_raw_missing", "raw_mask",
        "c_raw_refined_missing", "c_raw_refined_missing_refined", "u_raw_refined_missing", "raw_refined_mask",
    ]}

    A_co_global, A_imp_global, A_exc_global = None, None, None

    for batch_idx, batch in enumerate(loader):
        if common_args.num_batches > 0 and batch_idx >= common_args.num_batches:
            break

        x, y, c, _ = unpack_batch(batch)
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

        c_raw_missing, raw_mask = apply_missing(
            c_raw,
            exp_args,
            candidate_mask=raw_candidate_mask,
        )

        u_raw_missing = build_uncertainty_for_corruption(
            u_raw,
            raw_mask,
            changed_value=exp_args.uncertainty_target,
            changed_mode=exp_args.changed_uncertainty_mode,
            unchanged_mode=exp_args.raw_unchanged_uncertainty,
            unchanged_value=exp_args.unchanged_uncertainty_value,
        )

        c_raw_missing_refined, _ = refine_concepts_from_prob(model, c_raw_missing, u_raw_missing)

        c_raw_refined_missing = torch.empty_like(c_raw_refined)
        c_raw_refined_missing_refined = torch.empty_like(c_raw_refined)
        u_raw_refined_missing = torch.empty_like(u_raw)
        raw_refined_mask = torch.zeros_like(c_raw_refined, dtype=torch.bool)

        if run_refined_missing:
            c_raw_refined_missing, raw_refined_mask = apply_missing(
                c_raw_refined,
                exp_args,
                candidate_mask=None,
            )

            u_raw_refined_missing = build_uncertainty_for_corruption(
                u_raw,
                raw_refined_mask,
                changed_value=exp_args.uncertainty_target,
                changed_mode=exp_args.changed_uncertainty_mode,
                unchanged_mode=exp_args.refined_unchanged_uncertainty,
                unchanged_value=exp_args.unchanged_uncertainty_value,
            )

            c_raw_refined_missing_refined, _ = refine_concepts_from_prob(
                model,
                c_raw_refined_missing,
                u_raw_refined_missing,
            )


        for key, value in [
            ("y", y), ("c", c),
            ("c_raw", c_raw), ("c_raw_refined", c_raw_refined), ("u_raw", u_raw),
            ("c_raw_missing", c_raw_missing),
            ("c_raw_missing_refined", c_raw_missing_refined),
            ("u_raw_missing", u_raw_missing), ("raw_mask", raw_mask),
            ("c_raw_refined_missing", c_raw_refined_missing),
            ("c_raw_refined_missing_refined", c_raw_refined_missing_refined),
            ("u_raw_refined_missing", u_raw_refined_missing),
            ("raw_refined_mask", raw_refined_mask),
        ]:
            buffers[key].append(value.detach().cpu())

    data = {k: concat_tensor_list(v) for k, v in buffers.items() if len(v) > 0}
    data["raw_mask"] = data["raw_mask"].bool()
    data["raw_refined_mask"] = data["raw_refined_mask"].bool()

    summary = {}
    summary["raw_missing_ratio_actual"] = float(data["raw_mask"].float().mean().item())
    summary["raw_missing_mask_sha256"] = mask_fingerprint(data["raw_mask"])

    if run_refined_missing:
        summary["raw_refined_missing_ratio_actual"] = float(data["raw_refined_mask"].float().mean().item())

    state_to_c = {
        "c_raw": data["c_raw"],
        "c_raw_refined": data["c_raw_refined"],
        "c_raw_missing": data["c_raw_missing"],
        "c_raw_missing_refined": data["c_raw_missing_refined"],
    }

    if run_refined_missing:
        state_to_c.update({
            "c_raw_refined_missing": data["c_raw_refined_missing"],
            "c_raw_refined_missing_refined": data["c_raw_refined_missing_refined"],
        })

    add_state_metrics(summary, model, state_to_c, data["y"], data["c"])

    add_masked_transition_rates(
        summary,
        before_state="c_raw_missing",
        after_state="c_raw_missing_refined",
        c_before=data["c_raw_missing"],
        c_after=data["c_raw_missing_refined"],
        c_gt=data["c"],
        mask=data["raw_mask"],
    )

    add_masked_transition_metrics(
        summary,
        before_state="c_raw_missing",
        after_state="c_raw_missing_refined",
        c_before=data["c_raw_missing"],
        c_after=data["c_raw_missing_refined"],
        c_gt=data["c"],
        mask=data["raw_mask"],
        reference_clean=data["c_raw"],
    )

    add_unmasked_collateral_metrics(
        summary,
        c_before=data["c_raw_missing"],
        c_after=data["c_raw_missing_refined"],
        c_gt=data["c"],
        mask=data["raw_mask"],
        prefix="c_raw_missing_to_c_raw_missing_refined",
    )

    if run_refined_missing:
        add_masked_transition_rates(
            summary,
            before_state="c_raw_refined_missing",
            after_state="c_raw_refined_missing_refined",
            c_before=data["c_raw_refined_missing"],
            c_after=data["c_raw_refined_missing_refined"],
            c_gt=data["c"],
            mask=data["raw_refined_mask"],
        )

        add_masked_transition_metrics(
            summary,
            before_state="c_raw_refined_missing",
            after_state="c_raw_refined_missing_refined",
            c_before=data["c_raw_refined_missing"],
            c_after=data["c_raw_refined_missing_refined"],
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
        "experiment": "concept_missing",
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

    # print_key_metrics(summary, experiment="concept_missing")
    save_table_tsv(summary, get_ordered_table_keys(), common_args.save_path)
    save_json(result, common_args.save_path)


if __name__ == "__main__":
    main()
