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
    full_clean_forward,
    predict_y_h1,
    predict_y_h2,
    refine_concepts_from_prob,
    build_uncertainty_for_corruption,
    concat_tensor_list,
    add_state_metrics,
    add_margin_delta_decomposition,
    set_eval_seed,
    unpack_batch,
    run_quiet_subprocess,
)
from eval_random_flip import corrupt_concepts_random_flip, parse_bool, _ratio_tag, _strip_arg


def get_table_columns():
    return [
        ("raw_flip_ratio_actual", "actual_corruption_ratio"),
        ("y_raw_h1_acc", "clean_y_acc"),
        ("y_raw_corrupted_h1_acc", "corrupted_y_acc"),
        ("y_raw_corrupted_refined_soft_h1_acc", "soft_y_acc"),
        ("y_raw_corrupted_refined_binary_h1_acc", "binary_y_acc"),
        ("y_raw_corrupted_refined_masked_only_h1_acc", "masked_only_y_acc"),
        ("c_raw_f1", "clean_c_f1"),
        ("c_raw_corrupted_f1", "corrupted_c_f1"),
        ("c_raw_corrupted_refined_soft_f1", "soft_c_f1"),
        ("c_raw_corrupted_refined_binary_f1", "binary_c_f1"),
        ("c_raw_corrupted_refined_masked_only_f1", "masked_only_c_f1"),
    ]


def save_compact_table_tsv(summary, columns, json_save_path):
    table_path = os.path.splitext(json_save_path)[0] + "_table.tsv"
    save_dir = os.path.dirname(table_path)
    if save_dir != "":
        os.makedirs(save_dir, exist_ok=True)
    headers = [header for _, header in columns]
    values = [
        "" if summary.get(key, None) is None else f"{float(summary[key]):.6f}"
        for key, _ in columns
    ]
    with open(table_path, "w", encoding="utf-8") as f:
        f.write("\t".join(headers) + "\n")
        f.write("\t".join(values) + "\n")
    print(f"[saved] {table_path}")


def parse_exp_args(remaining):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--flip-ratio", type=float, default=0.3)
    parser.add_argument("--sweep-ratios", type=str, default=None)
    parser.add_argument("--flip-mode", type=str, default="hard", choices=["invert", "hard", "swap_side"])
    parser.add_argument("--uncertainty-target", type=float, default=0.99)
    parser.add_argument("--raw-unchanged-uncertainty", type=str, default="keep", choices=["keep", "zero", "constant"])
    parser.add_argument("--unchanged-uncertainty-value", type=float, default=0.0)
    parser.add_argument("--correct-only", type=parse_bool, default=True)
    return parser.parse_known_args(remaining)


def run_ratio_sweep(common_args, exp_args):
    ratios = [float(x.strip()) for x in exp_args.sweep_ratios.split(",") if x.strip()]
    base_root, base_ext = os.path.splitext(common_args.save_path)
    if base_ext == "":
        base_ext = ".json"
    child_argv_base = sys.argv[1:]
    for arg_name in ["--sweep-ratios", "--flip-ratio", "--save-path"]:
        child_argv_base = _strip_arg(child_argv_base, arg_name, has_value=True)

    header, rows = None, []
    tmp_dir = tempfile.mkdtemp(prefix="ReCBM_task_transfer_")
    try:
        for ratio in ratios:
            ratio_path = os.path.join(tmp_dir, f"ratio_{_ratio_tag(ratio)}{base_ext}")
            cmd = [sys.executable, __file__, *child_argv_base, "--flip-ratio", str(ratio), "--save-path", ratio_path]
            run_quiet_subprocess(cmd)
            table_path = os.path.splitext(ratio_path)[0] + "_table.tsv"
            with open(table_path, "r", encoding="utf-8") as f:
                lines = [line.rstrip("\n") for line in f]
            if header is None:
                header = lines[0].split("\t")
            rows.append([str(ratio)] + lines[1].split("\t"))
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
    common_args, remaining = parse_eval_args_common("Task-transfer diagnostic for refined concepts")
    set_eval_seed(common_args.seed)
    exp_args, config_remaining = parse_exp_args(remaining)
    if exp_args.sweep_ratios is not None:
        run_ratio_sweep(common_args, exp_args)
        return
    configs = build_configs_from_remaining_argv(config_remaining)
    model, datamodule, device = build_model_and_datamodule(configs, common_args.ckpt, common_args.split)
    loader = get_eval_dataloader(datamodule, common_args.split)

    buffers = {k: [] for k in [
        "y", "c", "c_raw", "c_raw_corrupted", "c_soft", "c_binary", "c_masked_only", "raw_mask"
    ]}

    for batch_idx, batch in enumerate(loader):
        if common_args.num_batches > 0 and batch_idx >= common_args.num_batches:
            break
        x, y, c, _ = unpack_batch(batch)
        x, y, c = x.to(device), y.to(device), c.to(device).float()
        clean = full_clean_forward(model, x)
        c_raw, u_raw = clean["c_raw"], clean["u_raw"]

        candidate_mask = torch.ones_like(c_raw, dtype=torch.bool)
        if exp_args.correct_only:
            candidate_mask &= ((c_raw >= 0.5) == (c >= 0.5))
        c_corrupted, raw_mask = corrupt_concepts_random_flip(
            c_raw, flip_ratio=exp_args.flip_ratio, mode=exp_args.flip_mode, candidate_mask=candidate_mask
        )
        u_corrupted = build_uncertainty_for_corruption(
            u_raw, raw_mask, changed_value=exp_args.uncertainty_target,
            unchanged_mode=exp_args.raw_unchanged_uncertainty,
            unchanged_value=exp_args.unchanged_uncertainty_value,
        )
        c_soft, _ = refine_concepts_from_prob(model, c_corrupted, u_corrupted)
        c_binary = (c_soft >= 0.5).to(c_soft.dtype)
        c_masked_only = torch.where(raw_mask, c_soft, c_raw)

        for key, value in [
            ("y", y), ("c", c), ("c_raw", c_raw), ("c_raw_corrupted", c_corrupted),
            ("c_soft", c_soft), ("c_binary", c_binary), ("c_masked_only", c_masked_only), ("raw_mask", raw_mask),
        ]:
            buffers[key].append(value.detach().cpu())

    data = {k: concat_tensor_list(v) for k, v in buffers.items()}
    data["raw_mask"] = data["raw_mask"].bool()
    summary = {"raw_flip_ratio_actual": float(data["raw_mask"].float().mean().item())}
    state_to_c = {
        "c_raw": data["c_raw"],
        "c_raw_corrupted": data["c_raw_corrupted"],
        "c_raw_corrupted_refined_soft": data["c_soft"],
        "c_raw_corrupted_refined_binary": data["c_binary"],
        "c_raw_corrupted_refined_masked_only": data["c_masked_only"],
    }
    add_state_metrics(summary, model, state_to_c, data["y"], data["c"])

    for after_state, c_after in [
        ("c_raw_corrupted_refined_soft", data["c_soft"]),
        ("c_raw_corrupted_refined_binary", data["c_binary"]),
        ("c_raw_corrupted_refined_masked_only", data["c_masked_only"]),
    ]:
        add_margin_delta_decomposition(
            summary, model, "c_raw_corrupted", after_state,
            data["c_raw_corrupted"], c_after, data["y"], data["raw_mask"], head="h1"
        )

    result = {
        "experiment": "task_transfer_diagnostic",
        "config": {"common": vars(common_args), "exp": vars(exp_args)},
        "naming": {
            "refined_soft": "native refined probabilities",
            "refined_binary": "thresholded refined concepts fed into h1/h2",
            "refined_masked_only": "refined values only on flipped positions; unmasked positions restored to original c_raw",
        },
        "summary": summary,
    }
    save_compact_table_tsv(summary, get_table_columns(), common_args.save_path)
    save_json(result, common_args.save_path)


if __name__ == "__main__":
    main()
