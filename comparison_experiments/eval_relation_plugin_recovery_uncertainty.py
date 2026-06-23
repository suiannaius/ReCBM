import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Dict

import torch

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
for path in [PROJECT_ROOT, CURRENT_DIR]:
    if path not in sys.path:
        sys.path.insert(0, path)

from configs import get_configs
from comparison_experiments.common import output_root, relation_plugin_output_dir, resolve_device, save_json, set_seed, run_quiet_subprocess
from comparison_experiments.eval_relation_plugin_corruption import (
    base_uncertainty,
    build_baseline,
    concept_metrics,
    forward_baseline,
    get_loader,
    load_relation_model,
    refine,
    relation_matrices,
    add_relation_violation_metrics,
    add_relation_violation_gains,
    strip_arg,
    task_logits_from_prob,
    task_metrics,
)


def ratio_tag(ratio):
    return str(ratio).replace(".", "p").replace("-", "m")


def sample_subset_from_mask(mask, ratio):
    # Always consume one random tensor so all sweep ratios preserve the same RNG trajectory.
    ratio = max(0.0, min(1.0, float(ratio)))
    return mask.bool() & (torch.rand_like(mask.float()) < ratio)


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


def save_table(summary, keys, path):
    table_path = os.path.splitext(path)[0] + "_table.tsv"
    parent = os.path.dirname(table_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(table_path, "w", encoding="utf-8") as f:
        f.write("\t".join(keys) + "\n")
        f.write("\t".join(f"{float(summary[k]):.6f}" for k in keys) + "\n")
    print(f"[saved] {table_path}")


def run_sweep(args, keys):
    ratios = [float(x.strip()) for x in args.sweep_ratios.split(",") if x.strip()]
    if not ratios:
        raise ValueError("--sweep-ratios was provided but no valid ratios were parsed.")
    base_save_path = args.save_path or default_save_path(args)
    base_root, base_ext = os.path.splitext(base_save_path)
    if not base_ext:
        base_ext = ".json"
    child_argv = sys.argv[1:]
    for name in ["--sweep-ratios", "--intervention-ratio", "--save-path"]:
        child_argv = strip_arg(child_argv, name, has_value=True)
    rows = []
    ratio_results = []
    with tempfile.TemporaryDirectory(prefix="relation_plugin_recovery_sweep_") as tmp_dir:
        for ratio in ratios:
            ratio_path = os.path.join(tmp_dir, f"ratio_{ratio_tag(ratio)}{base_ext}")
            cmd = [sys.executable, __file__, *child_argv, "--intervention-ratio", str(ratio), "--save-path", ratio_path]
            # print("\n" + "=" * 100)
            print(f"[sweep] running intervention_ratio={ratio}")
            # print("=" * 100)
            run_quiet_subprocess(cmd)
            with open(os.path.splitext(ratio_path)[0] + "_table.tsv", "r", encoding="utf-8") as f:
                lines = [line.rstrip("\n") for line in f]
            rows.append([str(ratio)] + lines[1].split("\t"))
            with open(ratio_path, "r", encoding="utf-8") as f:
                result = json.load(f)
            ratio_results.append({"ratio": ratio, "runtime_seconds": result["runtime_seconds"], "summary": result["summary"]})
    table_path = f"{base_root}_sweep_table.tsv"
    os.makedirs(os.path.dirname(table_path), exist_ok=True)
    with open(table_path, "w", encoding="utf-8") as f:
        f.write("\t".join(["ratio"] + keys) + "\n")
        for row in rows:
            f.write("\t".join(row) + "\n")
    save_json({
        "experiment": SWEEP_EXPERIMENT,
        "method": args.method,
        "split": args.split,
        "corruption_ratio": args.corruption_ratio,
        "ratios": ratio_results,
    }, f"{base_root}_sweep.json")
    print(f"[saved] {table_path}")


def default_baseline_ckpt(cfgs, method, baseline_exp_name=None):
    exp_name = baseline_exp_name or cfgs.exp_name
    return os.path.join(output_root(exp_name, method), "checkpoints", "last.pt")


def build_runtime(args):
    cfgs = get_configs()
    device = resolve_device(args.device, cfgs.device)
    baseline_path = args.baseline_ckpt or default_baseline_ckpt(cfgs, args.method, args.baseline_exp_name)
    baseline_ckpt = torch.load(baseline_path, map_location="cpu")
    baseline = build_baseline(args.method, cfgs, baseline_ckpt).eval().to(device)
    relation_model = load_relation_model(cfgs, args.relation_ckpt).eval().to(device)
    loader = get_loader(cfgs, args.split)
    return cfgs, device, baseline, relation_model, loader

EXPERIMENT = "relation_plugin_recovery_uncertainty"
SWEEP_EXPERIMENT = "relation_plugin_recovery_uncertainty_sweep"
TABLE_KEYS = [
    "y_raw_h1_acc", "y_raw_refined_h1_acc", "y_raw_intervene_on_u_refined_h1_acc",
    "c_raw_f1", "c_raw_refined_f1", "c_raw_intervene_on_u_refined_f1", "raw_wrong_ratio", "eligible_wrong_ratio", "selected_wrong_ratio",
    "raw_correct_ratio", "eligible_correct_ratio", "selected_correct_ratio",
]


def run_methods(args):
    cfgs = get_configs()
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    if not methods:
        raise ValueError("--methods was provided but no valid methods were parsed.")
    valid_methods = {"cbm", "jcbm", "indcbm", "cem", "ecbm", "probcbm", "scbm"}
    invalid = [method for method in methods if method not in valid_methods]
    if invalid:
        raise ValueError(f"Unknown methods in --methods: {invalid}")
    child_argv = sys.argv[1:]
    for name in ["--methods", "--method", "--baseline-ckpt", "--save-path"]:
        child_argv = strip_arg(child_argv, name, has_value=True)
    for method in methods:
        cmd = [
            sys.executable,
            __file__,
            *child_argv,
            "--method", method,
            "--baseline-ckpt", default_baseline_ckpt(cfgs, method, args.baseline_exp_name),
        ]
        print("\n" + "=" * 100)
        print(f"[methods] running method={method}")
        print("=" * 100)
        subprocess.run(cmd, check=True)


def parse_args():
    p = argparse.ArgumentParser("Recovery uncertainty intervention for comparison baselines + plugin relation network")
    p.add_argument("--method", default=None, choices=["cbm", "jcbm", "indcbm", "cem", "ecbm", "probcbm", "scbm"])
    p.add_argument("--methods", type=str, default=None, help="Comma-separated methods to run sequentially, e.g. cbm,jcbm,indcbm,cem,probcbm,ecbm.")
    p.add_argument("--baseline-ckpt", default=None)
    p.add_argument(
        "--baseline-exp-name",
        default=None,
        help="Experiment-name folder under comparison_experiments/outputs used to resolve default baseline checkpoints. "
             "Defaults to cfgs.exp_name when omitted.",
    )
    p.add_argument("--relation-ckpt", required=True)
    p.add_argument("--split", default="test", choices=["test", "val", "validation"])
    p.add_argument("--corruption-ratio", type=float, default=0.5)
    p.add_argument("--corruption-mode", default="hard", choices=["hard", "invert", "swap_side"])
    p.add_argument("--intervention-ratio", type=float, default=0.0)
    p.add_argument("--sweep-ratios", type=str, default=None)
    p.add_argument("--base-uncertainty-mode", default="baseline", choices=["entropy", "zero", "baseline"])
    p.add_argument("--increase-uncertainty-target", type=float, default=1.0)
    p.add_argument("--decrease-uncertainty-target", type=float, default=0.0)
    p.add_argument("--wrong-low-uncertainty-threshold", type=float, default=0.2)
    p.add_argument("--correct-high-uncertainty-threshold", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--num-batches", type=int, default=-1)
    p.add_argument("--save-path", type=str, default=None)
    p.add_argument("--ecbm-task-path", default="concept_only", choices=["concept_only", "gradient_inference"])
    p.add_argument("--ecbm-inference-lr-c", type=float, default=0.1)
    p.add_argument("--ecbm-inference-lr-y", type=float, default=0.1)
    p.add_argument("--ecbm-inference-lambda-xy", type=float, default=1.0)
    p.add_argument("--ecbm-inference-lambda-xc", type=float, default=1.0)
    p.add_argument("--ecbm-inference-lambda-cy", type=float, default=0.01)
    p.add_argument("--ecbm-inference-patience", type=int, default=10)
    p.add_argument("--ecbm-inference-delta", type=float, default=1.0)
    args, _ = p.parse_known_args()
    if args.methods is None and args.method is None:
        p.error("one of --method or --methods is required")
    return args


def default_save_path(args):
    cfgs = get_configs()
    output_exp_name = args.baseline_exp_name or cfgs.exp_name
    root = output_root(output_exp_name, args.method)
    return os.path.join(relation_plugin_output_dir(root, "recovery_uncertainty"), "relation_plugin_recovery_uncertainty.json")


def main():
    start = time.perf_counter()
    args = parse_args()
    if args.methods is not None:
        run_methods(args)
        return
    set_seed(args.seed)
    if args.sweep_ratios is not None:
        run_sweep(args, TABLE_KEYS)
        return
    _, device, baseline, relation_model, loader = build_runtime(args)
    buffers: Dict[str, list] = {k: [] for k in [
        "y", "c", "raw", "raw_refined", "intervened_refined", "raw_wrong_mask", "raw_correct_mask", "eligible_wrong_mask", "eligible_correct_mask",
        "selected_wrong_mask", "selected_correct_mask", "y_raw", "y_raw_refined", "y_intervened_refined",
    ]}
    for batch_idx, batch in enumerate(loader):
        if args.num_batches > 0 and batch_idx >= args.num_batches:
            break
        x, y, c = batch[:3]
        x, y, c = x.to(device), y.to(device), c.float().to(device)
        with torch.no_grad():
            out = forward_baseline(baseline, args.method, x, c)
            clean = out["c_prob"]
            u_raw = base_uncertainty(out, clean, args.base_uncertainty_mode)
            clean_correct_mask = (clean >= 0.5) == (c >= 0.5)
            clean_wrong_mask = ~clean_correct_mask
            wrong_recovery_candidate_mask = clean_correct_mask & (u_raw <= args.wrong_low_uncertainty_threshold)
            correct_recovery_candidate_mask = clean_wrong_mask & (u_raw >= args.correct_high_uncertainty_threshold)
            wrong_recovery_corruption_mask = sample_subset_from_mask(wrong_recovery_candidate_mask, args.corruption_ratio)
            correct_recovery_corruption_mask = sample_subset_from_mask(correct_recovery_candidate_mask, args.corruption_ratio)
            corruption_mask = wrong_recovery_corruption_mask | correct_recovery_corruption_mask
            raw = corrupt_for_recovery(clean, corruption_mask, args.corruption_mode)
            raw_refined = refine(relation_model, raw, u_raw)
            raw_wrong_mask = (raw >= 0.5) != (c >= 0.5)
            raw_correct_mask = ~raw_wrong_mask
            eligible_wrong_mask = corruption_mask & raw_wrong_mask
            eligible_correct_mask = corruption_mask & raw_correct_mask
            selected_wrong_mask = sample_subset_from_mask(eligible_wrong_mask, args.intervention_ratio)
            selected_correct_mask = sample_subset_from_mask(eligible_correct_mask, args.intervention_ratio)
            u_intervened = u_raw.clone()
            u_intervened[selected_wrong_mask] = args.increase_uncertainty_target
            u_intervened[selected_correct_mask] = args.decrease_uncertainty_target
            intervened_refined = refine(relation_model, raw, u_intervened)
        external_state_mask = torch.ones_like(raw, dtype=torch.bool) if args.method == "probcbm" else None
        y_raw = task_logits_from_prob(baseline, args.method, raw, x=x, c_true=c, out=out, replace_mask=external_state_mask, args=args)
        y_raw_refined = task_logits_from_prob(baseline, args.method, raw_refined, x=x, c_true=c, out=out, replace_mask=external_state_mask, args=args)
        y_intervened_refined = task_logits_from_prob(baseline, args.method, intervened_refined, x=x, c_true=c, out=out, replace_mask=external_state_mask, args=args)
        for k, v in [
            ("y", y), ("c", c), ("raw", raw), ("raw_refined", raw_refined), ("intervened_refined", intervened_refined),
            ("raw_wrong_mask", raw_wrong_mask), ("raw_correct_mask", raw_correct_mask), ("eligible_wrong_mask", eligible_wrong_mask),
            ("eligible_correct_mask", eligible_correct_mask), ("selected_wrong_mask", selected_wrong_mask), ("selected_correct_mask", selected_correct_mask),
            ("y_raw", y_raw), ("y_raw_refined", y_raw_refined), ("y_intervened_refined", y_intervened_refined),
        ]:
            buffers[k].append(v.detach().cpu())
    d = {k: torch.cat(v, dim=0) for k, v in buffers.items()}
    for k in ["raw_wrong_mask", "raw_correct_mask", "eligible_wrong_mask", "eligible_correct_mask", "selected_wrong_mask", "selected_correct_mask"]:
        d[k] = d[k].bool()
    summary = {}
    for prefix, cprob, logits in [
        ("raw", d["raw"], d["y_raw"]),
        ("raw_refined", d["raw_refined"], d["y_raw_refined"]),
        ("raw_intervene_on_u_refined", d["intervened_refined"], d["y_intervened_refined"]),
    ]:
        c_acc, c_f1 = concept_metrics(cprob, d["c"])
        y_acc, y_f1 = task_metrics(logits, d["y"])
        summary[f"c_{prefix}_acc"] = c_acc
        summary[f"c_{prefix}_f1"] = c_f1
        summary[f"y_{prefix}_h1_acc"] = y_acc
        summary[f"y_{prefix}_h1_f1"] = y_f1
    summary.update({
        "raw_wrong_ratio": float(d["raw_wrong_mask"].float().mean().item()),
        "eligible_wrong_ratio": float(d["eligible_wrong_mask"].float().mean().item()),
        "selected_wrong_ratio": float(d["selected_wrong_mask"].float().mean().item()),
        "raw_correct_ratio": float(d["raw_correct_mask"].float().mean().item()),
        "eligible_correct_ratio": float(d["eligible_correct_mask"].float().mean().item()),
        "selected_correct_ratio": float(d["selected_correct_mask"].float().mean().item()),
    })
    A_co, A_imp, A_exc = relation_matrices(relation_model)
    for state, c_prob in [
        ("c_raw", d["raw"]),
        ("c_raw_refined", d["raw_refined"]),
        ("c_raw_intervene_on_u_refined", d["intervened_refined"]),
    ]:
        add_relation_violation_metrics(summary, state, c_prob, A_co, A_imp, A_exc)
    add_relation_violation_gains(summary, "c_raw", "c_raw_refined")
    add_relation_violation_gains(summary, "c_raw", "c_raw_intervene_on_u_refined")
    if args.save_path is None:
        args.save_path = default_save_path(args)
    result = {"experiment": EXPERIMENT, "method": args.method, "split": args.split, "corruption_ratio": args.corruption_ratio, "intervention_ratio": args.intervention_ratio, "runtime_seconds": time.perf_counter() - start, "summary": summary}
    save_table(summary, TABLE_KEYS, args.save_path)
    save_json(result, args.save_path)


if __name__ == "__main__":
    main()
