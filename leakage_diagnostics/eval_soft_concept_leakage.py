import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from configs import get_configs
from data import get_datamodules
from metrics import compute_concept_metric, compute_task_metric
from models.crf import ReCBM

from comparison_experiments.common import (
    output_root,
    resolve_device,
    save_json,
    set_seed,
)
from comparison_experiments.eval_relation_plugin_corruption import (
    base_uncertainty,
    build_baseline,
    corrupt,
    default_baseline_ckpt,
    entropy_uncertainty,
    forward_baseline,
    load_relation_model,
    task_logits_from_prob,
)


VALID_METHODS = ["recbm", "cbm", "jcbm", "indcbm", "cem", "probcbm", "ecbm"]
METHOD_DISPLAY_NAMES = {
    "recbm": "ReCBM",
    "cbm": "CBM",
    "jcbm": "jCBM",
    "indcbm": "indCBM",
    "cem": "CEM",
    "probcbm": "ProbCBM",
    "ecbm": "ECBM",
}


def parse_args():
    p = argparse.ArgumentParser(
        "Diagnose whether task heads rely on soft concept geometry beyond binary concept semantics."
    )
    p.add_argument("--method", default=None, choices=VALID_METHODS)
    p.add_argument(
        "--methods",
        default=None,
        help="Comma-separated methods, or 'all'. Methods: recbm,cbm,jcbm,indcbm,cem,probcbm,ecbm.",
    )
    p.add_argument("--baseline-ckpt", default=None)
    p.add_argument(
        "--baseline-exp-name",
        default=None,
        help="Folder under comparison_experiments/outputs for baseline checkpoints. Defaults to cfgs.exp_name.",
    )
    p.add_argument(
        "--recbm-ckpt",
        "--ckpt",
        dest="recbm_ckpt",
        default=None,
        help="ReCBM checkpoint. Defaults to checkpoints/<exp_name>/last.ckpt for method=recbm.",
    )
    p.add_argument(
        "--relation-ckpt",
        default=None,
        help="ReCBM checkpoint whose relation network is used as the frozen plugin. "
             "Defaults to --recbm-ckpt, then checkpoints/<exp_name>/last.ckpt.",
    )
    p.add_argument("--split", default="test", choices=["test", "val", "validation"])
    p.add_argument("--num-batches", type=int, default=-1)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-dir", default=None)
    p.add_argument("--save-path", default=None, help="Only for a single method and no sweep.")

    p.add_argument("--corruption", default="none", choices=["none", "hard_flip", "invert_flip", "missing"])
    p.add_argument("--corruption-ratio", type=float, default=0.0)
    p.add_argument("--sweep-ratios", type=str, default=None)
    p.add_argument("--missing-value", type=float, default=0.5)
    p.add_argument("--uncertainty-target", type=float, default=0.95)
    p.add_argument(
        "--base-uncertainty-mode",
        default="baseline",
        choices=["entropy", "zero", "baseline"],
        help="For comparison methods: use native uncertainty if available, otherwise entropy.",
    )
    p.add_argument(
        "--raw-unchanged-uncertainty",
        default="keep",
        choices=["keep", "zero", "constant"],
        help="Uncertainty assigned to uncorrupted entries before relation refinement.",
    )
    p.add_argument("--unchanged-uncertainty-value", type=float, default=0.0)

    # Official ECBM GradientInference compatibility, passed through to imported helper.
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


def parse_methods(args) -> List[str]:
    if args.methods is None:
        return [args.method]
    if args.methods.strip().lower() == "all":
        return list(VALID_METHODS)
    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]
    invalid = [m for m in methods if m not in VALID_METHODS]
    if invalid:
        raise ValueError(f"Unknown methods: {invalid}. Valid methods: {VALID_METHODS}")
    return methods


def strip_arg(argv: List[str], name: str, has_value: bool = True) -> List[str]:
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


def ratio_tag(ratio: float) -> str:
    return str(ratio).replace(".", "p").replace("-", "m")


def mode_name(corruption: str) -> str:
    if corruption == "none":
        return "clean"
    if corruption in {"hard_flip", "invert_flip"}:
        return "corrupted"
    if corruption == "missing":
        return "missing"
    raise ValueError(corruption)


def default_recbm_ckpt(cfgs) -> str:
    return os.path.join("checkpoints", cfgs.exp_name, "last.ckpt")


def default_relation_ckpt(cfgs, args) -> str:
    return args.relation_ckpt or args.recbm_ckpt or default_recbm_ckpt(cfgs)


def default_save_dir(cfgs, method: str, args) -> str:
    root = args.save_dir or os.path.join("leakage_diagnostics", "results")
    experiment = args.corruption if args.corruption != "none" else "zero_corruption"
    return os.path.join(root, cfgs.exp_name, method, experiment)


def default_save_path(cfgs, method: str, args) -> str:
    if args.save_path is not None:
        return args.save_path
    return os.path.join(default_save_dir(cfgs, method, args), f"{method}_soft_concept_leakage.json")


def ensure_parent(path: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def get_loader(cfgs, split: str):
    dm = get_datamodules(cfgs)
    if split in {"val", "validation"}:
        dm.setup("fit")
        return dm.val_dataloader()
    try:
        dm.setup("test")
        return dm.test_dataloader()
    except Exception:
        dm.setup("fit")
        return dm.val_dataloader()


def concat(buffers: Dict[str, List[torch.Tensor]]) -> Dict[str, torch.Tensor]:
    out = {}
    for key, values in buffers.items():
        if not values:
            raise ValueError(f"No values collected for key={key}")
        out[key] = torch.cat(values, dim=0)
    return out


def concept_metrics(c_prob, c_true) -> Tuple[float, float]:
    acc, f1 = compute_concept_metric(c_prob, c_true)
    return float(acc), float(f1)


def task_metrics(logits, y_true) -> Tuple[float, float]:
    acc, f1 = compute_task_metric(torch.softmax(logits, dim=1), y_true)
    return float(acc), float(f1)


def add_state_metrics(summary: Dict[str, float], prefix: str, c_prob, logits, c_true, y_true):
    c_acc, c_f1 = concept_metrics(c_prob, c_true)
    y_acc, y_f1 = task_metrics(logits, y_true)
    summary[f"{prefix}_c_acc"] = c_acc
    summary[f"{prefix}_c_f1"] = c_f1
    summary[f"{prefix}_y_acc"] = y_acc
    summary[f"{prefix}_y_f1"] = y_f1


def add_delta_metrics(summary: Dict[str, float], before_name: str, after_name: str, c_before, c_after, logits_before, logits_after, y_true, mask):
    delta = (c_after - c_before).abs()
    summary[f"{before_name}_to_{after_name}_c_l1_mean"] = float(delta.mean().item())
    summary[f"{before_name}_to_{after_name}_c_l1_max"] = float(delta.max().item())
    summary[f"{before_name}_to_{after_name}_c_binary_flip_rate"] = float(((c_before >= 0.5) != (c_after >= 0.5)).float().mean().item())
    if mask.any():
        summary[f"{before_name}_to_{after_name}_masked_c_l1_mean"] = float(delta[mask].mean().item())
    else:
        summary[f"{before_name}_to_{after_name}_masked_c_l1_mean"] = 0.0
    unmasked = ~mask
    if unmasked.any():
        summary[f"{before_name}_to_{after_name}_unmasked_c_l1_mean"] = float(delta[unmasked].mean().item())
    else:
        summary[f"{before_name}_to_{after_name}_unmasked_c_l1_mean"] = 0.0

    pred_before = logits_before.argmax(dim=1)
    pred_after = logits_after.argmax(dim=1)
    y_true = y_true.long()
    summary[f"{before_name}_to_{after_name}_y_prediction_change_rate"] = float((pred_before != pred_after).float().mean().item())
    summary[f"{before_name}_to_{after_name}_y_correct_to_wrong_rate"] = float(((pred_before == y_true) & (pred_after != y_true)).float().mean().item())
    summary[f"{before_name}_to_{after_name}_y_wrong_to_correct_rate"] = float(((pred_before != y_true) & (pred_after == y_true)).float().mean().item())


def margin_values(logits: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    y_true = y_true.to(logits.device).long()
    true_logits = logits.gather(1, y_true.unsqueeze(1)).squeeze(1)
    other_logits = logits.clone()
    other_logits.scatter_(1, y_true.unsqueeze(1), float("-inf"))
    return true_logits - other_logits.max(dim=1).values


def add_margin_metrics(summary: Dict[str, float], prefix: str, logits, y_true):
    margins = margin_values(logits, y_true)
    summary[f"{prefix}_y_margin_mean"] = float(margins.mean().item())
    summary[f"{prefix}_y_margin_positive_rate"] = float((margins > 0).float().mean().item())


def relation_violation_metrics(c_prob, A_co, A_imp, A_exc, threshold=0.5):
    p = c_prob.detach().cpu()
    imp_mask = (A_imp > threshold).float()
    co_mask = (A_co > threshold).float()
    exc_mask = (A_exc > threshold).float()

    v_imp = F.relu(p.unsqueeze(2) - p.unsqueeze(1))
    v_co = (p.unsqueeze(2) - p.unsqueeze(1)).abs()
    v_exc = F.relu(p.unsqueeze(2) + p.unsqueeze(1) - 1.0)
    bsz = p.shape[0]
    return {
        "imp_violation": float(((v_imp * imp_mask.unsqueeze(0)).sum() / (imp_mask.sum() * bsz + 1e-8)).item()),
        "co_violation": float(((v_co * co_mask.unsqueeze(0)).sum() / (co_mask.sum() * bsz + 1e-8)).item()),
        "exc_violation": float(((v_exc * exc_mask.unsqueeze(0)).sum() / (exc_mask.sum() * bsz + 1e-8)).item()),
    }


def add_relation_metrics(summary, prefix, c_prob, A_co, A_imp, A_exc):
    for name, value in relation_violation_metrics(c_prob, A_co, A_imp, A_exc).items():
        summary[f"{prefix}_{name}"] = value


def apply_corruption(c_prob: torch.Tensor, args):
    if args.corruption == "none":
        mask = torch.zeros_like(c_prob, dtype=torch.bool)
        return c_prob.clone(), mask
    return corrupt(c_prob, args.corruption, args.corruption_ratio, args.missing_value)


def uncertainty_after_corruption(u_base: torch.Tensor, mask: torch.Tensor, args):
    if args.raw_unchanged_uncertainty == "keep":
        u = u_base.clone()
    elif args.raw_unchanged_uncertainty == "zero":
        u = torch.zeros_like(u_base)
    elif args.raw_unchanged_uncertainty == "constant":
        u = torch.full_like(u_base, float(args.unchanged_uncertainty_value))
    else:
        raise ValueError(args.raw_unchanged_uncertainty)
    u[mask] = float(args.uncertainty_target)
    return u.clamp(0.0, 1.0)


def load_recbm_model(cfgs, ckpt_path: str, device):
    model = ReCBM(cfgs)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[recbm load] path={ckpt_path} missing={len(missing)}, unexpected={len(unexpected)}")
    return model.eval().to(device)


@torch.no_grad()
def collect_recbm(cfgs, args, device, method: str):
    ckpt_path = args.recbm_ckpt or default_recbm_ckpt(cfgs)
    model = load_recbm_model(cfgs, ckpt_path, device)
    loader = get_loader(cfgs, args.split)

    buffers = {k: [] for k in ["y", "c", "clean", "base", "refined_soft", "refined_binary", "refined_masked_only", "mask", "y_clean", "y_base", "y_refined_soft", "y_refined_binary", "y_refined_masked_only"]}
    for batch_idx, (x, y, c) in enumerate(loader):
        if args.num_batches > 0 and batch_idx >= args.num_batches:
            break
        x, y, c = x.to(device), y.to(device), c.float().to(device)
        alpha, beta, clean, u_raw = model.extract_raw_concepts(x)
        base, mask = apply_corruption(clean, args)
        u_base = uncertainty_after_corruption(u_raw, mask, args)
        refined_soft, _ = model.refine_concepts(base, u_base)
        refined_binary = (refined_soft >= 0.5).float()
        refined_masked_only = torch.where(mask, refined_soft, clean)

        values = {
            "y": y,
            "c": c,
            "clean": clean,
            "base": base,
            "refined_soft": refined_soft,
            "refined_binary": refined_binary,
            "refined_masked_only": refined_masked_only,
            "mask": mask,
            "y_clean": model.task_head_raw(clean),
            "y_base": model.task_head_raw(base),
            "y_refined_soft": model.task_head_raw(refined_soft),
            "y_refined_binary": model.task_head_raw(refined_binary),
            "y_refined_masked_only": model.task_head_raw(refined_masked_only),
        }
        for key, value in values.items():
            buffers[key].append(value.detach().cpu())

    A_co, A_imp, A_exc = model.concept_relation_net.get_A()
    return concat(buffers), (A_co.detach().cpu(), A_imp.detach().cpu(), A_exc.detach().cpu()), {
        "model_kind": "recbm",
        "recbm_ckpt": ckpt_path,
    }


@torch.no_grad()
def collect_comparison(cfgs, args, device, method: str):
    baseline_path = args.baseline_ckpt or default_baseline_ckpt(cfgs, method, args.baseline_exp_name)
    baseline_ckpt = torch.load(baseline_path, map_location="cpu")
    baseline = build_baseline(method, cfgs, baseline_ckpt).eval().to(device)

    relation_path = default_relation_ckpt(cfgs, args)
    relation_model = load_relation_model(cfgs, relation_path).eval().to(device)
    loader = get_loader(cfgs, args.split)

    buffers = {k: [] for k in ["y", "c", "clean", "base", "refined_soft", "refined_binary", "refined_masked_only", "mask", "y_clean", "y_base", "y_refined_soft", "y_refined_binary", "y_refined_masked_only"]}
    for batch_idx, (x, y, c) in enumerate(loader):
        if args.num_batches > 0 and batch_idx >= args.num_batches:
            break
        x, y, c = x.to(device), y.to(device), c.float().to(device)
        out = forward_baseline(baseline, method, x, c)
        clean = out["c_prob"]
        base, mask = apply_corruption(clean, args)
        clean_uncertainty = base_uncertainty(out, clean, args.base_uncertainty_mode)
        u_base = uncertainty_after_corruption(clean_uncertainty, mask, args)
        refined_soft = relation_model.concept_relation_net(base, u_base)["p_refined"]
        refined_binary = (refined_soft >= 0.5).float()
        refined_masked_only = torch.where(mask, refined_soft, clean)

        # For ProbCBM, the imported helper needs the native forward output and
        # a replacement mask when a supplied concept state differs from native embeddings.
        replace_all = torch.ones_like(clean, dtype=torch.bool) if method == "probcbm" else None
        replace_masked = mask if method == "probcbm" else None
        values = {
            "y": y,
            "c": c,
            "clean": clean,
            "base": base,
            "refined_soft": refined_soft,
            "refined_binary": refined_binary,
            "refined_masked_only": refined_masked_only,
            "mask": mask,
            "y_clean": task_logits_from_prob(baseline, method, clean, x=x, c_true=c, out=out, replace_mask=None, args=args),
            "y_base": task_logits_from_prob(baseline, method, base, x=x, c_true=c, out=out, replace_mask=replace_masked, args=args),
            "y_refined_soft": task_logits_from_prob(baseline, method, refined_soft, x=x, c_true=c, out=out, replace_mask=replace_all, args=args),
            "y_refined_binary": task_logits_from_prob(baseline, method, refined_binary, x=x, c_true=c, out=out, replace_mask=replace_all, args=args),
            "y_refined_masked_only": task_logits_from_prob(baseline, method, refined_masked_only, x=x, c_true=c, out=out, replace_mask=replace_masked, args=args),
        }
        for key, value in values.items():
            buffers[key].append(value.detach().cpu())

    A_co, A_imp, A_exc = relation_model.concept_relation_net.get_A()
    return concat(buffers), (A_co.detach().cpu(), A_imp.detach().cpu(), A_exc.detach().cpu()), {
        "model_kind": "comparison_with_frozen_relation_plugin",
        "baseline_ckpt": baseline_path,
        "relation_ckpt": relation_path,
        "base_uncertainty_mode": args.base_uncertainty_mode,
    }


def summarize(data, relation_mats, method: str, args) -> Dict:
    mask = data["mask"].bool()
    A_co, A_imp, A_exc = relation_mats
    summary: Dict[str, float] = {
        "actual_corruption_ratio": float(mask.float().mean().item()),
        "n_samples": float(data["y"].shape[0]),
        "n_concept_entries": float(data["clean"].numel()),
    }
    for state, y_key in [
        ("clean", "y_clean"),
        ("base", "y_base"),
        ("refined_soft", "y_refined_soft"),
        ("refined_binary", "y_refined_binary"),
        ("refined_masked_only", "y_refined_masked_only"),
    ]:
        add_state_metrics(summary, state, data[state], data[y_key], data["c"], data["y"])
        add_margin_metrics(summary, state, data[y_key], data["y"])
        add_relation_metrics(summary, state, data[state], A_co, A_imp, A_exc)

    for state in ["refined_soft", "refined_binary", "refined_masked_only"]:
        add_delta_metrics(
            summary,
            "base",
            state,
            data["base"],
            data[state],
            data["y_base"],
            data[f"y_{state}"],
            data["y"],
            mask,
        )
        summary[f"base_to_{state}_c_f1_delta"] = summary[f"{state}_c_f1"] - summary["base_c_f1"]
        summary[f"base_to_{state}_task_acc_delta"] = summary[f"{state}_y_acc"] - summary["base_y_acc"]
        summary[f"base_to_{state}_concept_acc_delta"] = summary[f"{state}_c_acc"] - summary["base_c_acc"]
        summary[f"base_to_{state}_relation_violation_delta_sum"] = (
            (summary[f"{state}_imp_violation"] + summary[f"{state}_co_violation"] + summary[f"{state}_exc_violation"])
            - (summary["base_imp_violation"] + summary["base_co_violation"] + summary["base_exc_violation"])
        )

    # A compact leakage-suspicion score: task loss per tiny binary-concept change.
    # This is only a diagnostic ranking number, not a proof of leakage.
    task_drop = max(0.0, summary["base_y_acc"] - summary["refined_soft_y_acc"])
    concept_binary_flip = summary["base_to_refined_soft_c_binary_flip_rate"]
    concept_l1 = summary["base_to_refined_soft_c_l1_mean"]
    summary["soft_leakage_probe_task_drop"] = task_drop
    summary["soft_leakage_probe_score_vs_binary_flip"] = float(task_drop / (concept_binary_flip + 1e-6))
    summary["soft_leakage_probe_score_vs_l1"] = float(task_drop / (concept_l1 + 1e-6))
    return summary


def ordered_keys() -> List[str]:
    return [
        "actual_corruption_ratio",
        "clean_c_f1",
        "base_c_f1",
        "refined_soft_c_f1",
        "refined_binary_c_f1",
        "clean_y_acc",
        "base_y_acc",
        "refined_soft_y_acc",
        "refined_binary_y_acc",
        "base_to_refined_soft_c_f1_delta",
        "base_to_refined_binary_c_f1_delta",
        "base_to_refined_soft_task_acc_delta",
        "base_to_refined_binary_task_acc_delta",
    ]


def save_table(summary: Dict, path: str):
    table_path = os.path.splitext(path)[0] + "_table.tsv"
    ensure_parent(table_path)
    keys = ordered_keys()
    with open(table_path, "w", encoding="utf-8") as f:
        f.write("\t".join(keys) + "\n")
        f.write("\t".join(f"{float(summary.get(k, 0.0)):.6f}" for k in keys) + "\n")
    print(f"[saved] {table_path}")
    return table_path


def run_one_method(cfgs, args, method: str, save_path: Optional[str] = None):
    start = time.perf_counter()
    device = resolve_device(args.device, cfgs.device)
    if method == "recbm":
        data, relation_mats, metadata = collect_recbm(cfgs, args, device, method)
    else:
        data, relation_mats, metadata = collect_comparison(cfgs, args, device, method)
    summary = summarize(data, relation_mats, method, args)
    result = {
        "experiment": "soft_concept_leakage_diagnostic",
        "method": method,
        "exp_name": cfgs.exp_name,
        "dataset": cfgs.data.dataset,
        "split": args.split,
        "corruption": args.corruption,
        "corruption_ratio": args.corruption_ratio,
        "runtime_seconds": time.perf_counter() - start,
        "metadata": metadata,
        "naming": {
            "clean": "original model concept state",
            "base": "clean if corruption=none; otherwise corrupted/missing concept state before relation refinement",
            "refined_soft": "relation module output probabilities",
            "refined_binary": "thresholded relation output fed to the same task head",
            "refined_masked_only": "relation output only on corrupted positions; unmasked positions restored to clean concepts",
            "soft_leakage_probe_score": "diagnostic ranking only: task drop divided by small concept-state change",
        },
        "summary": summary,
    }
    path = save_path or default_save_path(cfgs, method, args)
    ensure_parent(path)
    save_json(result, path)
    save_table(summary, path)
    return path, summary


def run_sweep_for_method(args, cfgs, method: str):
    ratios = [float(x.strip()) for x in args.sweep_ratios.split(",") if x.strip()]
    if not ratios:
        raise ValueError("--sweep-ratios provided but no ratios parsed")
    save_dir = default_save_dir(cfgs, method, args)
    os.makedirs(save_dir, exist_ok=True)
    rows = []
    header = None
    ratio_results = []

    # Avoid recursive multi-method/sweep parsing by spawning this same script
    # once per ratio and reading the produced one-row table.
    child_argv = sys.argv[1:]
    for name in ["--methods", "--method", "--sweep-ratios", "--corruption-ratio", "--save-path"]:
        child_argv = strip_arg(child_argv, name, has_value=True)

    with tempfile.TemporaryDirectory(prefix=f"soft_leakage_{method}_") as tmp_dir:
        for ratio in ratios:
            ratio_path = os.path.join(tmp_dir, f"ratio_{ratio_tag(ratio)}.json")
            cmd = [
                sys.executable,
                __file__,
                *child_argv,
                "--method", method,
                "--corruption-ratio", str(ratio),
                "--save-path", ratio_path,
            ]
            print(f"[sweep] method={method} ratio={ratio}")
            subprocess.run(cmd, check=True)
            table_path = os.path.splitext(ratio_path)[0] + "_table.tsv"
            with open(table_path, "r", encoding="utf-8") as f:
                lines = [line.rstrip("\n") for line in f]
            if header is None:
                header = lines[0].split("\t")
            rows.append([str(ratio)] + lines[1].split("\t"))
            with open(ratio_path, "r", encoding="utf-8") as f:
                ratio_results.append({"ratio": ratio, "result": json.load(f)})

    sweep_table = os.path.join(save_dir, f"{method}_soft_concept_leakage_sweep_table.tsv")
    with open(sweep_table, "w", encoding="utf-8") as f:
        f.write("\t".join(["ratio"] + header) + "\n")
        for row in rows:
            f.write("\t".join(row) + "\n")
    sweep_json = os.path.join(save_dir, f"{method}_soft_concept_leakage_sweep.json")
    save_json({
        "experiment": "soft_concept_leakage_diagnostic_sweep",
        "method": method,
        "exp_name": cfgs.exp_name,
        "dataset": cfgs.data.dataset,
        "split": args.split,
        "corruption": args.corruption,
        "ratios": [
            {
                "ratio": item["ratio"],
                "summary": item["result"]["summary"],
                "metadata": item["result"]["metadata"],
            }
            for item in ratio_results
        ],
    }, sweep_json)
    print(f"[saved] {sweep_table}")
    return sweep_json


def write_combined_index(cfgs, args, outputs: Dict[str, str]):
    root = args.save_dir or os.path.join("leakage_diagnostics", "results")
    path = os.path.join(root, cfgs.exp_name, "soft_concept_leakage_index.json")
    ensure_parent(path)
    save_json({
        "experiment": "soft_concept_leakage_diagnostic_index",
        "exp_name": cfgs.exp_name,
        "dataset": cfgs.data.dataset,
        "outputs": outputs,
    }, path)


def combined_summary_path(cfgs, args) -> str:
    root = args.save_dir or os.path.join("leakage_diagnostics", "results")
    experiment = args.corruption if args.corruption != "none" else "zero_corruption"
    return os.path.join(root, cfgs.exp_name, experiment, "soft_concept_leakage_summary_table.tsv")


def table_path_from_output(output_path: str) -> str:
    return os.path.splitext(output_path)[0] + "_table.tsv"


def write_combined_summary_table(cfgs, args, outputs: Dict[str, str]):
    path = combined_summary_path(cfgs, args)
    ensure_parent(path)
    header = None
    rows = []
    for method in VALID_METHODS:
        output_path = outputs.get(method)
        if output_path is None:
            continue
        table_path = table_path_from_output(output_path)
        with open(table_path, "r", encoding="utf-8") as f:
            lines = [line.rstrip("\n") for line in f if line.strip()]
        if not lines:
            continue
        table_header = lines[0].split("\t")
        if header is None:
            header = table_header
        elif table_header != header:
            raise ValueError(f"Cannot combine tables with different headers: {table_path}")
        display_name = METHOD_DISPLAY_NAMES.get(method, method)
        for line in lines[1:]:
            rows.append([display_name] + line.split("\t"))

    if header is None:
        return None
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(["method"] + header) + "\n")
        for row in rows:
            f.write("\t".join(row) + "\n")
    print(f"[saved] {path}")
    return path


def main():
    args = parse_args()
    cfgs = get_configs()
    set_seed(args.seed)
    methods = parse_methods(args)
    outputs = {}
    for method in methods:
        if args.sweep_ratios is not None:
            outputs[method] = run_sweep_for_method(args, cfgs, method)
        else:
            path, _ = run_one_method(cfgs, args, method)
            outputs[method] = path
    if len(methods) > 1:
        write_combined_summary_table(cfgs, args, outputs)
        write_combined_index(cfgs, args, outputs)


if __name__ == "__main__":
    main()
