import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import json
import argparse
import subprocess
import hashlib
from typing import Dict, Any, List, Optional, Tuple

import torch
import torch.nn.functional as F

from models.crf import ReCBM
from configs import get_configs
from data import get_datamodules
from metrics import compute_concept_metric, compute_task_metric


def mask_fingerprint(mask: torch.Tensor) -> str:
    """Stable fingerprint used to verify paired corruption masks."""
    mask_cpu = mask.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    digest = hashlib.sha256()
    digest.update(str(tuple(mask_cpu.shape)).encode("utf-8"))
    digest.update(mask_cpu.numpy().tobytes())
    return digest.hexdigest()


# =============================================================================
# Common setup
# =============================================================================

def parse_eval_args_common(description: str):
    parser = argparse.ArgumentParser(description=description, add_help=True)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--split", type=str, default="val", choices=["test", "val", "validation"])
    parser.add_argument("--num-batches", type=int, default=-1)
    parser.add_argument("--save-path", type=str, default=None)
    parser.add_argument("--relation-threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)

    args, remaining = parser.parse_known_args()

    if args.dataset is not None:
        if "--configs" not in remaining:
            remaining = ["--configs", f"configs/{args.dataset}.yaml"] + remaining
        if args.ckpt is None:
            if args.exp_name is None:
                raise ValueError("When --dataset is provided and --ckpt is omitted, --exp-name is required.")
            args.ckpt = f"checkpoints/{args.exp_name}/last.pt"
        if args.save_path is None:
            result_group = args.exp_name if args.exp_name is not None else args.dataset
            script_name = os.path.splitext(os.path.basename(sys.argv[0]))[0]
            save_name = script_name.replace("eval_", "")
            args.save_path = f"eval_results/{result_group}/{save_name}.json"

    if args.ckpt is None:
        raise ValueError("Missing checkpoint path. Provide --ckpt or --dataset with --exp-name.")
    if args.save_path is None:
        raise ValueError("Missing save path. Provide --save-path or --dataset.")
    return args, remaining


def set_eval_seed(seed: int):
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def build_configs_from_remaining_argv(remaining_argv: List[str]):
    if len(remaining_argv) % 2 != 0:
        raise ValueError(
            "Invalid remaining config arguments. Expected key-value pairs, but got an odd-length list:\n"
            f"{remaining_argv}\n"
            "This usually means an eval-only flag was not registered in parse_exp_args(), "
            "or a config option is missing its value."
        )

    old_argv = sys.argv[:]
    try:
        sys.argv = [sys.argv[0]] + remaining_argv
        configs = get_configs()
    finally:
        sys.argv = old_argv
    return configs


def resolve_device(device_cfg):
    if torch.cuda.is_available():
        if isinstance(device_cfg, int):
            return torch.device(f"cuda:{device_cfg}")
        if isinstance(device_cfg, str):
            if device_cfg.startswith("cuda"):
                return torch.device(device_cfg)
            if device_cfg.isdigit():
                return torch.device(f"cuda:{device_cfg}")
        return torch.device("cuda:0")
    return torch.device("cpu")


def build_model_and_datamodule(configs, ckpt_path: str, split: str = "test"):
    model = ReCBM(configs)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    pass
    if len(missing) > 0:
        pass

    datamodule = get_datamodules(configs)
    if split in ["val", "validation"]:
        datamodule.setup(stage="fit")
    else:
        try:
            datamodule.setup(stage="test")
        except Exception:
            datamodule.setup(stage="fit")

    device = resolve_device(configs.device)
    model.eval().to(device)
    return model, datamodule, device


def get_eval_dataloader(datamodule, split: str = "test"):
    if split == "test":
        return datamodule.test_dataloader()
    if split in ["val", "validation"]:
        return datamodule.val_dataloader()
    raise ValueError(f"Cannot get dataloader for split={split}")




def unpack_batch(batch):
    if len(batch) == 4:
        x, y, c, concept_mask = batch
    else:
        x, y, c = batch
        concept_mask = torch.ones_like(c, dtype=torch.float32)
    return x, y, c, concept_mask

def save_json(obj: Dict[str, Any], save_path: str):
    save_dir = os.path.dirname(save_path)
    if save_dir != "":
        os.makedirs(save_dir, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    pass


def save_table_tsv(summary: Dict[str, Any], ordered_keys: List[str], json_save_path: str):
    tsv_path = os.path.splitext(json_save_path)[0] + "_table.tsv"
    save_dir = os.path.dirname(tsv_path)
    if save_dir != "":
        os.makedirs(save_dir, exist_ok=True)
    values = ["" if summary.get(key, None) is None else f"{float(summary[key]):.6f}" for key in ordered_keys]
    with open(tsv_path, "w", encoding="utf-8") as f:
        f.write("\t".join(ordered_keys) + "\n")
        f.write("\t".join(values) + "\n")
    pass


def run_quiet_subprocess(cmd: List[str]):
    result = subprocess.run(
        cmd,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.returncode != 0:
        if result.stdout:
            pass
        raise subprocess.CalledProcessError(result.returncode, cmd)


# =============================================================================
# Model forward utilities
# =============================================================================

@torch.no_grad()
def extract_raw_concepts(model, x: torch.Tensor):
    if hasattr(model, "extract_raw_concepts"):
        return model.extract_raw_concepts(x)

    feature = model.pre_concept_model(x)
    alpha_list, beta_list = [], []
    for context_generator in model.concept_context_generators:
        context = context_generator(feature)
        alpha_list.append(F.softplus(context[:, 0]) + 1.0)
        beta_list.append(F.softplus(context[:, 1]) + 1.0)

    alpha = torch.stack(alpha_list, dim=1)
    beta = torch.stack(beta_list, dim=1)
    eps = 1e-6
    c_raw = (alpha / (alpha + beta)).clamp(eps, 1.0 - eps)
    u_raw = (2.0 / (alpha + beta)).clamp(0.0, 1.0)
    return alpha, beta, c_raw, u_raw


def _model_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


@torch.no_grad()
def predict_y_h1(model, c_prob: torch.Tensor):
    device = _model_device(model)
    return model.task_head_raw(c_prob.to(device))


@torch.no_grad()
def predict_y_h2(model, c_prob: torch.Tensor):
    device = _model_device(model)
    return model.task_head_refined(c_prob.to(device))


@torch.no_grad()
def refine_concepts_from_prob(model, c_input: torch.Tensor, u_input: torch.Tensor):
    rel_out = model.concept_relation_net(c_input, u_input)
    return rel_out["p_refined"], rel_out


@torch.no_grad()
def full_clean_forward(model, x: torch.Tensor):
    alpha, beta, c_raw, u_raw = extract_raw_concepts(model, x)
    c_raw_refined, rel_out = refine_concepts_from_prob(model, c_raw, u_raw)

    return {
        "alpha": alpha,
        "beta": beta,
        "c_raw": c_raw,
        "u_raw": u_raw,
        "c_raw_refined": c_raw_refined,
        "logits_y_raw_h1": predict_y_h1(model, c_raw),
        "logits_y_raw_h2": predict_y_h2(model, c_raw),
        "logits_y_raw_refined_h1": predict_y_h1(model, c_raw_refined),
        "logits_y_raw_refined_h2": predict_y_h2(model, c_raw_refined),
        "relation_out": rel_out,

        # Backward-compatible keys.
        "p_raw": c_raw,
        "p_refined": c_raw_refined,
        "logits_y_raw": predict_y_h1(model, c_raw),
        "logits_y_refined": predict_y_h2(model, c_raw_refined),
    }


@torch.no_grad()
def build_uncertainty_for_corruption(
    u_base: torch.Tensor,
    mask: torch.Tensor,
    changed_value: float = 0.95,
    changed_mode: str = "set",
    unchanged_mode: str = "keep",
    unchanged_value: float = 0.0,
):
    if unchanged_mode == "keep":
        u_new = u_base.clone()
    elif unchanged_mode == "zero":
        u_new = torch.zeros_like(u_base)
    elif unchanged_mode == "constant":
        u_new = torch.full_like(u_base, float(unchanged_value))
    else:
        raise ValueError(f"Unknown unchanged_mode={unchanged_mode}")

    if changed_mode == "set":
        u_new[mask] = float(changed_value)
    elif changed_mode == "keep":
        u_new[mask] = u_base[mask]
    else:
        raise ValueError(f"Unknown changed_mode={changed_mode}")
    return u_new.clamp(0.0, 1.0)


# =============================================================================
# Basic metrics
# =============================================================================

@torch.no_grad()
def evaluate_concept_set(c_prob: torch.Tensor, c_gt: torch.Tensor):
    c_acc, c_f1 = compute_concept_metric(c_prob, c_gt)
    return {
        "acc": float(c_acc.item() if torch.is_tensor(c_acc) else c_acc),
        "f1": float(c_f1.item() if torch.is_tensor(c_f1) else c_f1),
    }


@torch.no_grad()
def evaluate_y_logits(logits_y: torch.Tensor, y_gt: torch.Tensor):
    y_prob = torch.softmax(logits_y, dim=1)
    y_acc, y_f1 = compute_task_metric(y_prob, y_gt)
    return {
        "acc": float(y_acc.item() if torch.is_tensor(y_acc) else y_acc),
        "f1": float(y_f1.item() if torch.is_tensor(y_f1) else y_f1),
    }


@torch.no_grad()
def evaluate_prediction_set(c_prob: torch.Tensor, logits_y: torch.Tensor, c_gt: torch.Tensor, y_gt: torch.Tensor):
    c_metrics = evaluate_concept_set(c_prob, c_gt)
    y_metrics = evaluate_y_logits(logits_y, y_gt)
    return {
        "c_acc": c_metrics["acc"],
        "c_f1": c_metrics["f1"],
        "y_acc": y_metrics["acc"],
        "y_f1": y_metrics["f1"],
    }


def add_metric_prefix(summary: Dict[str, Any], prefix: str, metrics: Dict[str, Any]):
    for k, v in metrics.items():
        summary[f"{prefix}_{k}"] = v



@torch.no_grad()
def _task_weight_vector(model) -> torch.Tensor:
    head = model.task_head_raw
    if not hasattr(head, "net") or not isinstance(head.net, torch.nn.Linear):
        raise ValueError("task-weighted concept diagnostics currently require a linear task_head_raw")
    weight = head.net.weight.detach()  # [n_classes, n_concepts]
    if weight.shape[0] == 2:
        return (weight[1] - weight[0]).abs()
    # Multiclass generalization: concepts whose class weights vary strongly across
    # classes are more task-relevant. Mean absolute pairwise difference preserves
    # the binary interpretation while extending naturally to K > 2.
    pairwise = (weight.unsqueeze(0) - weight.unsqueeze(1)).abs()
    return pairwise.mean(dim=(0, 1))


@torch.no_grad()
def task_weighted_l1(model, c_prob: torch.Tensor, c_gt: torch.Tensor) -> float:
    weights = _task_weight_vector(model).to(c_prob.device, dtype=c_prob.dtype)
    weights = weights / (weights.sum() + 1e-8)
    per_sample = ((c_prob - c_gt).abs() * weights.unsqueeze(0)).sum(dim=1)
    return float(per_sample.mean().item())


@torch.no_grad()
def add_task_weighted_c_metrics(summary: Dict[str, Any], model, c_state: str, c_prob: torch.Tensor, c_gt: torch.Tensor):
    summary[f"{c_state}_task_weighted_l1_gt"] = task_weighted_l1(model, c_prob, c_gt)


@torch.no_grad()
def add_task_margin_metrics(summary: Dict[str, Any], y_state: str, head: str, logits_y: torch.Tensor, y_gt: torch.Tensor):
    y_gt = y_gt.to(logits_y.device)
    true_logits = logits_y.gather(1, y_gt.long().unsqueeze(1)).squeeze(1)
    other_logits = logits_y.clone()
    other_logits.scatter_(1, y_gt.long().unsqueeze(1), float("-inf"))
    max_other_logits = other_logits.max(dim=1).values
    margins = true_logits - max_other_logits
    summary[f"y_{y_state}_{head}_margin_mean"] = float(margins.mean().item())
    summary[f"y_{y_state}_{head}_margin_positive_rate"] = float((margins > 0).float().mean().item())



@torch.no_grad()
def add_margin_delta_decomposition(
    summary: Dict[str, Any],
    model,
    before_state: str,
    after_state: str,
    c_before: torch.Tensor,
    c_after: torch.Tensor,
    y_gt: torch.Tensor,
    mask: torch.Tensor,
    head: str = "h1",
):
    head_module = model.task_head_raw if head == "h1" else model.task_head_refined
    if not hasattr(head_module, "net") or not isinstance(head_module.net, torch.nn.Linear):
        raise ValueError("margin decomposition currently requires a linear task head")

    # The evaluator concatenates tensors on CPU, while the model head usually
    # remains on CUDA. Run the whole local decomposition on the head's device.
    device = head_module.net.weight.device
    dtype = head_module.net.weight.dtype
    c_before = c_before.to(device=device, dtype=dtype)
    c_after = c_after.to(device=device, dtype=dtype)
    y_gt = y_gt.to(device).long()
    weight = head_module.net.weight.detach()
    delta_c = c_after - c_before

    # Decompose the local margin against the strongest competing class at the
    # pre-refinement state. For binary heads this is exactly the old 1-y class;
    # for multiclass heads it matches the margin definition used elsewhere.
    logits_before = head_module(c_before)
    other_logits = logits_before.clone()
    other_logits.scatter_(1, y_gt.unsqueeze(1), float("-inf"))
    other_class = other_logits.argmax(dim=1)
    margin_weight = weight[y_gt] - weight[other_class]
    contrib = margin_weight * delta_c

    mask = mask.to(device).bool()
    unmasked = ~mask
    prefix = f"y_{before_state}_to_{after_state}_{head}"
    total_delta = contrib.sum(dim=1)
    masked_delta = (contrib * mask.float()).sum(dim=1)
    unmasked_delta = (contrib * unmasked.float()).sum(dim=1)

    summary[f"{prefix}_margin_delta_mean"] = float(total_delta.mean().item())
    summary[f"{prefix}_masked_margin_delta_mean"] = float(masked_delta.mean().item())
    summary[f"{prefix}_unmasked_margin_delta_mean"] = float(unmasked_delta.mean().item())
    summary[f"{prefix}_masked_margin_gain_fraction"] = float((masked_delta > 0).float().mean().item())
    summary[f"{prefix}_unmasked_margin_loss_fraction"] = float((unmasked_delta < 0).float().mean().item())

    mean_contrib = contrib.mean(dim=0)
    k = min(10, mean_contrib.numel())
    neg_vals, neg_idx = torch.topk(-mean_contrib, k)
    pos_vals, pos_idx = torch.topk(mean_contrib, k)
    summary[f"{prefix}_top_negative_concepts"] = [
        {"concept_idx": int(i), "mean_margin_delta": float(-v)}
        for v, i in zip(neg_vals.cpu(), neg_idx.cpu())
    ]
    summary[f"{prefix}_top_positive_concepts"] = [
        {"concept_idx": int(i), "mean_margin_delta": float(v)}
        for v, i in zip(pos_vals.cpu(), pos_idx.cpu())
    ]

@torch.no_grad()
@torch.no_grad()
def add_groupwise_refinement_gate_metrics(
    summary: Dict[str, Any],
    relation_out: Dict[str, torch.Tensor],
    c_input: torch.Tensor,
    c_gt: torch.Tensor,
    mask: torch.Tensor,
    prefix: str,
):
    """Compare gate behavior on flipped-wrong vs unmasked-correct concepts."""
    device = c_input.device
    mask = mask.to(device).bool()
    target = (c_gt.to(device) >= 0.5)
    pred_input = (c_input >= 0.5)
    groups = {
        "flipped_wrong": mask & (pred_input != target),
        "unmasked_correct": (~mask) & (pred_input == target),
    }

    p_internal = relation_out["p_internal"].to(device)
    p_refined = relation_out["p_refined"].to(device)
    tensors = {
        "initial_disagreement": relation_out["initial_disagreement_score"].to(device),
        "final_disagreement": relation_out["final_disagreement_score"].to(device),
        "initial_neighbor_support": relation_out["initial_neighbor_support"].to(device),
        "final_neighbor_support": relation_out["final_neighbor_support"].to(device),
        "initial_effective_disagreement": relation_out["initial_effective_disagreement_score"].to(device),
        "final_effective_disagreement": relation_out["final_effective_disagreement_score"].to(device),
        "final_receiver_gate": relation_out["receiver_gate"].to(device),
        "anchor_gate": relation_out["anchor_gate"].to(device) if "anchor_gate" in relation_out else None,
        "internal_l1_move": (p_internal - c_input).abs(),
        "final_l1_move": (p_refined - c_input).abs(),
    }

    for group_name, group_mask in groups.items():
        group_prefix = f"{prefix}_{group_name}"
        summary[f"{group_prefix}_count"] = float(group_mask.float().sum().item())
        for metric_name, tensor in tensors.items():
            if tensor is None:
                continue
            summary[f"{group_prefix}_{metric_name}_mean"] = masked_l1(tensor, torch.zeros_like(tensor), group_mask)

def add_unmasked_collateral_metrics(summary: Dict[str, Any], c_before: torch.Tensor, c_after: torch.Tensor, c_gt: torch.Tensor, mask: torch.Tensor, prefix: str):
    unmasked = (~mask.bool())
    summary[f"{prefix}_unmasked_count"] = float(unmasked.float().sum().item())
    summary[f"{prefix}_unmasked_l1_drift"] = masked_l1(c_after, c_before, unmasked)
    pred_before = (c_before >= 0.5).float()
    pred_after = (c_after >= 0.5).float()
    target = (c_gt >= 0.5).float()
    correct_before = (pred_before == target) & unmasked
    if correct_before.sum() == 0:
        summary[f"{prefix}_unmasked_correct_to_wrong_rate"] = 0.0
    else:
        summary[f"{prefix}_unmasked_correct_to_wrong_rate"] = float(((pred_after != target) & correct_before).float().sum().item() / correct_before.float().sum().item())

def add_c_metrics(summary: Dict[str, Any], c_state: str, c_prob: torch.Tensor, c_gt: torch.Tensor):
    metrics = evaluate_concept_set(c_prob, c_gt)
    summary[f"{c_state}_acc"] = metrics["acc"]
    summary[f"{c_state}_f1"] = metrics["f1"]


def add_y_metrics(summary: Dict[str, Any], y_state: str, head: str, logits_y: torch.Tensor, y_gt: torch.Tensor):
    if head not in ["h1", "h2"]:
        raise ValueError(f"head must be h1 or h2, got {head}")

    metrics = evaluate_y_logits(logits_y, y_gt)
    summary[f"y_{y_state}_{head}_acc"] = metrics["acc"]
    summary[f"y_{y_state}_{head}_f1"] = metrics["f1"]
    add_task_margin_metrics(summary, y_state, head, logits_y, y_gt)


def add_all_y_metrics_for_state(summary: Dict[str, Any], model, y_state: str, c_prob: torch.Tensor, y_gt: torch.Tensor):
    add_y_metrics(summary, y_state, "h1", predict_y_h1(model, c_prob), y_gt)
    add_y_metrics(summary, y_state, "h2", predict_y_h2(model, c_prob), y_gt)


def add_state_metrics(summary: Dict[str, Any], model, state_to_c: Dict[str, torch.Tensor], y_gt: torch.Tensor, c_gt: torch.Tensor):
    for c_state, c_prob in state_to_c.items():
        add_c_metrics(summary, c_state, c_prob, c_gt)
        add_task_weighted_c_metrics(summary, model, c_state, c_prob, c_gt)
        y_state = c_state[2:] if c_state.startswith("c_") else c_state
        add_all_y_metrics_for_state(summary, model, y_state, c_prob, y_gt)

# =============================================================================
# Relation violation metrics
# =============================================================================

@torch.no_grad()
def relation_violation_metrics_global(p, A_co, A_imp, A_exc, threshold=0.5):
    imp_mask = (A_imp > threshold).float()
    co_mask = (A_co > threshold).float()
    exc_mask = (A_exc > threshold).float()

    v_imp = F.relu(p.unsqueeze(2) - p.unsqueeze(1))
    v_co = (p.unsqueeze(2) - p.unsqueeze(1)).abs()
    v_exc = F.relu(p.unsqueeze(2) + p.unsqueeze(1) - 1.0)

    B = p.shape[0]
    return {
        "imp_violation": float(((v_imp * imp_mask.unsqueeze(0)).sum() / (imp_mask.sum() * B + 1e-8)).item()),
        "co_violation": float(((v_co * co_mask.unsqueeze(0)).sum() / (co_mask.sum() * B + 1e-8)).item()),
        "exc_violation": float(((v_exc * exc_mask.unsqueeze(0)).sum() / (exc_mask.sum() * B + 1e-8)).item()),
    }


def add_violation_metrics(summary: Dict[str, Any], c_state: str, c_prob: torch.Tensor, A_co, A_imp, A_exc, threshold: float):
    vio = relation_violation_metrics_global(c_prob, A_co, A_imp, A_exc, threshold)
    for k, v in vio.items():
        summary[f"{c_state}_{k}"] = v


# =============================================================================
# Masked concept recovery metrics
# =============================================================================

def _safe_mean(x: torch.Tensor) -> float:
    if x.numel() == 0:
        return 0.0
    return float(x.float().mean().item())


@torch.no_grad()
def concat_tensor_list(xs: List[torch.Tensor]) -> torch.Tensor:
    if len(xs) == 0:
        raise ValueError("Empty tensor list.")
    return torch.cat(xs, dim=0)


@torch.no_grad()
def masked_concept_acc(c_prob: torch.Tensor, c_gt: torch.Tensor, mask: torch.Tensor) -> float:
    if mask.sum() == 0:
        return 0.0
    pred = (c_prob >= 0.5).float()
    target = (c_gt >= 0.5).float()
    return _safe_mean((pred[mask] == target[mask]).float())


@torch.no_grad()
def masked_l1(c_prob: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    if mask.sum() == 0:
        return 0.0
    return _safe_mean((c_prob[mask] - target[mask]).abs())


@torch.no_grad()
def add_masked_state_metrics(
    summary: Dict[str, Any],
    c_state: str,
    c_prob: torch.Tensor,
    c_gt: torch.Tensor,
    mask: torch.Tensor,
    reference_clean: Optional[torch.Tensor] = None,
):
    mask = mask.bool()
    summary[f"masked_{c_state}_count"] = float(mask.float().sum().item())
    summary[f"masked_{c_state}_acc"] = masked_concept_acc(c_prob, c_gt, mask)
    summary[f"masked_{c_state}_l1_gt"] = masked_l1(c_prob, c_gt, mask)
    if reference_clean is not None:
        summary[f"masked_{c_state}_l1_clean"] = masked_l1(c_prob, reference_clean, mask)


@torch.no_grad()
def add_masked_transition_rates(
    summary: Dict[str, Any],
    before_state: str,
    after_state: str,
    c_before: torch.Tensor,
    c_after: torch.Tensor,
    c_gt: torch.Tensor,
    mask: torch.Tensor,
):
    """
    Transition metrics within masked concept entries.

    wrong_to_correct_rate:
        wrong_to_correct_count / wrong_before_count.
        This is the true repair rate among corrupted/missing concepts that were wrong before refinement.

    correct_to_wrong_rate:
        correct_to_wrong_count / correct_before_count.
        This is the damage rate among corrupted/missing concepts that were correct before refinement.

    *_rate_over_masked:
        Uses all masked entries as denominator.
    """
    prefix = f"masked_{before_state}_to_{after_state}"
    mask = mask.bool()

    if mask.sum() == 0:
        for name in [
            "masked_count",
            "wrong_before_count",
            "correct_before_count",
            "wrong_to_correct_count",
            "correct_to_wrong_count",
            "wrong_to_correct_count_per_sample",
            "correct_to_wrong_count_per_sample",
            "wrong_to_correct_rate",
            "correct_to_wrong_rate",
            "wrong_to_correct_rate_over_masked",
            "correct_to_wrong_rate_over_masked",
        ]:
            summary[f"{prefix}_{name}"] = 0.0
        return

    target = (c_gt >= 0.5).float()
    pred_before = (c_before >= 0.5).float()
    pred_after = (c_after >= 0.5).float()

    before_correct = pred_before == target
    after_correct = pred_after == target

    wrong_before = mask & (~before_correct)
    correct_before = mask & before_correct
    wrong_to_correct = wrong_before & after_correct
    correct_to_wrong = correct_before & (~after_correct)

    masked_count = float(mask.float().sum().item())
    wrong_before_count = float(wrong_before.float().sum().item())
    correct_before_count = float(correct_before.float().sum().item())
    wrong_to_correct_count = float(wrong_to_correct.float().sum().item())
    correct_to_wrong_count = float(correct_to_wrong.float().sum().item())

    summary[f"{prefix}_masked_count"] = masked_count
    summary[f"{prefix}_wrong_before_count"] = wrong_before_count
    summary[f"{prefix}_correct_before_count"] = correct_before_count
    summary[f"{prefix}_wrong_to_correct_count"] = wrong_to_correct_count
    summary[f"{prefix}_correct_to_wrong_count"] = correct_to_wrong_count
    sample_count = float(c_before.shape[0])
    summary[f"{prefix}_wrong_to_correct_count_per_sample"] = (
        wrong_to_correct_count / sample_count if sample_count > 0 else 0.0
    )
    summary[f"{prefix}_correct_to_wrong_count_per_sample"] = (
        correct_to_wrong_count / sample_count if sample_count > 0 else 0.0
    )

    summary[f"{prefix}_wrong_to_correct_rate"] = (
        wrong_to_correct_count / wrong_before_count if wrong_before_count > 0 else 0.0
    )
    summary[f"{prefix}_correct_to_wrong_rate"] = (
        correct_to_wrong_count / correct_before_count if correct_before_count > 0 else 0.0
    )

    summary[f"{prefix}_wrong_to_correct_rate_over_masked"] = (
        wrong_to_correct_count / masked_count if masked_count > 0 else 0.0
    )
    summary[f"{prefix}_correct_to_wrong_rate_over_masked"] = (
        correct_to_wrong_count / masked_count if masked_count > 0 else 0.0
    )


@torch.no_grad()
def add_masked_transition_metrics(
    summary: Dict[str, Any],
    before_state: str,
    after_state: str,
    c_before: torch.Tensor,
    c_after: torch.Tensor,
    c_gt: torch.Tensor,
    mask: torch.Tensor,
    reference_clean: Optional[torch.Tensor] = None,
):
    mask = mask.bool()

    add_masked_state_metrics(summary, before_state, c_before, c_gt, mask, reference_clean)
    add_masked_state_metrics(summary, after_state, c_after, c_gt, mask, reference_clean)

    target_bin = (c_gt >= 0.5).float()
    pred_before = (c_before >= 0.5).float()
    groups = {
        "gt_pos": mask & (target_bin == 1),
        "gt_neg": mask & (target_bin == 0),
        "wrong_before": mask & (pred_before != target_bin),
        "correct_before": mask & (pred_before == target_bin),
    }

    for group_name, group_mask in groups.items():
        before_group_key = f"masked_{group_name}_{before_state}"
        after_group_key = f"masked_{group_name}_{after_state}"
        summary[f"{before_group_key}_count"] = float(group_mask.float().sum().item())
        summary[f"{before_group_key}_acc"] = masked_concept_acc(c_before, c_gt, group_mask)
        summary[f"{after_group_key}_acc"] = masked_concept_acc(c_after, c_gt, group_mask)


@torch.no_grad()
def masked_recovery_metrics(p_before, p_after, target, mask, reference_clean: Optional[torch.Tensor] = None):
    out = {}
    add_masked_transition_metrics(out, "before", "after", p_before, p_after, target, mask, reference_clean)
    add_masked_transition_rates(out, "before", "after", p_before, p_after, target, mask)
    out["masked_count"] = out.get("masked_before_count", 0.0)
    out["masked_acc_before"] = out.get("masked_before_acc", 0.0)
    out["masked_acc_after"] = out.get("masked_after_acc", 0.0)
    out["masked_acc_gain"] = out.get("gain_masked_after_minus_masked_before_acc", 0.0)
    return out


# =============================================================================
# Printing
# =============================================================================

def print_key_metrics(summary: Dict[str, Any], experiment: str = "eval"):
    is_missing = any("missing" in k for k in summary.keys())
    mode = "missing" if is_missing else "corrupted"

    def show(keys, title, width=50):
        pass
        for k in keys:
            if k in summary:
                v = summary[k]
                if isinstance(v, float):
                    pass
                else:
                    pass

    pass

    show([
        "raw_flip_ratio_actual",
        "raw_missing_ratio_actual",
    ], "Corruption / missing ratio")
    pass
    
    show([
        "y_raw_h1_acc",
        f"y_raw_{mode}_h1_acc",
        f"y_raw_{mode}_refined_h1_acc",
        f"y_raw_{mode}_refined_h2_acc",
        "y_raw_refined_h2_acc",
        "y_raw_refined_h2_f1",
    ], "Task recovery")
    pass
    
    show([
        "c_raw_acc",
        f"c_raw_{mode}_acc",
        f"c_raw_{mode}_refined_acc",
        "c_raw_refined_acc",
        
        "c_raw_f1",
        f"c_raw_{mode}_f1",
        f"c_raw_{mode}_refined_f1",
        "c_raw_refined_f1",

        f"masked_c_raw_{mode}_acc",
        f"masked_c_raw_{mode}_refined_acc",

        f"masked_c_raw_{mode}_l1_gt",
        f"masked_c_raw_{mode}_refined_l1_gt",

        f"masked_c_raw_{mode}_to_c_raw_{mode}_refined_wrong_to_correct_rate",
        f"masked_c_raw_{mode}_to_c_raw_{mode}_refined_correct_to_wrong_rate",
    ], "Concept recovery")
    pass
    
    show([
        f"c_raw_{mode}_imp_violation",
        f"c_raw_{mode}_refined_imp_violation",

        f"c_raw_{mode}_exc_violation",
        f"c_raw_{mode}_refined_exc_violation",

        f"c_raw_{mode}_co_violation",
        f"c_raw_{mode}_refined_co_violation",
    ], "Relation violation")

    pass
