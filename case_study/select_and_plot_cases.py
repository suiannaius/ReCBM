import argparse
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.patches import FancyBboxPatch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from configs import get_configs
    from eval_experiments.eval_common import (
        build_model_and_datamodule,
        build_uncertainty_for_corruption,
        extract_raw_concepts,
        get_eval_dataloader,
        predict_y_h2,
        refine_concepts_from_prob,
        set_eval_seed,
    )
except ModuleNotFoundError as exc:
    if exc.name == "yaml":
        raise SystemExit(
            "PyYAML is missing in the active Python environment. Run this script with cbm:\n"
            "/home/suian/miniconda3/envs/cbm/bin/python "
            "case_study/select_and_plot_cases.py ..."
        ) from exc
    raise


DATASET_TO_CONFIG = {
    "skin": "configs/skin.yaml",
    "wbc": "configs/wbc.yaml",
    "chexpert": "configs/chexpert.yaml",
    "cub112": "configs/cub_112.yaml",
    "synthetic": "configs/synthetic.yaml",
}


@dataclass
class CaseCandidate:
    dataset: str
    experiment: str
    global_index: int
    image_path: Optional[Path]
    label: int
    pred_before: int
    pred_after: int
    pred_clean: Optional[int]
    class_names: List[str]
    concept_names: List[str]
    c_gt: torch.Tensor
    c_before: torch.Tensor
    c_after: torch.Tensor
    c_reference: Optional[torch.Tensor]
    u_before: Optional[torch.Tensor]
    u_after: Optional[torch.Tensor]
    mask: torch.Tensor
    selected_mask: Optional[torch.Tensor]
    score: float
    repaired_count: int
    improved_count: int
    positive_improved_count: int
    pos_to_neg_count: int
    neg_to_pos_count: int
    task_margin_gain: float
    concept_f1_before: float
    concept_f1_after: float
    concept_acc_before: float
    concept_acc_after: float
    concept_l1_before: float
    concept_l1_after: float
    task_gt_prob_before: float
    task_gt_prob_after: float
    task_wrong_to_correct: bool
    note: str
    reference_label: str


def parse_args():
    parser = argparse.ArgumentParser(
        description="Select and plot representative ReCBM case-study samples."
    )
    parser.add_argument(
        "--datasets",
        default="wbc,cub112,synthetic",
        help="Comma-separated dataset names: skin,wbc,chexpert,cub112,synthetic.",
    )
    parser.add_argument(
        "--experiments",
        default="raw_refinement",
        help=(
            "Comma-separated experiments: raw_refinement,flip,missing,"
            "uncertainty_recovery,random_uncertainty_recovery."
        ),
    )
    parser.add_argument("--split", default="test", choices=["test", "val", "validation"])
    parser.add_argument("--output-dir", default="case_study/results")
    parser.add_argument("--max-cases-per-experiment", type=int, default=3)
    parser.add_argument("--num-batches", type=int, default=-1)
    parser.add_argument("--device", default=None, help="Override config device, e.g. 1 or cuda:1.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--flip-ratio", type=float, default=0.5)
    parser.add_argument("--missing-ratio", type=float, default=0.5)
    parser.add_argument("--missing-value", type=float, default=0.5)
    parser.add_argument("--recovery-corruption-ratio", type=float, default=1.0)
    parser.add_argument("--recovery-intervention-ratio", type=float, default=1.0)
    parser.add_argument("--random-recovery-ratio", type=float, default=0.5)
    parser.add_argument("--random-recovery-correct-ratio-scale", type=float, default=0.33)
    parser.add_argument("--random-recovery-corruption-ratio", type=float, default=0.3)
    parser.add_argument("--random-recovery-uncertainty-target", type=float, default=1.0)
    parser.add_argument("--wrong-low-uncertainty-threshold", type=float, default=0.2)
    parser.add_argument("--correct-high-uncertainty-threshold", type=float, default=0.8)
    parser.add_argument("--top-concepts", type=int, default=10)
    parser.add_argument(
        "--min-l1-improvement",
        type=float,
        default=0.02,
        help="Minimum per-concept L1 improvement used by relaxed case selection.",
    )
    return parser.parse_args()


def build_configs(config_path: str, device_override: Optional[str]):
    old_argv = sys.argv[:]
    try:
        sys.argv = [sys.argv[0], "--configs", config_path]
        configs = get_configs()
    finally:
        sys.argv = old_argv
    if device_override is not None:
        configs.device = device_override
    return configs


def as_int(x) -> int:
    if isinstance(x, torch.Tensor):
        return int(x.detach().cpu().item())
    return int(x)


def dataset_image_path(dataset, idx: int) -> Optional[Path]:
    if hasattr(dataset, "images"):
        return Path(dataset.data_dir) / "raw_data" / str(dataset.images[idx])
    if hasattr(dataset, "data_frame"):
        row = dataset.data_frame.iloc[idx]
        if "path" in row:
            file_path = "/".join(str(row["path"]).split("/")[1:])
            return Path(dataset.data_dir) / "raw_data" / file_path
        if "Path" in row:
            image_path = Path(str(row["Path"]))
            if image_path.parts and image_path.parts[0] == "CheXpert-v1.0-small":
                image_path = Path(*image_path.parts[1:])
            return Path(dataset.data_dir) / image_path
    if hasattr(dataset, "data"):
        sample = dataset.data[idx]
        if isinstance(sample, dict) and "img_path" in sample:
            return Path(sample["img_path"])
    return None


def concept_names_from_datamodule(datamodule, n_concepts: int) -> List[str]:
    names = getattr(datamodule, "concept_list", None)
    if names is None:
        names = getattr(datamodule, "selected_concepts", None)
    if names is None:
        return [f"concept_{i}" for i in range(n_concepts)]
    return [str(x) for x in names]


def class_names_from_datamodule(datamodule, n_classes: int) -> List[str]:
    names = getattr(datamodule, "classes", None)
    if names is None:
        return [f"class_{i}" for i in range(n_classes)]
    return [str(x) for x in names]


SYNTHETIC_DISPLAY_NAMES = {
    "密码验证通过": "password verified",
    "多因素验证通过": "MFA verified",
    "已登记设备": "registered device",
    "新设备": "new device",
    "常用地点": "usual location",
    "异常地点": "unusual location",
    "失败次数达到阈值": "failed attempts threshold",
    "账号已锁定": "account locked",
    "登录成功": "login success",
    "管理员账号": "admin account",
    "执行管理员操作": "admin action",
    "被策略拦截": "blocked by policy",
    "正常访问": "normal access",
    "凭证异常": "credential anomaly",
    "设备或地点异常": "device/location anomaly",
    "策略拦截或高权限风险": "policy block / privilege risk",
}


def display_name(name: str) -> str:
    return SYNTHETIC_DISPLAY_NAMES.get(str(name), str(name))


def label_name(class_names: Sequence[str], idx: Optional[int]) -> str:
    if idx is None:
        return "None"
    if 0 <= idx < len(class_names):
        return f"{idx}: {display_name(class_names[idx])}"
    return str(idx)


def hard_flip(c_prob: torch.Tensor, ratio: float, candidate_mask: Optional[torch.Tensor] = None):
    if candidate_mask is None:
        candidate_mask = torch.ones_like(c_prob, dtype=torch.bool)
    mask = (torch.rand_like(c_prob) < ratio) & candidate_mask
    corrupted = c_prob.clone()
    selected = corrupted[mask]
    corrupted[mask] = torch.where(
        selected >= 0.5,
        torch.full_like(selected, 0.1),
        torch.full_like(selected, 0.9),
    )
    return corrupted.clamp(1e-6, 1.0 - 1e-6), mask


def missing(c_prob: torch.Tensor, ratio: float, missing_value: float):
    mask = torch.rand_like(c_prob) < ratio
    corrupted = c_prob.clone()
    corrupted[mask] = float(missing_value)
    return corrupted.clamp(1e-6, 1.0 - 1e-6), mask


def corrupt_for_recovery(c_prob: torch.Tensor, mask: torch.Tensor):
    corrupted = c_prob.clone()
    selected = corrupted[mask]
    corrupted[mask] = torch.where(
        selected >= 0.5,
        torch.zeros_like(selected),
        torch.ones_like(selected),
    )
    return corrupted.clamp(1e-6, 1.0 - 1e-6)


def sample_subset(mask: torch.Tensor, ratio: float):
    return mask.bool() & (torch.rand_like(mask.float()) < ratio)


def apply_uncertainty_intervention(
    raw_uncertainty: torch.Tensor,
    eligible_wrong_mask: torch.Tensor,
    eligible_correct_mask: torch.Tensor,
    ratio: float,
):
    selected_wrong = sample_subset(eligible_wrong_mask, ratio)
    selected_correct = sample_subset(eligible_correct_mask, ratio)
    intervened = raw_uncertainty.clone()
    intervened[selected_wrong] = 1.0
    intervened[selected_correct] = 0.0
    return intervened.clamp(0.0, 1.0), selected_wrong, selected_correct


def prediction_margin(logits: torch.Tensor, target: torch.Tensor):
    probs = torch.softmax(logits, dim=-1)
    target_prob = probs.gather(1, target.view(-1, 1)).squeeze(1)
    other = probs.clone()
    other.scatter_(1, target.view(-1, 1), -1.0)
    return target_prob - other.max(dim=1).values


def repaired_mask(c_before: torch.Tensor, c_after: torch.Tensor, c_gt: torch.Tensor, mask: torch.Tensor):
    gt = c_gt >= 0.5
    before = c_before >= 0.5
    after = c_after >= 0.5
    return mask.bool() & (before != gt) & (after == gt)


def improved_mask(
    c_before: torch.Tensor,
    c_after: torch.Tensor,
    c_gt: torch.Tensor,
    mask: torch.Tensor,
    min_l1_improvement: float,
):
    before_l1 = (c_before - c_gt).abs()
    after_l1 = (c_after - c_gt).abs()
    return mask.bool() & ((before_l1 - after_l1) >= float(min_l1_improvement))


def pos_to_neg_mask(c_before: torch.Tensor, c_after: torch.Tensor, c_gt: torch.Tensor, mask: torch.Tensor):
    return mask.bool() & (c_gt < 0.5) & (c_before >= 0.5) & (c_after < 0.5)


def neg_to_pos_mask(c_before: torch.Tensor, c_after: torch.Tensor, c_gt: torch.Tensor, mask: torch.Tensor):
    return mask.bool() & (c_gt >= 0.5) & (c_before < 0.5) & (c_after >= 0.5)


def concept_score(c_before: torch.Tensor, c_after: torch.Tensor, c_gt: torch.Tensor, mask: torch.Tensor):
    if mask.sum() == 0:
        return 0.0
    before_l1 = (c_before[mask] - c_gt[mask]).abs().mean()
    after_l1 = (c_after[mask] - c_gt[mask]).abs().mean()
    return float((before_l1 - after_l1).detach().cpu().item())


def per_sample_concept_metrics(c_prob: torch.Tensor, c_gt: torch.Tensor):
    pred = c_prob >= 0.5
    target = c_gt >= 0.5
    tp = float((pred & target).sum().item())
    fp = float((pred & ~target).sum().item())
    fn = float((~pred & target).sum().item())
    denom = 2.0 * tp + fp + fn
    f1 = (2.0 * tp / denom) if denom > 0 else 1.0
    acc = float((pred == target).float().mean().item())
    l1 = float((c_prob - c_gt).abs().mean().item())
    return f1, acc, l1


def gt_probability(logits: torch.Tensor, y: torch.Tensor) -> float:
    probs = torch.softmax(logits.detach().cpu(), dim=-1)
    return float(probs[0, int(y.detach().cpu().item())].item())


def make_candidate(
    dataset_name: str,
    experiment: str,
    global_index: int,
    image_path: Optional[Path],
    y: torch.Tensor,
    y_before: torch.Tensor,
    y_after: torch.Tensor,
    y_clean: Optional[torch.Tensor],
    logits_before: torch.Tensor,
    logits_after: torch.Tensor,
    class_names: List[str],
    concept_names: List[str],
    c_gt: torch.Tensor,
    c_before: torch.Tensor,
    c_after: torch.Tensor,
    c_reference: Optional[torch.Tensor],
    u_before: Optional[torch.Tensor],
    u_after: Optional[torch.Tensor],
    mask: torch.Tensor,
    selected_mask: Optional[torch.Tensor],
    note: str,
    reference_label: str,
    min_l1_improvement: float,
    positive_only: bool = False,
) -> Optional[CaseCandidate]:
    y_cpu = y.detach().cpu()
    y_before_cpu = y_before.detach().cpu()
    y_after_cpu = y_after.detach().cpu()
    task_wrong_to_correct = bool(((y_before_cpu != y_cpu) & (y_after_cpu == y_cpu)).item())

    c_gt_cpu = c_gt.detach().cpu()
    c_before_cpu = c_before.detach().cpu()
    c_after_cpu = c_after.detach().cpu()
    c_reference_cpu = c_reference.detach().cpu() if c_reference is not None else None
    mask_cpu = mask.detach().cpu().bool()
    concept_before_cpu = c_reference_cpu if (experiment == "missing" and c_reference_cpu is not None) else c_before_cpu
    repair = repaired_mask(concept_before_cpu, c_after_cpu, c_gt_cpu, mask_cpu)
    improved = improved_mask(concept_before_cpu, c_after_cpu, c_gt_cpu, mask_cpu, min_l1_improvement)
    positive_improved = improved & (c_gt_cpu >= 0.5)
    interesting = positive_improved if positive_only else (repair | improved)
    if int(interesting.sum().item()) == 0:
        return None

    p2n = pos_to_neg_mask(concept_before_cpu, c_after_cpu, c_gt_cpu, mask_cpu)
    n2p = neg_to_pos_mask(concept_before_cpu, c_after_cpu, c_gt_cpu, mask_cpu)
    repaired_count = int(repair.sum().item())
    improved_count = int(improved.sum().item())
    positive_improved_count = int(positive_improved.sum().item())
    if repaired_count == 0:
        return None
    pos_to_neg_count = int(p2n.sum().item())
    neg_to_pos_count = int(n2p.sum().item())
    margin_gain = float(
        (
            prediction_margin(logits_after.detach().cpu(), y_cpu.view(1))
            - prediction_margin(logits_before.detach().cpu(), y_cpu.view(1))
        ).item()
    )
    l1_gain = concept_score(concept_before_cpu, c_after_cpu, c_gt_cpu, mask_cpu)
    concept_f1_before, concept_acc_before, concept_l1_before = per_sample_concept_metrics(concept_before_cpu, c_gt_cpu)
    concept_f1_after, concept_acc_after, concept_l1_after = per_sample_concept_metrics(c_after_cpu, c_gt_cpu)
    task_gt_prob_before = gt_probability(logits_before, y_cpu)
    task_gt_prob_after = gt_probability(logits_after, y_cpu)
    balance = min(pos_to_neg_count, neg_to_pos_count)
    balance_bonus = 260.0 * balance
    direction_bonus = 8.0 * (pos_to_neg_count + neg_to_pos_count)
    task_bonus = 5000.0 if task_wrong_to_correct else 0.0
    prob_gain = task_gt_prob_after - task_gt_prob_before
    if positive_only:
        score = (
            task_bonus
            + 100.0 * positive_improved_count
            + 2.0 * repaired_count
            + 3.0 * improved_count
            + 5.0 * l1_gain
            + margin_gain
            + prob_gain
        )
    else:
        score = (
            task_bonus
            + 10.0 * repaired_count
            + 3.0 * improved_count
            + 4.0 * positive_improved_count
            + direction_bonus
            + balance_bonus
            + 5.0 * l1_gain
            + margin_gain
            + prob_gain
        )
        if balance > 0:
            score += 1500.0
        if experiment == "uncertainty_recovery" and repaired_count > 0:
            score += 1000.0

    return CaseCandidate(
        dataset=dataset_name,
        experiment=experiment,
        global_index=global_index,
        image_path=image_path,
        label=as_int(y_cpu),
        pred_before=as_int(y_before_cpu),
        pred_after=as_int(y_after_cpu),
        pred_clean=as_int(y_clean.detach().cpu()) if y_clean is not None else None,
        class_names=class_names,
        concept_names=concept_names,
        c_gt=c_gt_cpu,
        c_before=c_before_cpu,
        c_after=c_after_cpu,
        c_reference=c_reference_cpu,
        u_before=u_before.detach().cpu() if u_before is not None else None,
        u_after=u_after.detach().cpu() if u_after is not None else None,
        mask=mask_cpu,
        selected_mask=selected_mask.detach().cpu().bool() if selected_mask is not None else None,
        score=score,
        repaired_count=repaired_count,
        improved_count=improved_count,
        positive_improved_count=positive_improved_count,
        pos_to_neg_count=pos_to_neg_count,
        neg_to_pos_count=neg_to_pos_count,
        task_margin_gain=margin_gain,
        concept_f1_before=concept_f1_before,
        concept_f1_after=concept_f1_after,
        concept_acc_before=concept_acc_before,
        concept_acc_after=concept_acc_after,
        concept_l1_before=concept_l1_before,
        concept_l1_after=concept_l1_after,
        task_gt_prob_before=task_gt_prob_before,
        task_gt_prob_after=task_gt_prob_after,
        task_wrong_to_correct=task_wrong_to_correct,
        note=note,
        reference_label=reference_label,
    )



def direction_source(case: CaseCandidate) -> torch.Tensor:
    if case.experiment == "missing" and case.c_reference is not None:
        return case.c_reference
    return case.c_before


def transition_masks(case: CaseCandidate):
    source = direction_source(case)
    p2n = pos_to_neg_mask(source, case.c_after, case.c_gt, case.mask)
    n2p = neg_to_pos_mask(source, case.c_after, case.c_gt, case.mask)
    return p2n, n2p


def has_both_directions(case: CaseCandidate) -> bool:
    return case.pos_to_neg_count > 0 and case.neg_to_pos_count > 0


def direction_balance(case: CaseCandidate) -> int:
    return min(case.pos_to_neg_count, case.neg_to_pos_count)

def _rank_indices(indices: List[int], case: CaseCandidate) -> List[int]:
    def key(idx: int):
        before_value = direction_source(case)[idx]
        l1_gain = abs(float(before_value) - float(case.c_gt[idx])) - abs(float(case.c_after[idx]) - float(case.c_gt[idx]))
        movement = abs(float(case.c_after[idx]) - float(before_value))
        selected = 1.0 if (case.selected_mask is not None and bool(case.selected_mask[idx])) else 0.0
        return (selected, l1_gain, movement)
    return sorted(indices, key=key, reverse=True)


def top_concept_indices(case: CaseCandidate, max_items: int) -> List[int]:
    p2n_mask, n2p_mask = transition_masks(case)
    p2n = _rank_indices(torch.where(p2n_mask)[0].tolist(), case)
    n2p = _rank_indices(torch.where(n2p_mask)[0].tolist(), case)
    improved = torch.where(improved_mask(direction_source(case), case.c_after, case.c_gt, case.mask, 0.0))[0].tolist()

    half = max(1, max_items // 2)
    selected = p2n[:half] + n2p[:half]

    # Fill missing slots while preserving both directions as much as possible.
    direction_pool = [i for i in (p2n + n2p) if i not in selected]
    closer_pool = [i for i in _rank_indices(improved, case) if i not in selected and i not in direction_pool]
    selected += direction_pool[: max_items - len(selected)]
    selected += closer_pool[: max_items - len(selected)]
    return selected[:max_items]


def load_display_image(path: Optional[Path]):
    if path is None or not path.exists():
        return None
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


def pred_symbol(value: torch.Tensor) -> str:
    return "1" if float(value) >= 0.5 else "0"


def display_before_symbol(case: CaseCandidate, idx: int) -> str:
    return pred_symbol(direction_source(case)[idx])


def concept_direction(case: CaseCandidate, idx: int) -> str:
    p2n, n2p = transition_masks(case)
    if bool(p2n[idx]):
        return "1→0"
    if bool(n2p[idx]):
        return "0→1"
    return f"{pred_symbol(direction_source(case)[idx])}→{pred_symbol(case.c_after[idx])}"


def badge_color(symbol: str, correct: Optional[bool], improved: bool = False) -> str:
    if symbol == "?":
        return "#f2d36b"
    if correct is True:
        return "#58b96a"
    if improved:
        return "#f2d36b"
    return "#df6262"


def short_name(name: str, limit: int = 36) -> str:
    return name if len(name) <= limit else name[: limit - 3] + "..."


def draw_badge(ax, x: float, y: float, text: str, color: str, size: int = 11):
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=size,
        fontweight="bold",
        color="#111111",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=color, edgecolor="none"),
    )


def draw_concept_chip(ax, case: CaseCandidate, idx: int, x: float, y: float, width: float):
    gt = pred_symbol(case.c_gt[idx])
    before = display_before_symbol(case, idx)
    after = pred_symbol(case.c_after[idx])
    before_correct = None if before == "?" else (before == gt)
    after_correct = after == gt
    before_value = direction_source(case)[idx]
    l1_before = abs(float(before_value) - float(case.c_gt[idx]))
    l1_after = abs(float(case.c_after[idx]) - float(case.c_gt[idx]))
    improved = l1_after < l1_before

    ax.text(x, y + 0.023, short_name(display_name(case.concept_names[idx])), ha="left", va="center", fontsize=8.2, color="#242424")
    ax.text(x, y - 0.014, concept_direction(case, idx), ha="left", va="center", fontsize=8.0, color="#666666")
    draw_badge(ax, x + width - 0.165, y, gt, "#d8d8d8", size=9)
    ax.text(x + width - 0.165, y - 0.039, "GT", ha="center", va="center", fontsize=6.5, color="#666666")
    draw_badge(ax, x + width - 0.095, y, before, badge_color(before, before_correct), size=11)
    ax.text(x + width - 0.062, y, "→", ha="center", va="center", fontsize=12, color="#4a4a4a")
    draw_badge(ax, x + width - 0.027, y, after, badge_color(after, after_correct, improved=improved), size=11)


def split_display_indices(case: CaseCandidate, indices: List[int]):
    p2n = [i for i in indices if concept_direction(case, i) == "1→0"]
    n2p = [i for i in indices if concept_direction(case, i) == "0→1"]
    other = [i for i in indices if i not in p2n and i not in n2p]
    return p2n, n2p, other


def format_metric(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def draw_metric_card(ax, x: float, y: float, w: float, h: float, title: str, before: float, after: float, lower_better: bool = False):
    improved = after < before if lower_better else after > before
    color = "#2f8f4e" if improved else "#a84646"
    bg = "#eef8f0" if improved else "#fbefef"
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=0.8,
        edgecolor="#dddddd",
        facecolor=bg,
    )
    ax.add_patch(patch)
    ax.text(x + 0.018, y + h - 0.026, title, ha="left", va="top", fontsize=7.6, color="#555555")
    ax.text(
        x + 0.018,
        y + 0.027,
        f"{format_metric(before)} → {format_metric(after)}",
        ha="left",
        va="bottom",
        fontsize=12.5,
        fontweight="bold",
        color=color,
    )


def experiment_title(name: str) -> str:
    mapping = {
        "raw_refinement": "Raw concept refinement",
        "flip": "Hard flip recovery",
        "missing": "Missing concept recovery",
        "uncertainty_recovery": "Uncertainty-only recovery",
        "random_uncertainty_recovery": "Random uncertainty recovery",
    }
    return mapping.get(name, name)


def plot_case(case: CaseCandidate, out_dir: Path, top_concepts: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    indices = top_concept_indices(case, top_concepts)
    if not indices:
        indices = list(range(min(top_concepts, len(case.concept_names))))

    image = load_display_image(case.image_path)
    fig = plt.figure(figsize=(12.6, 8.0), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[0.95, 1.85], wspace=0.08)

    ax_img = fig.add_subplot(gs[0, 0])
    if image is not None:
        ax_img.imshow(image)
    else:
        placeholder = "non-image vector sample" if case.dataset == "synthetic" else "image not found"
        ax_img.text(0.5, 0.5, placeholder, ha="center", va="center")
    ax_img.axis("off")
    ax_img.set_title(
        f"{experiment_title(case.experiment)}\n"
        f"GT: {label_name(case.class_names, case.label)}\n"
        f"Before: {label_name(case.class_names, case.pred_before)}\n"
        f"After: {label_name(case.class_names, case.pred_after)}",
        fontsize=10,
        color="#202020",
        pad=10,
    )

    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.02, 0.972, experiment_title(case.experiment), fontsize=17, fontweight="bold", color="#1d1d1d", ha="left")
    ax.text(
        0.02,
        0.936,
        f"Task prediction: {label_name(case.class_names, case.pred_before)} → {label_name(case.class_names, case.pred_after)}",
        fontsize=9.2,
        color="#4b4b4b",
        ha="left",
    )
    ax.text(
        0.02,
        0.912,
        f"Displayed concept repairs: 1→0 = {case.pos_to_neg_count}, 0→1 = {case.neg_to_pos_count}",
        fontsize=8.8,
        color="#666666",
        ha="left",
    )

    card_y = 0.805
    card_h = 0.085
    card_w = 0.225
    draw_metric_card(ax, 0.02, card_y, card_w, card_h, "Concept F1", case.concept_f1_before, case.concept_f1_after)
    draw_metric_card(ax, 0.265, card_y, card_w, card_h, "Concept Acc", case.concept_acc_before, case.concept_acc_after)
    draw_metric_card(ax, 0.51, card_y, card_w, card_h, "Concept L1", case.concept_l1_before, case.concept_l1_after, lower_better=True)
    draw_metric_card(ax, 0.755, card_y, card_w, card_h, "GT task prob", case.task_gt_prob_before, case.task_gt_prob_after)

    p2n, n2p, other = split_display_indices(case, indices)
    sections = []
    if p2n:
        sections.append(("1 → 0   false positives removed", p2n, "#f8eeee"))
    if n2p:
        sections.append(("0 → 1   false negatives recovered", n2p, "#eef7ef"))
    if other:
        title = "closer to ground truth"
        sections.append((title, other, "#fff8df"))

    y = 0.73
    chip_h = 0.054
    gap = 0.012
    for title, group, bg in sections:
        ax.text(0.02, y, title, fontsize=11.2, fontweight="bold", color="#333333", ha="left", va="center")
        y -= 0.030
        for idx in group:
            ax.add_patch(FancyBboxPatch(
                (0.015, y - chip_h / 2),
                0.96,
                chip_h,
                boxstyle="round,pad=0.004,rounding_size=0.014",
                facecolor=bg,
                edgecolor="#eeeeee",
                linewidth=0.8,
            ))
            draw_concept_chip(ax, case, idx, 0.04, y, 0.90)
            y -= chip_h + 0.006
        y -= gap

    fig.subplots_adjust(left=0.035, right=0.985, top=0.94, bottom=0.04, wspace=0.08)
    fig.savefig(out_dir / "case.png", dpi=220)
    plt.close(fig)

    if case.image_path is not None and case.image_path.exists():
        suffix = case.image_path.suffix or ".png"
        shutil.copy2(case.image_path, out_dir / f"original{suffix}")

    metadata = {
        "dataset": case.dataset,
        "experiment": case.experiment,
        "task_head": "h2",
        "global_index": case.global_index,
        "image_path": str(case.image_path) if case.image_path is not None else None,
        "label": case.label,
        "label_name": label_name(case.class_names, case.label),
        "pred_before": case.pred_before,
        "pred_before_name": label_name(case.class_names, case.pred_before),
        "pred_after": case.pred_after,
        "pred_after_name": label_name(case.class_names, case.pred_after),
        "pred_clean": case.pred_clean,
        "pred_clean_name": label_name(case.class_names, case.pred_clean) if case.pred_clean is not None else None,
        "score": case.score,
        "repaired_count": case.repaired_count,
        "improved_count": case.improved_count,
        "positive_improved_count": case.positive_improved_count,
        "pos_to_neg_count": case.pos_to_neg_count,
        "neg_to_pos_count": case.neg_to_pos_count,
        "task_margin_gain": case.task_margin_gain,
        "concept_f1_before": case.concept_f1_before,
        "concept_f1_after": case.concept_f1_after,
        "concept_acc_before": case.concept_acc_before,
        "concept_acc_after": case.concept_acc_after,
        "concept_l1_before": case.concept_l1_before,
        "concept_l1_after": case.concept_l1_after,
        "task_gt_prob_before": case.task_gt_prob_before,
        "task_gt_prob_after": case.task_gt_prob_after,
        "task_wrong_to_correct": case.task_wrong_to_correct,
        "note": case.note,
        "reference_label": case.reference_label,
        "shown_concepts": [],
    }
    for i in indices:
        displayed_before = direction_source(case)[i]
        before_correct = bool((displayed_before >= 0.5) == (case.c_gt[i] >= 0.5))
        after_correct = bool((case.c_after[i] >= 0.5) == (case.c_gt[i] >= 0.5))
        l1_before = abs(float(displayed_before) - float(case.c_gt[i]))
        l1_after = abs(float(case.c_after[i]) - float(case.c_gt[i]))
        metadata["shown_concepts"].append({
            "index": i,
            "name": case.concept_names[i],
            "direction": concept_direction(case, i),
            "gt": float(case.c_gt[i]),
            "before": float(displayed_before),
            "corrupted_before": float(case.c_before[i]),
            "after": float(case.c_after[i]),
            "reference": float(case.c_reference[i]) if case.c_reference is not None else None,
            "reference_label": case.reference_label if case.c_reference is not None else None,
            "reference_pred_binary": int(float(case.c_reference[i]) >= 0.5) if case.c_reference is not None else None,
            "reference_correct": bool((case.c_reference[i] >= 0.5) == (case.c_gt[i] >= 0.5)) if case.c_reference is not None else None,
            "u_before": float(case.u_before[i]) if case.u_before is not None else None,
            "u_after": float(case.u_after[i]) if case.u_after is not None else None,
            "u_intervention": (
                "increase" if (case.u_before is not None and case.u_after is not None and float(case.u_after[i]) > float(case.u_before[i]) + 1e-6)
                else "decrease" if (case.u_before is not None and case.u_after is not None and float(case.u_after[i]) < float(case.u_before[i]) - 1e-6)
                else "same" if case.u_before is not None and case.u_after is not None
                else None
            ),
            "gt_binary": int(float(case.c_gt[i]) >= 0.5),
            "before_display": display_before_symbol(case, i),
            "before_pred_binary": int(float(displayed_before) >= 0.5),
            "after_pred_binary": int(float(case.c_after[i]) >= 0.5),
            "before_correct": before_correct,
            "after_correct": after_correct,
            "l1_before": l1_before,
            "l1_after": l1_after,
            "l1_improved": bool(l1_after < l1_before),
            "masked": bool(case.mask[i]),
            "selected_uncertainty": bool(case.selected_mask[i]) if case.selected_mask is not None else None,
        })
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


@torch.no_grad()
def collect_cases_for_dataset(dataset_name: str, args) -> Dict[str, List[CaseCandidate]]:
    config_path = DATASET_TO_CONFIG[dataset_name]
    configs = build_configs(config_path, args.device)
    ckpt = PROJECT_ROOT / "checkpoints" / dataset_name / "last.pt"
    model, datamodule, device = build_model_and_datamodule(configs, str(ckpt), args.split)
    loader = get_eval_dataloader(datamodule, args.split)
    dataset = loader.dataset
    concept_names = concept_names_from_datamodule(datamodule, configs.data.n_concepts)
    class_names = class_names_from_datamodule(datamodule, configs.data.n_classes)
    experiments = [x.strip() for x in args.experiments.split(",") if x.strip()]
    out = {exp: [] for exp in experiments}
    seen = 0

    for batch_idx, batch in enumerate(loader):
        if args.num_batches > 0 and batch_idx >= args.num_batches:
            break
        x, y, c = batch
        x = x.to(device)
        y = y.to(device)
        c = c.to(device).float()

        _, _, c_raw, u_raw = extract_raw_concepts(model, x)
        c_raw_refined, _ = refine_concepts_from_prob(model, c_raw, u_raw)
        logits_clean = predict_y_h2(model, c_raw_refined)
        y_clean = logits_clean.argmax(dim=1)

        if "raw_refinement" in out:
            raw_wrong_mask = (c_raw >= 0.5) != (c >= 0.5)
            logits_before = predict_y_h2(model, c_raw)
            logits_after = predict_y_h2(model, c_raw_refined)
            append_batch_candidates(
                out["raw_refinement"], dataset_name, "raw_refinement", seen, dataset, y,
                logits_before, logits_after, y_clean, class_names, concept_names, c,
                c_raw, c_raw_refined, None, u_raw, u_raw, raw_wrong_mask, None,
                "Raw concept predictions corrected by the relation refinement network",
                "raw c", args.min_l1_improvement,
            )

        if "flip" in out:
            c_flip, mask = hard_flip(c_raw, args.flip_ratio)
            u_flip = build_uncertainty_for_corruption(u_raw, mask, changed_value=0.95, unchanged_mode="keep")
            c_flip_refined, _ = refine_concepts_from_prob(model, c_flip, u_flip)
            logits_before = predict_y_h2(model, c_flip)
            logits_after = predict_y_h2(model, c_flip_refined)
            append_batch_candidates(
                out["flip"], dataset_name, "flip", seen, dataset, y, logits_before, logits_after, y_clean,
                class_names, concept_names, c, c_flip, c_flip_refined, c_raw, None, None, mask, None,
                "Hard-flipped concept predictions are refined", "clean raw c", args.min_l1_improvement,
            )

        if "missing" in out:
            c_missing, mask = missing(c_raw, args.missing_ratio, args.missing_value)
            u_missing = build_uncertainty_for_corruption(u_raw, mask, changed_value=0.95, unchanged_mode="keep")
            c_missing_refined, _ = refine_concepts_from_prob(model, c_missing, u_missing)
            logits_before = predict_y_h2(model, c_missing)
            logits_after = predict_y_h2(model, c_missing_refined)
            append_batch_candidates(
                out["missing"], dataset_name, "missing", seen, dataset, y, logits_before, logits_after, y_clean,
                class_names, concept_names, c, c_missing, c_missing_refined, c_raw, None, None, mask, None,
                "Missing concept values are hidden; raw concept predictions are shown as the before state", "clean raw c", args.min_l1_improvement,
            )

        if "uncertainty_recovery" in out:
            gt_bin = c >= 0.5
            clean_bin = c_raw >= 0.5
            clean_correct = clean_bin == gt_bin
            clean_wrong = ~clean_correct
            low_u = u_raw <= args.wrong_low_uncertainty_threshold
            high_u = u_raw >= args.correct_high_uncertainty_threshold
            wrong_candidate = clean_correct & low_u
            correct_candidate = clean_wrong & high_u
            wrong_corrupt = sample_subset(wrong_candidate, args.recovery_corruption_ratio)
            correct_corrupt = sample_subset(correct_candidate, args.recovery_corruption_ratio)
            corruption_mask = wrong_corrupt | correct_corrupt
            c_recovery_raw = corrupt_for_recovery(c_raw, corruption_mask)
            c_baseline_refined, _ = refine_concepts_from_prob(model, c_recovery_raw, u_raw)
            raw_wrong = (c_recovery_raw >= 0.5) != gt_bin
            raw_correct = ~raw_wrong
            eligible_wrong = corruption_mask & raw_wrong
            eligible_correct = corruption_mask & raw_correct
            u_intervened, selected_wrong, selected_correct = apply_uncertainty_intervention(
                u_raw, eligible_wrong, eligible_correct, args.recovery_intervention_ratio
            )
            selected = selected_wrong | selected_correct
            c_intervened_refined, _ = refine_concepts_from_prob(model, c_recovery_raw, u_intervened)
            logits_before = predict_y_h2(model, c_baseline_refined)
            logits_after = predict_y_h2(model, c_intervened_refined)
            append_batch_candidates(
                out["uncertainty_recovery"], dataset_name, "uncertainty_recovery", seen, dataset, y,
                logits_before, logits_after, y_clean, class_names, concept_names, c,
                c_baseline_refined, c_intervened_refined, c_recovery_raw, u_raw, u_intervened,
                selected, selected,
                "Only uncertainty is changed; concept values are unchanged before refinement",
                "corrupted c unchanged by uncertainty intervention", args.min_l1_improvement,
            )

        if "random_uncertainty_recovery" in out:
            random_corruption_mask = sample_subset(
                torch.ones_like(c_raw, dtype=torch.bool),
                args.random_recovery_corruption_ratio,
            )
            c_random_recovery_raw = corrupt_for_recovery(c_raw, random_corruption_mask)
            c_random_baseline_refined, _ = refine_concepts_from_prob(model, c_random_recovery_raw, u_raw)
            raw_wrong = (c_random_recovery_raw >= 0.5) != (c >= 0.5)
            raw_correct = ~raw_wrong
            selected_wrong = sample_subset(raw_wrong, args.random_recovery_ratio)
            selected_correct = sample_subset(
                raw_correct,
                args.random_recovery_ratio * args.random_recovery_correct_ratio_scale,
            )
            selected = selected_wrong | selected_correct
            u_random_intervened = u_raw.clone()
            u_random_intervened[selected] = float(args.random_recovery_uncertainty_target)
            u_random_intervened = u_random_intervened.clamp(0.0, 1.0)
            c_random_intervened_refined, _ = refine_concepts_from_prob(
                model, c_random_recovery_raw, u_random_intervened
            )
            logits_before = predict_y_h2(model, c_random_baseline_refined)
            logits_after = predict_y_h2(model, c_random_intervened_refined)
            append_batch_candidates(
                out["random_uncertainty_recovery"], dataset_name, "random_uncertainty_recovery", seen, dataset, y,
                logits_before, logits_after, y_clean, class_names, concept_names, c,
                c_random_baseline_refined, c_random_intervened_refined, c_random_recovery_raw, u_raw, u_random_intervened,
                selected, selected,
                "Randomly selected uncertainty values are increased after random concept corruption",
                "randomly corrupted c unchanged by uncertainty intervention", args.min_l1_improvement,
            )

        seen += x.shape[0]

    return out


def append_batch_candidates(
    target: List[CaseCandidate],
    dataset_name: str,
    experiment: str,
    seen: int,
    dataset,
    y: torch.Tensor,
    logits_before: torch.Tensor,
    logits_after: torch.Tensor,
    y_clean: torch.Tensor,
    class_names: List[str],
    concept_names: List[str],
    c_gt: torch.Tensor,
    c_before: torch.Tensor,
    c_after: torch.Tensor,
    c_reference: Optional[torch.Tensor],
    u_before: Optional[torch.Tensor],
    u_after: Optional[torch.Tensor],
    mask: torch.Tensor,
    selected_mask: Optional[torch.Tensor],
    note: str,
    reference_label: str,
    min_l1_improvement: float,
    positive_only: bool = False,
):
    y_before = logits_before.argmax(dim=1)
    y_after = logits_after.argmax(dim=1)
    for local_idx in range(y.shape[0]):
        global_idx = seen + local_idx
        candidate = make_candidate(
            dataset_name=dataset_name,
            experiment=experiment,
            global_index=global_idx,
            image_path=dataset_image_path(dataset, global_idx),
            y=y[local_idx],
            y_before=y_before[local_idx],
            y_after=y_after[local_idx],
            y_clean=y_clean[local_idx],
            logits_before=logits_before[local_idx : local_idx + 1],
            logits_after=logits_after[local_idx : local_idx + 1],
            class_names=class_names,
            concept_names=concept_names,
            c_gt=c_gt[local_idx],
            c_before=c_before[local_idx],
            c_after=c_after[local_idx],
            c_reference=c_reference[local_idx] if c_reference is not None else None,
            u_before=u_before[local_idx] if u_before is not None else None,
            u_after=u_after[local_idx] if u_after is not None else None,
            mask=mask[local_idx],
            selected_mask=selected_mask[local_idx] if selected_mask is not None else None,
            note=note,
            reference_label=reference_label,
            min_l1_improvement=min_l1_improvement,
            positive_only=positive_only,
        )
        if candidate is not None:
            target.append(candidate)


def select_representative_cases(cases: List[CaseCandidate], args) -> List[CaseCandidate]:
    preferred_order = ["wbc", "cub112", "synthetic", "skin", "chexpert"]
    requested = [x.strip() for x in args.datasets.split(",") if x.strip()]
    preferred = [d for d in preferred_order if d in requested] + [d for d in requested if d not in preferred_order]

    def sort_key(case: CaseCandidate):
        f1_gain = case.concept_f1_after - case.concept_f1_before
        prob_gain = case.task_gt_prob_after - case.task_gt_prob_before
        return (
            1 if case.task_wrong_to_correct else 0,
            1 if has_both_directions(case) else 0,
            1 if f1_gain > 0 else 0,
            1 if prob_gain > 0 else 0,
            direction_balance(case),
            -(abs(case.pos_to_neg_count - case.neg_to_pos_count)),
            f1_gain,
            prob_gain,
            case.score,
        )

    ranked = sorted(cases, key=sort_key, reverse=True)
    selected: List[CaseCandidate] = []

    # First pass: one best repaired-concept case per requested dataset.
    for dataset in preferred:
        if len(selected) >= args.max_cases_per_experiment:
            break
        pool = [c for c in ranked if c.dataset == dataset and c not in selected]
        if pool:
            selected.append(pool[0])

    # Second pass: fill any remaining slots globally. The sort key still strongly
    # favors task wrong-to-correct and two-direction concept repairs.
    for case in ranked:
        if len(selected) >= args.max_cases_per_experiment:
            break
        if case not in selected:
            selected.append(case)

    return selected


def save_cases(all_cases: Dict[str, List[CaseCandidate]], args):
    output_root = PROJECT_ROOT / args.output_dir
    output_root.mkdir(parents=True, exist_ok=True)
    summary = {}
    for experiment, cases in all_cases.items():
        selected = select_representative_cases(cases, args)
        summary[experiment] = [
            {
                "dataset": c.dataset,
                "global_index": c.global_index,
                "score": c.score,
                "has_both_directions": has_both_directions(c),
                "direction_balance": direction_balance(c),
                "repaired_count": c.repaired_count,
                "improved_count": c.improved_count,
                "positive_improved_count": c.positive_improved_count,
                "pos_to_neg_count": c.pos_to_neg_count,
                "neg_to_pos_count": c.neg_to_pos_count,
                "concept_f1_before": c.concept_f1_before,
                "concept_f1_after": c.concept_f1_after,
                "task_gt_prob_before": c.task_gt_prob_before,
                "task_gt_prob_after": c.task_gt_prob_after,
                "task_wrong_to_correct": c.task_wrong_to_correct,
                "label": c.label,
                "pred_before": c.pred_before,
                "pred_after": c.pred_after,
            }
            for c in selected
        ]
        for rank, case in enumerate(selected, start=1):
            case_dir = output_root / experiment / f"{rank:02d}_{case.dataset}_idx{case.global_index}"
            plot_case(case, case_dir, args.top_concepts)

    with open(output_root / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[saved] {output_root}")
    print(f"[saved] {output_root / 'summary.json'}")

def main():
    args = parse_args()
    set_eval_seed(args.seed)
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    experiments = [x.strip() for x in args.experiments.split(",") if x.strip()]
    all_cases = {x: [] for x in experiments}
    for dataset_name in datasets:
        if dataset_name not in DATASET_TO_CONFIG:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        print(f"[scan] dataset={dataset_name}")
        dataset_cases = collect_cases_for_dataset(dataset_name, args)
        for experiment, cases in dataset_cases.items():
            print(f"[scan] dataset={dataset_name} experiment={experiment} candidates={len(cases)}")
            all_cases.setdefault(experiment, []).extend(cases)
    save_cases(all_cases, args)


if __name__ == "__main__":
    main()
