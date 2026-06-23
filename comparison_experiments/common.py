import json
import os
import random
import sys
import subprocess
from typing import Dict, List

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from configs import get_configs
from data import get_datamodules
from metrics import compute_concept_metric, compute_task_metric


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(False)


def resolve_device(device_arg=None, cfg_device=0):
    if not torch.cuda.is_available():
        return torch.device("cpu")
    if device_arg is not None:
        return torch.device(f"cuda:{device_arg}" if str(device_arg).isdigit() else str(device_arg))
    if isinstance(cfg_device, int):
        return torch.device(f"cuda:{cfg_device}")
    if isinstance(cfg_device, str) and cfg_device.isdigit():
        return torch.device(f"cuda:{cfg_device}")
    if isinstance(cfg_device, str) and cfg_device.startswith("cuda"):
        return torch.device(cfg_device)
    return torch.device("cuda:0")


def load_project_configs():
    return get_configs()


def build_datamodule(cfgs):
    dm = get_datamodules(cfgs)
    dm.setup("fit")
    return dm


def get_test_loader(datamodule, fallback_loader=None):
    try:
        datamodule.setup("test")
        return datamodule.test_dataloader()
    except Exception:
        if fallback_loader is None:
            raise
        return fallback_loader


def save_json(obj: Dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print(f"[saved] {path}")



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
            print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
        raise subprocess.CalledProcessError(result.returncode, cmd)


def output_root(exp_name: str, method: str) -> str:
    return os.path.join("comparison_experiments", "outputs", exp_name, method)


def output_subdir(root: str, *parts: str) -> str:
    path = os.path.join(root, *parts)
    os.makedirs(path, exist_ok=True)
    return path


def training_output_dirs(root: str):
    return {
        "checkpoints": output_subdir(root, "checkpoints"),
        "reports": output_subdir(root, "reports"),
    }


def relation_plugin_output_dir(root: str, experiment: str) -> str:
    return output_subdir(root, "relation_plugin", experiment)


def concept_imbalance_weights(loader, device, zero_positive_weight=1.0):
    """Dataset-adapted variant of ConceptBottleneck's per-attribute weights.

    The official CUB helper computes ``n / positives - 1`` and implicitly
    assumes every attribute appears at least once in the training split. That
    assumption is false for some local datasets (e.g. SkinCon), where directly
    clamping ``positives`` to one would assign absent concepts an enormous
    artificial weight. Concepts with no positive training examples carry no
    learnable positive signal, so we keep them neutral instead.
    """
    positives, total = None, 0
    for batch in loader:
        _, _, c = batch[:3]
        c = c.float().to(device)
        positives = c.sum(0) if positives is None else positives + c.sum(0)
        total += c.shape[0]

    if positives is None:
        raise ValueError("Cannot compute concept weights from an empty loader.")

    weights = torch.full_like(positives, float(zero_positive_weight))
    present = positives > 0
    weights[present] = (float(total) / positives[present] - 1.0).clamp_min(0.0)
    return weights


@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()
    all_c_prob: List[torch.Tensor] = []
    all_y_prob: List[torch.Tensor] = []
    all_c_true: List[torch.Tensor] = []
    all_y_true: List[torch.Tensor] = []

    for batch in loader:
        x, y, c = batch[:3]
        x = x.to(device)
        out = model(x)
        all_c_prob.append(out["c_prob"].detach().cpu())
        all_y_prob.append(torch.softmax(out["y_logits"], dim=1).detach().cpu())
        all_c_true.append(c.float().cpu())
        all_y_true.append(y.cpu())

    c_prob = torch.cat(all_c_prob, dim=0)
    y_prob = torch.cat(all_y_prob, dim=0)
    c_true = torch.cat(all_c_true, dim=0)
    y_true = torch.cat(all_y_true, dim=0)

    c_acc, c_f1 = compute_concept_metric(c_prob, c_true)
    y_acc, y_f1 = compute_task_metric(y_prob, y_true)
    return {
        "c_acc": float(c_acc),
        "c_f1": float(c_f1),
        "y_acc": float(y_acc),
        "y_f1": float(y_f1),
    }


def checkpoint_payload(model, cfgs, method, epoch, metrics, protocol=None):
    payload = {
        "state_dict": model.state_dict(),
        "method": method,
        "epoch": epoch,
        "metrics": metrics,
        "n_concepts": cfgs.data.n_concepts,
        "n_classes": cfgs.data.n_classes,
        "backbone": cfgs.model.backbone,
    }
    if protocol is not None:
        payload["protocol"] = protocol
    return payload
