import argparse
import json
import os
import random
import sys
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from configs import get_configs
from data import get_datamodules
from metrics import compute_task_metric_from_pred
from models.crf import TaskHeadFromConceptProb


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device_arg: str):
    if device_arg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def build_configs(config_argv):
    old_argv = sys.argv[:]
    try:
        sys.argv = [sys.argv[0]] + config_argv
        return get_configs()
    finally:
        sys.argv = old_argv


def get_loader(datamodule, split: str):
    if split == "train":
        return datamodule.train_dataloader()
    if split in ["val", "validation"]:
        return datamodule.val_dataloader()
    if split == "test":
        return datamodule.test_dataloader()
    raise ValueError(f"Unknown split: {split}")


@torch.no_grad()
def collect_concepts_and_labels(loader) -> Tuple[torch.Tensor, torch.Tensor]:
    concepts = []
    labels = []
    for batch in loader:
        _, y, c = batch[:3]
        concepts.append(c.float().cpu())
        labels.append(y.long().cpu())
    return torch.cat(concepts, dim=0), torch.cat(labels, dim=0)


def make_class_weights(y: torch.Tensor, n_classes: int, device: torch.device):
    counts = torch.bincount(y, minlength=n_classes).float()
    return (counts.sum() / (counts.clamp_min(1.0) * n_classes)).to(device)


@torch.no_grad()
def evaluate(model, c: torch.Tensor, y: torch.Tensor, device: torch.device) -> Dict[str, float]:
    model.eval()
    logits = model(c.to(device))
    pred = torch.argmax(logits, dim=-1).cpu()
    acc, f1 = compute_task_metric_from_pred(pred, y)
    loss = F.cross_entropy(logits.cpu(), y).item()
    return {"acc": float(acc), "f1": float(f1), "loss": float(loss)}


def main():
    parser = argparse.ArgumentParser(
        description="Train a task head on ground-truth concepts and save weights for CRF initialization."
    )
    parser.add_argument("--configs", type=str, required=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=0.0, help="Reserved for compatibility; current CRF head has no dropout.")
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--save-path", type=str, required=True)
    args, config_overrides = parser.parse_known_args()

    set_seed(args.seed)
    configs = build_configs(["--configs", args.configs] + config_overrides)
    datamodule = get_datamodules(configs)
    datamodule.setup(stage="fit")
    try:
        datamodule.setup(stage="test")
    except Exception:
        pass

    c_train, y_train = collect_concepts_and_labels(get_loader(datamodule, "train"))
    c_val, y_val = collect_concepts_and_labels(get_loader(datamodule, "val"))
    c_test, y_test = collect_concepts_and_labels(get_loader(datamodule, "test"))

    hidden_dim = args.hidden_dim
    if hidden_dim is None:
        hidden_dim = getattr(configs.model, "task_head_hidden_dim", None)
    if hidden_dim is not None:
        hidden_dim = int(hidden_dim)

    device = resolve_device(args.device)
    model = TaskHeadFromConceptProb(
        configs.data.n_concepts,
        configs.data.n_classes,
        hidden_dim=hidden_dim,
    ).to(device)

    class_weights = None
    if not args.no_class_weights:
        class_weights = make_class_weights(y_train, configs.data.n_classes, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_loader = DataLoader(
        TensorDataset(c_train, y_train),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )

    best_val_acc = -1.0
    best_epoch = -1
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(args.epochs):
        model.train()
        for c_batch, y_batch in train_loader:
            c_batch = c_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(c_batch)
            loss = F.cross_entropy(logits, y_batch, weight=class_weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        val_metrics = evaluate(model, c_val, y_val, device)
        if val_metrics["acc"] > best_val_acc:
            best_val_acc = val_metrics["acc"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    train_metrics = evaluate(model, c_train, y_train, device)
    val_metrics = evaluate(model, c_val, y_val, device)
    test_metrics = evaluate(model, c_test, y_test, device)

    payload = {
        "task_head_state_dict": model.state_dict(),
        "state_dict": model.state_dict(),
        "metadata": {
            "n_concepts": int(configs.data.n_concepts),
            "n_classes": int(configs.data.n_classes),
            "hidden_dim": hidden_dim,
            "dataset": configs.data.dataset,
            "best_epoch": best_epoch,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "class_weights": None if class_weights is None else class_weights.detach().cpu().tolist(),
            "script_args": vars(args),
        },
    }

    save_dir = os.path.dirname(args.save_path)
    if save_dir != "":
        os.makedirs(save_dir, exist_ok=True)
    torch.save(payload, args.save_path)

    json_path = os.path.splitext(args.save_path)[0] + "_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload["metadata"], f, indent=2, ensure_ascii=False)

    print("\n[oracle task head c_gt -> y]")
    print(f"best_epoch: {best_epoch}")
    print(f"train acc/f1: {train_metrics['acc']:.6f} / {train_metrics['f1']:.6f}")
    print(f"val   acc/f1: {val_metrics['acc']:.6f} / {val_metrics['f1']:.6f}")
    print(f"test  acc/f1: {test_metrics['acc']:.6f} / {test_metrics['f1']:.6f}")
    print(f"[saved] {args.save_path}")
    print(f"[saved] {json_path}")


if __name__ == "__main__":
    main()
