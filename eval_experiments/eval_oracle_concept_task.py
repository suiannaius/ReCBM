import argparse
import json
import os
import random
import sys
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from configs import get_configs
from data import get_datamodules
from metrics import compute_task_metric_from_pred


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


class OracleConceptTaskHead(nn.Module):
    def __init__(self, n_concepts: int, n_classes: int, hidden_dim: int = 0, dropout: float = 0.0):
        super().__init__()
        if hidden_dim <= 0:
            self.net = nn.Linear(n_concepts, n_classes)
        else:
            self.net = nn.Sequential(
                nn.Linear(n_concepts, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_classes),
            )

    def forward(self, c):
        return self.net(c)


def make_class_weights(y: torch.Tensor, n_classes: int, device: torch.device):
    counts = torch.bincount(y, minlength=n_classes).float()
    weights = counts.sum() / (counts.clamp_min(1.0) * n_classes)
    return weights.to(device)


@torch.no_grad()
def evaluate(model: nn.Module, c: torch.Tensor, y: torch.Tensor, device: torch.device) -> Dict[str, float]:
    model.eval()
    logits = model(c.to(device))
    pred = torch.argmax(logits, dim=-1).cpu()
    acc, f1 = compute_task_metric_from_pred(pred, y)
    loss = F.cross_entropy(logits.cpu(), y).item()
    return {"acc": float(acc), "f1": float(f1), "loss": float(loss)}


def majority_baseline(y_train: torch.Tensor, y_eval: torch.Tensor) -> Dict[str, float]:
    majority_class = int(torch.bincount(y_train).argmax().item())
    pred = torch.full_like(y_eval, majority_class)
    acc, f1 = compute_task_metric_from_pred(pred, y_eval)
    return {"acc": float(acc), "f1": float(f1), "majority_class": majority_class}


def save_outputs(result: Dict, save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    table_path = os.path.splitext(save_path)[0] + "_table.tsv"
    keys = [
        "oracle_train_acc",
        "oracle_val_acc",
        "oracle_test_acc",
        "oracle_train_f1",
        "oracle_val_f1",
        "oracle_test_f1",
        "majority_val_acc",
        "majority_test_acc",
    ]
    summary = result["summary"]
    with open(table_path, "w", encoding="utf-8") as f:
        f.write("\t".join(keys) + "\n")
        f.write("\t".join(f"{float(summary[k]):.6f}" for k in keys) + "\n")
    print(f"[saved] {save_path}")
    print(f"[saved] {table_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate an oracle task classifier using only ground-truth concepts."
    )
    parser.add_argument("--configs", type=str, required=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=0, help="0 means linear classifier.")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--save-path", type=str, default=None)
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

    device = resolve_device(args.device)
    model = OracleConceptTaskHead(
        n_concepts=configs.data.n_concepts,
        n_classes=configs.data.n_classes,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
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
    best_state = None
    best_epoch = -1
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
    majority_val = majority_baseline(y_train, y_val)
    majority_test = majority_baseline(y_train, y_test)

    summary = {
        "oracle_train_acc": train_metrics["acc"],
        "oracle_val_acc": val_metrics["acc"],
        "oracle_test_acc": test_metrics["acc"],
        "oracle_train_f1": train_metrics["f1"],
        "oracle_val_f1": val_metrics["f1"],
        "oracle_test_f1": test_metrics["f1"],
        "majority_val_acc": majority_val["acc"],
        "majority_test_acc": majority_test["acc"],
        "majority_class": majority_val["majority_class"],
        "best_epoch": best_epoch,
    }

    result = {
        "experiment": "oracle_concept_task",
        "config": {
            "script_args": vars(args),
            "dataset": configs.data.dataset,
            "n_concepts": configs.data.n_concepts,
            "n_classes": configs.data.n_classes,
            "class_weights": None if class_weights is None else class_weights.detach().cpu().tolist(),
        },
        "summary": summary,
        "metrics": {
            "train": train_metrics,
            "val": val_metrics,
            "test": test_metrics,
            "majority_val": majority_val,
            "majority_test": majority_test,
        },
        "notes": {
            "protocol": "Train a task classifier using only ground-truth concepts c_gt as input.",
            "interpretation": (
                "If oracle c_gt -> y is low, the current concept set is not sufficient "
                "for the task label or the concept labels are too noisy."
            ),
        },
    }

    print("\n[oracle c_gt -> y]")
    print(f"best_epoch: {best_epoch}")
    print(f"train acc/f1: {train_metrics['acc']:.6f} / {train_metrics['f1']:.6f}")
    print(f"val   acc/f1: {val_metrics['acc']:.6f} / {val_metrics['f1']:.6f}")
    print(f"test  acc/f1: {test_metrics['acc']:.6f} / {test_metrics['f1']:.6f}")
    print(f"majority val/test acc: {majority_val['acc']:.6f} / {majority_test['acc']:.6f}")

    if args.save_path is None:
        save_path = f"eval_results/{configs.data.dataset}/oracle_concept_task.json"
    else:
        save_path = args.save_path
    save_outputs(result, save_path)


if __name__ == "__main__":
    main()
