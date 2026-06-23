import argparse
import json
import os
import sys

import torch
from tqdm import tqdm

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
for path in [PROJECT_ROOT, CURRENT_DIR]:
    if path not in sys.path:
        sys.path.insert(0, path)

from configs import get_configs
from data import get_datamodules
from metrics import compute_concept_metric, compute_task_metric_from_pred
from comparison_experiments.models.ecbm import OfficialECBM, EBMLossLabel, EBMLossConcept
from comparison_experiments.common import output_root, training_output_dirs


def parse_args():
    parser = argparse.ArgumentParser("Train official ECBM on local datasets")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--hid-size", type=int, default=512)
    parser.add_argument("--lambda-xy", type=float, default=3.0)
    parser.add_argument("--lambda-xc", type=float, default=1.0)
    parser.add_argument("--lambda-cy", type=float, default=1.0)
    parser.add_argument("--cy-permute-prob", type=float, default=0.2)
    parser.add_argument("--cy-perturb-prob", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=4.0e-5)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adam", "adamw"])
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--eval-every", type=int, default=1)
    # Official ECBM GradientInference defaults.
    parser.add_argument("--inference-lr-c", type=float, default=0.1)
    parser.add_argument("--inference-lr-y", type=float, default=0.1)
    parser.add_argument("--inference-lambda-xy", type=float, default=1.0)
    parser.add_argument("--inference-lambda-xc", type=float, default=1.0)
    parser.add_argument("--inference-lambda-cy", type=float, default=0.01)
    parser.add_argument("--inference-patience", type=int, default=10)
    parser.add_argument("--inference-delta", type=float, default=1.0)
    args, _ = parser.parse_known_args()
    return args


def set_seed(seed):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg, cfg_device):
    if not torch.cuda.is_available():
        return torch.device("cpu")
    if device_arg is not None:
        return torch.device(f"cuda:{device_arg}" if str(device_arg).isdigit() else str(device_arg))
    return torch.device(f"cuda:{cfg_device}" if isinstance(cfg_device, int) else str(cfg_device))


def build_optimizer(model, args):
    params = filter(lambda p: p.requires_grad, model.parameters())
    if args.optimizer == "adam":
        return torch.optim.Adam(params, lr=args.lr, betas=(0.9, 0.9), weight_decay=args.weight_decay)
    if args.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    return torch.optim.SGD(params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)


def run_epoch(model, loader, device, loss_label, loss_concept, args, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = total_xy = total_cy = total_xc = 0.0
    count = 0
    pred_xy_all, pred_cy_all, pred_cy_from_pred_c_all, pred_c_all, c_all, y_all = [], [], [], [], [], []
    concept_correct = concept_total = 0

    iterator = tqdm(loader, leave=False, desc="train" if is_train else "eval")
    for batch in iterator:
        x, y, c = batch[:3]
        concept_mask = batch[3] if len(batch) > 3 else torch.ones_like(c)
        x, y, c = x.to(device), y.to(device), c.float().to(device)
        concept_mask = concept_mask.float().to(device)
        # Faithful to official LitModel: validation and test also call is_train=True.
        out_xy, out_cy, out_c = model(x, c, is_train=True, use_cy=True)
        cls_loss = loss_label(out_xy, y)
        cy_loss = loss_label(out_cy, y)
        cpt_loss = loss_concept(out_c, c)
        if is_train:
            loss = args.lambda_xc * cpt_loss + args.lambda_xy * cls_loss + args.lambda_cy * cy_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        else:
            # Official validation loss is unweighted c + xy + cy.
            loss = cpt_loss + cls_loss + cy_loss

        bsz = x.size(0)
        total_loss += float(loss.detach().cpu()) * bsz
        total_xy += float(cls_loss.detach().cpu()) * bsz
        total_cy += float(cy_loss.detach().cpu()) * bsz
        total_xc += float(cpt_loss.detach().cpu()) * bsz
        count += bsz

        pred_xy = torch.argmin(out_xy, dim=1)
        pred_cy = torch.argmin(out_cy, dim=1)
        pred_c = torch.argmin(out_c, dim=2)
        # Fair concept-path evaluation: x->c predictions, then predicted c->y.
        out_cy_from_pred_c = model.energy_model.cy_energy_from_concepts(pred_c)
        pred_cy_from_pred_c = torch.argmin(out_cy_from_pred_c, dim=1)
        pred_xy_all.append(pred_xy.cpu())
        pred_cy_all.append(pred_cy.cpu())
        pred_cy_from_pred_c_all.append(pred_cy_from_pred_c.cpu())
        pred_c_all.append(pred_c.cpu())
        c_all.append(c.long().cpu())
        y_all.append(y.cpu())
        concept_correct += int((pred_c == c.long()).sum().item())
        concept_total += c.numel()

    pred_xy = torch.cat(pred_xy_all)
    pred_cy = torch.cat(pred_cy_all)
    pred_cy_from_pred_c = torch.cat(pred_cy_from_pred_c_all)
    pred_c = torch.cat(pred_c_all)
    c_true = torch.cat(c_all)
    y_true = torch.cat(y_all)
    c_acc_macro, c_f1 = compute_concept_metric(pred_c.float(), c_true.float())
    y_xy_acc, y_xy_f1 = compute_task_metric_from_pred(pred_xy, y_true)
    y_cy_acc, y_cy_f1 = compute_task_metric_from_pred(pred_cy, y_true)
    y_pred_cy_acc, y_pred_cy_f1 = compute_task_metric_from_pred(pred_cy_from_pred_c, y_true)
    c_overall_acc = float((pred_c == c_true).all(dim=1).float().mean().item())
    return {
        "loss": total_loss / max(count, 1),
        "loss_xy": total_xy / max(count, 1),
        "loss_cy": total_cy / max(count, 1),
        "loss_xc": total_xc / max(count, 1),
        "c_acc": float(c_acc_macro),
        "c_f1": float(c_f1),
        "c_overall_acc": c_overall_acc,
        "y_xy_acc": y_xy_acc,
        "y_xy_f1": y_xy_f1,
        "y_cy_acc": y_cy_acc,
        "y_cy_f1": y_cy_f1,
        "y_pred_cy_acc": y_pred_cy_acc,
        "y_pred_cy_f1": y_pred_cy_f1,
    }


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def report_metrics(metrics):
    """Standard public report: x->predicted c, then predicted c->y."""
    return {
        "c_acc": float(metrics["c_acc"]),
        "c_f1": float(metrics["c_f1"]),
        "y_acc": float(metrics["y_pred_cy_acc"]),
        "y_f1": float(metrics["y_pred_cy_f1"]),
    }


class OfficialGradientEarlyStopping:
    """Port of xmed-lab/ECBM/utils.py::EarlyStopping."""
    def __init__(self, patience=10, delta=1.0):
        self.patience = int(patience)
        self.delta = float(delta)
        self.reset()

    def reset(self):
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def step(self, xy_energy_mean):
        score = -float(xy_energy_mean.detach().cpu())
        if self.best_score is None:
            self.best_score = score
        elif score <= self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0


def official_gradient_inference_metrics(cfgs, checkpoint_path, loader, device, args):
    """Dataset/backbone-adapted port of official ECBM GradientInference.

    During official inference, network weights are frozen while batch-shaped
    ``y_prob`` and ``c_prob`` logits are optimized against the three energies.
    """
    model = OfficialECBM(
        cfgs,
        hid_size=args.hid_size,
        cy_perturb_prob=args.cy_perturb_prob,
        cy_permute_prob=args.cy_permute_prob,
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    pred_y_all, true_y_all, pred_c_all, true_c_all = [], [], [], []
    for batch in tqdm(loader, leave=False, desc="official gradient inference"):
        x, y, c = batch[:3]
        concept_mask = batch[3] if len(batch) > 3 else torch.ones_like(c)
        x, y, c = x.to(device), y.to(device), c.float().to(device)
        concept_mask = concept_mask.float().to(device)
        batch_size = x.shape[0]
        # Match official GradientInference.inference initialization.
        model.energy_model.y_prob = torch.nn.Parameter(
            torch.zeros(batch_size, int(cfgs.data.n_classes), 1, device=device)
        )
        model.energy_model.c_prob = torch.nn.Parameter(
            torch.zeros(batch_size, int(cfgs.data.n_concepts), 2, device=device)
        )
        optimizer = torch.optim.Adam(
            [
                {"params": [model.energy_model.c_prob], "lr": args.inference_lr_c},
                {"params": [model.energy_model.y_prob], "lr": args.inference_lr_y},
            ]
        )
        stopper = OfficialGradientEarlyStopping(args.inference_patience, args.inference_delta)
        while not stopper.early_stop:
            optimizer.zero_grad()
            out_xy, out_cy, out_c, _ = model(x, c, is_train=False, use_cy=True)
            cpt_loss = out_c.new_zeros([])
            for i in range(out_c.shape[1]):
                cpt_loss = cpt_loss + out_c[:, i, :].mean()
            loss = (
                args.inference_lambda_xy * out_xy.mean()
                + args.inference_lambda_xc * cpt_loss
                + args.inference_lambda_cy * out_cy.mean()
            )
            stopper.step(out_xy.mean())
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            _, _, _, (y_prob, c_prob) = model(x, c, is_train=False, use_cy=False)
            pred_y_all.append(torch.argmax(y_prob, dim=1).squeeze(-1).cpu())
            pred_c_all.append(torch.argmax(c_prob, dim=2).cpu())
            true_y_all.append(y.cpu())
            true_c_all.append(c.long().cpu())

    pred_y = torch.cat(pred_y_all)
    pred_c = torch.cat(pred_c_all)
    true_y = torch.cat(true_y_all)
    true_c = torch.cat(true_c_all)
    c_acc, c_f1 = compute_concept_metric(pred_c.float(), true_c.float())
    y_acc, y_f1 = compute_task_metric_from_pred(pred_y, true_y)
    return {
        "c_acc": float(c_acc),
        "c_f1": float(c_f1),
        "y_acc": float(y_acc),
        "y_f1": float(y_f1),
    }


def main():
    args = parse_args()
    cfgs = get_configs()
    set_seed(cfgs.seed)
    device = resolve_device(args.device, cfgs.device)

    dm = get_datamodules(cfgs)
    dm.setup("fit")
    train_loader, val_loader = dm.train_dataloader(), dm.val_dataloader()
    try:
        dm.setup("test")
        test_loader = dm.test_dataloader()
    except Exception:
        test_loader = val_loader

    model = OfficialECBM(
        cfgs,
        hid_size=args.hid_size,
        cy_perturb_prob=args.cy_perturb_prob,
        cy_permute_prob=args.cy_permute_prob,
    ).to(device)
    loss_label, loss_concept = EBMLossLabel(), EBMLossConcept()
    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)

    save_dir = args.save_dir or output_root(cfgs.exp_name, "ecbm")
    out_dirs = training_output_dirs(save_dir)
    best_path, last_path = os.path.join(out_dirs["checkpoints"], "best.pt"), os.path.join(out_dirs["checkpoints"], "last.pt")
    best_val_loss = float("inf")
    history = []

    for epoch in range(args.epochs):
        train_metrics = run_epoch(model, train_loader, device, loss_label, loss_concept, args, optimizer=optimizer)
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()}}
        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            with torch.no_grad():
                val_metrics = run_epoch(model, val_loader, device, loss_label, loss_concept, args)
            row.update({f"val_{k}": v for k, v in val_metrics.items()})
            # Upstream scheduler monitors epoch_loss_epoch, i.e. training loss.
            scheduler.step(train_metrics["loss"])
            print(
                f"[ecbm] epoch={epoch:03d} "
                f"train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} "
                f"val_c_acc={val_metrics['c_acc']:.4f} "
                f"val_y_xy_acc={val_metrics['y_xy_acc']:.4f} "
                f"val_y_cy_acc={val_metrics['y_cy_acc']:.4f} "
                f"val_y_pred_cy_acc={val_metrics['y_pred_cy_acc']:.4f}"
            )
            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                torch.save({"state_dict": model.state_dict(), "epoch": epoch, "val_metrics": val_metrics}, best_path)
        history.append(row)

    torch.save({"state_dict": model.state_dict(), "epoch": args.epochs - 1}, last_path)

    last_checkpoint = torch.load(last_path, map_location=device)
    model.load_state_dict(last_checkpoint["state_dict"])
    with torch.no_grad():
        test_metrics_last = run_epoch(model, test_loader, device, loss_label, loss_concept, args)

    best_checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(best_checkpoint["state_dict"])
    with torch.no_grad():
        test_metrics_best = run_epoch(model, test_loader, device, loss_label, loss_concept, args)

    test_report_last = report_metrics(test_metrics_last)
    test_report_best = report_metrics(test_metrics_best)
    save_json({"method": "ecbm", "exp_name": cfgs.exp_name, "dataset": cfgs.data.dataset, "checkpoint": "last.pt", "metrics": test_report_last}, os.path.join(out_dirs["reports"], "test_last.json"))
    save_json({"method": "ecbm", "exp_name": cfgs.exp_name, "dataset": cfgs.data.dataset, "checkpoint": "best.pt", "selection_metric": "val_loss", "metrics": test_report_best}, os.path.join(out_dirs["reports"], "test_best.json"))

    official_inference_last = official_gradient_inference_metrics(cfgs, last_path, test_loader, device, args)
    official_inference_best = official_gradient_inference_metrics(cfgs, best_path, test_loader, device, args)
    save_json({"method": "ecbm", "exp_name": cfgs.exp_name, "dataset": cfgs.data.dataset, "checkpoint": "last.pt", "inference": "official_gradient_inference", "metrics": official_inference_last}, os.path.join(out_dirs["reports"], "test_official_inference_last.json"))
    save_json({"method": "ecbm", "exp_name": cfgs.exp_name, "dataset": cfgs.data.dataset, "checkpoint": "best.pt", "selection_metric": "val_loss", "inference": "official_gradient_inference", "metrics": official_inference_best}, os.path.join(out_dirs["reports"], "test_official_inference_best.json"))
    save_json(
        {
            "method": "ecbm",
            "config": {"exp_name": cfgs.exp_name, "dataset": cfgs.data.dataset, "args": vars(args)},
            "best_val_loss": best_val_loss,
            "test_metrics_last": test_report_last,
            "test_metrics_best": test_report_best,
            "test_official_inference_last": official_inference_last,
            "test_official_inference_best": official_inference_best,
            "history": history,
        },
        os.path.join(out_dirs["reports"], "metrics.json"),
    )
    print(f"[done] best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
