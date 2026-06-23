import argparse
import os
import sys

import torch
from tqdm import tqdm

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
for path in [PROJECT_ROOT, CURRENT_DIR]:
    if path not in sys.path:
        sys.path.insert(0, path)

from comparison_experiments.models.scbm import SCBM
from comparison_experiments.common import (
    build_datamodule,
    checkpoint_payload,
    concept_imbalance_weights,
    evaluate_model,
    get_test_loader,
    load_project_configs,
    output_root,
    resolve_device,
    save_json,
    set_seed,
    training_output_dirs,
)


def parse_args():
    p = argparse.ArgumentParser("Train Stochastic Concept Bottleneck Model on local datasets")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--cov-type", type=str, default="amortized", choices=["amortized", "global"])
    p.add_argument("--mc-samples", type=int, default=100)
    p.add_argument("--concept-learning", type=str, default="hard", choices=["hard", "soft"])
    p.add_argument("--no-straight-through", action="store_true")
    p.add_argument("--head-hidden-dim", type=int, default=None)
    p.add_argument("--weighted-loss", type=str, default="none", choices=["multiple", "none"])
    p.add_argument("--reg-precision", type=str, default="l1", choices=["l1", "none"])
    p.add_argument("--reg-weight", type=float, default=1.0)
    p.add_argument("--optimizer", type=str, default="adam", choices=["adam", "sgd", "rmsprop"])
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--scheduler-step", type=int, default=150)
    p.add_argument("--scheduler-gamma", type=float, default=0.5)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--save-dir", type=str, default=None)
    return p.parse_known_args()[0]


def build_optimizer(model, args):
    if args.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    if args.optimizer == "rmsprop":
        return torch.optim.RMSprop(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    return torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)


def run_epoch(model, loader, device, args, epoch, optimizer=None):
    model.train(optimizer is not None)
    total, count = 0.0, 0
    for batch in tqdm(loader, leave=False, desc="train" if optimizer else "eval"):
        x, y, c = batch[:3]
        concept_mask = batch[3] if len(batch) > 3 else torch.ones_like(c)
        x, y, c = x.to(device), y.to(device), c.float().to(device)
        concept_mask = concept_mask.float().to(device)
        out = model(x, c_true=c, epoch=epoch, validation=optimizer is None)
        task_loss = model.task_loss(out, y)
        concept_loss = model.concept_loss(out, c, concept_mask=concept_mask)
        precision_loss = model.extra_loss(out, c_true=c, y_true=y, epoch=epoch, max_epochs=args.epochs)
        loss = task_loss + concept_loss + precision_loss
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total += float(loss.detach().cpu()) * x.size(0)
        count += x.size(0)
    return total / max(count, 1)


def protocol(args):
    return {
        "training_mode": "joint",
        "cov_type": args.cov_type,
        "num_monte_carlo": args.mc_samples,
        "concept_learning": args.concept_learning,
        "straight_through": not args.no_straight_through,
        "head_hidden_dim": args.head_hidden_dim,
        "reg_precision": None if args.reg_precision == "none" else args.reg_precision,
        "reg_weight": args.reg_weight,
        "total_epochs": args.epochs,
    }


def main():
    args = parse_args()
    cfgs = load_project_configs()
    set_seed(cfgs.seed)
    device = resolve_device(args.device, cfgs.device)
    dm = build_datamodule(cfgs)
    train_loader, val_loader = dm.train_dataloader(), dm.val_dataloader()
    model = SCBM(
        cfgs,
        cov_type=args.cov_type,
        num_monte_carlo=args.mc_samples,
        concept_learning=args.concept_learning,
        straight_through=not args.no_straight_through,
        head_hidden_dim=args.head_hidden_dim,
        reg_precision=None if args.reg_precision == "none" else args.reg_precision,
        reg_weight=args.reg_weight,
        total_epochs=args.epochs,
    ).to(device)
    if args.weighted_loss == "multiple":
        model.set_concept_loss_weights(concept_imbalance_weights(train_loader, device))
    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.scheduler_step, gamma=args.scheduler_gamma)
    save_dir = args.save_dir or output_root(cfgs.exp_name, "scbm")
    out_dirs = training_output_dirs(save_dir)
    best_path = os.path.join(out_dirs["checkpoints"], "best.pt")
    last_path = os.path.join(out_dirs["checkpoints"], "last.pt")
    best_y_acc, history = -1.0, []
    for epoch in range(args.epochs):
        train_loss = run_epoch(model, train_loader, device, args, epoch, optimizer)
        val_loss = run_epoch(model, val_loader, device, args, epoch)
        metrics = evaluate_model(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **{f"val_{k}": v for k, v in metrics.items()}})
        print(f"[scbm] epoch={epoch:03d} loss={train_loss:.4f} val_c_f1={metrics['c_f1']:.4f} val_y_acc={metrics['y_acc']:.4f}")
        if metrics["y_acc"] > best_y_acc:
            best_y_acc = metrics["y_acc"]
            torch.save(checkpoint_payload(model, cfgs, "scbm", epoch, metrics, protocol(args)), best_path)
        scheduler.step()
    final_metrics = evaluate_model(model, val_loader, device)
    torch.save(checkpoint_payload(model, cfgs, "scbm", args.epochs - 1, final_metrics, protocol(args)), last_path)
    test_loader = get_test_loader(dm, val_loader)
    model.load_state_dict(torch.load(last_path, map_location=device)["state_dict"])
    test_metrics_last = evaluate_model(model, test_loader, device)
    model.load_state_dict(torch.load(best_path, map_location=device)["state_dict"])
    test_metrics_best = evaluate_model(model, test_loader, device)
    save_json({"method": "scbm", "exp_name": cfgs.exp_name, "dataset": cfgs.data.dataset, "checkpoint": "last.pt", "metrics": test_metrics_last}, os.path.join(out_dirs["reports"], "test_last.json"))
    save_json({"method": "scbm", "exp_name": cfgs.exp_name, "dataset": cfgs.data.dataset, "checkpoint": "best.pt", "selection_metric": "val_y_acc", "metrics": test_metrics_best}, os.path.join(out_dirs["reports"], "test_best.json"))
    save_json({"method": "scbm", "config": {"exp_name": cfgs.exp_name, "dataset": cfgs.data.dataset, "args": vars(args), "protocol": protocol(args)}, "best_y_acc": best_y_acc, "final_metrics": final_metrics, "test_metrics_last": test_metrics_last, "test_metrics_best": test_metrics_best, "history": history}, os.path.join(out_dirs["reports"], "metrics.json"))


if __name__ == "__main__":
    main()
