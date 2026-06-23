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

from comparison_experiments.models.probcbm import ProbCBM
from comparison_experiments.common import build_datamodule, checkpoint_payload, evaluate_model, get_test_loader, load_project_configs, output_root, resolve_device, save_json, set_seed, training_output_dirs


def parse_args():
    p = argparse.ArgumentParser('Train official ProbCBM on local datasets')
    p.add_argument('--mc-samples', type=int, default=50)
    p.add_argument('--hidden-dim', type=int, default=16)
    p.add_argument('--class-hidden-dim', type=int, default=128)
    p.add_argument('--intervention-prob', type=float, default=0.5)
    p.add_argument('--vib-beta', type=float, default=5e-5)
    p.add_argument('--concept-epochs', type=int, default=50)
    p.add_argument('--class-epochs', type=int, default=20)
    p.add_argument('--optimizer', type=str, default='adamp', choices=['adamp', 'adam', 'sgd'])
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--lr-ratio', type=float, default=10.0)
    p.add_argument('--weight-decay', type=float, default=0.0)
    p.add_argument('--warm-epochs', type=int, default=5)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--save-dir', type=str, default=None)
    return p.parse_known_args()[0]


def protocol(args):
    return {
        "training_mode": "sequential",
        "hidden_dim": int(args.hidden_dim),
        "class_hidden_dim": int(args.class_hidden_dim),
        "n_samples_train": int(args.mc_samples),
        "n_samples_inference": int(args.mc_samples),
        "use_neg_concept": True,
        "intervention_prob": float(args.intervention_prob),
        "vib_beta": float(args.vib_beta),
        "optimizer": args.optimizer,
        "lr": float(args.lr),
        "lr_ratio": float(args.lr_ratio),
        "weight_decay": float(args.weight_decay),
        "warm_epochs": int(args.warm_epochs),
        "concept_epochs": int(args.concept_epochs),
        "class_epochs": int(args.class_epochs),
    }


def _probcbm_is_class_param(name):
    return name.startswith("head.") or name in {"class_mean", "class_negative_scale"}


def _build_probcbm_optimizer(model, args, stage):
    new_prefixes = {"head", "concept_vectors", "class_mean", "stem", "class_negative_scale", "shift", "negative_scale", "mean_head", "logsigma_head"}
    no_decay = {"concept_vectors", "shift", "negative_scale", "class_mean"}
    groups = {"old": [], "old_nodecay": [], "new": [], "new_nodecay": []}
    for name, parameter in model.named_parameters():
        is_class = _probcbm_is_class_param(name)
        if stage == "concept" and is_class:
            continue
        if stage == "class" and not is_class:
            continue
        root = name.split(".")[0]
        key = "new" if root in new_prefixes else "old"
        if root in no_decay:
            key += "_nodecay"
        groups[key].append(parameter)
    param_groups = [
        {"params": groups["old"], "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": groups["old_nodecay"], "lr": args.lr, "weight_decay": 0.0},
        {"params": groups["new"], "lr": args.lr * args.lr_ratio, "weight_decay": args.weight_decay},
        {"params": groups["new_nodecay"], "lr": args.lr * args.lr_ratio, "weight_decay": 0.0},
    ]
    if args.optimizer == "adam":
        return torch.optim.Adam(param_groups)
    if args.optimizer == "sgd":
        return torch.optim.SGD(param_groups, momentum=0.9)
    try:
        from adamp import AdamP
    except ImportError as exc:
        raise ImportError("Official ProbCBM uses AdamP; install the bundled optimizer dependency or pass --optimizer adam/sgd explicitly.") from exc
    return AdamP(param_groups, betas=(0.9, 0.999), eps=1e-8)


def train_probcbm_epoch(model, loader, optimizer, device, stage, warm=False):
    model.train()
    for p in model.encoder.parameters():
        p.requires_grad = not warm
    total = 0.0
    count = 0
    for batch in tqdm(loader, desc=f"probcbm {stage}", leave=False):
        x, y, c = batch[:3]
        concept_mask = batch[3] if len(batch) > 3 else torch.ones_like(c)
        x, y, c = x.to(device), y.to(device), c.float().to(device)
        concept_mask = concept_mask.float().to(device)
        out = model(x, c_true=c, stage=stage)
        concept_loss = model.concept_loss(out, c, concept_mask=concept_mask)
        task_loss = model.task_loss(out, y)
        loss = concept_loss if stage == "concept" else task_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        total += float(loss.detach().cpu()) * x.size(0)
        count += x.size(0)
    return total / max(count, 1)


def train_probcbm(model, cfgs, args, datamodule, train_loader, val_loader, device, save_dir):
    history = []
    best_y_acc = -1.0
    out_dirs = training_output_dirs(save_dir)
    best_path = os.path.join(out_dirs["checkpoints"], "best.pt")
    global_epoch = -1
    for stage, stage_epochs in [("concept", args.concept_epochs), ("class", args.class_epochs)]:
        optimizer = _build_probcbm_optimizer(model, args, stage)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, stage_epochs))
        for stage_epoch in range(stage_epochs):
            global_epoch += 1
            warm = global_epoch < args.warm_epochs
            train_loss = train_probcbm_epoch(model, train_loader, optimizer, device, stage, warm=warm)
            metrics = evaluate_model(model, val_loader, device)
            row = {"epoch": global_epoch, "phase": stage, "train_loss": train_loss, **{f"val_{k}": v for k, v in metrics.items()}}
            history.append(row)
            print(f"[probcbm:{stage}] epoch={stage_epoch:03d} loss={train_loss:.4f} val_c_acc={metrics['c_acc']:.4f} val_y_acc={metrics['y_acc']:.4f}")
            if stage == "class" and metrics["y_acc"] > best_y_acc:
                best_y_acc = metrics["y_acc"]
                torch.save(checkpoint_payload(model, cfgs, "probcbm", global_epoch, metrics, protocol=protocol(args)), best_path)
            scheduler.step()
    final_metrics = evaluate_model(model, val_loader, device)
    last_path = os.path.join(out_dirs["checkpoints"], "last.pt")
    torch.save(checkpoint_payload(model, cfgs, "probcbm", global_epoch, final_metrics, protocol=protocol(args)), last_path)
    test_loader = get_test_loader(datamodule, val_loader)

    last_checkpoint = torch.load(last_path, map_location=device)
    model.load_state_dict(last_checkpoint["state_dict"])
    test_metrics_last = evaluate_model(model, test_loader, device)

    best_checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(best_checkpoint["state_dict"])
    test_metrics_best = evaluate_model(model, test_loader, device)

    save_json({"method": "probcbm", "exp_name": cfgs.exp_name, "dataset": cfgs.data.dataset, "checkpoint": "last.pt", "metrics": test_metrics_last}, os.path.join(out_dirs["reports"], "test_last.json"))
    save_json({"method": "probcbm", "exp_name": cfgs.exp_name, "dataset": cfgs.data.dataset, "checkpoint": "best.pt", "selection_metric": "val_y_acc", "metrics": test_metrics_best}, os.path.join(out_dirs["reports"], "test_best.json"))
    save_json({
        "method": "probcbm",
        "training_mode": "sequential",
        "config": {"exp_name": cfgs.exp_name, "dataset": cfgs.data.dataset, "args": vars(args)},
        "protocol": protocol(args),
        "best_y_acc": best_y_acc,
        "final_metrics": final_metrics,
        "test_metrics_last": test_metrics_last,
        "test_metrics_best": test_metrics_best,
        "history": history,
    }, os.path.join(out_dirs["reports"], "metrics.json"))
    print(f"[done] best checkpoint: {best_path}")


def main():
    args = parse_args(); cfgs = load_project_configs(); set_seed(cfgs.seed)
    device = resolve_device(args.device, cfgs.device)
    dm = build_datamodule(cfgs); train_loader, val_loader = dm.train_dataloader(), dm.val_dataloader()
    model = ProbCBM(cfgs, hidden_dim=args.hidden_dim, class_hidden_dim=args.class_hidden_dim, n_samples_train=args.mc_samples, n_samples_inference=args.mc_samples, intervention_prob=args.intervention_prob, vib_beta=args.vib_beta).to(device)
    save_dir = args.save_dir or output_root(cfgs.exp_name, 'probcbm')
    os.makedirs(save_dir, exist_ok=True)
    train_probcbm(model, cfgs, args, dm, train_loader, val_loader, device, save_dir)


if __name__ == '__main__':
    main()
