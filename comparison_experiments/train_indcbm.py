import argparse
import os
import sys

import torch
import torch.nn.functional as F
from tqdm import tqdm

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
for path in [PROJECT_ROOT, CURRENT_DIR]:
    if path not in sys.path:
        sys.path.insert(0, path)

from comparison_experiments.models.cbm import StandardCBM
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
    p = argparse.ArgumentParser('Train independent CBM on local datasets')
    p.add_argument('--concept-epochs', type=int, default=100)
    p.add_argument('--class-epochs', type=int, default=100)
    p.add_argument('--weighted-loss', type=str, default='none', choices=['multiple', 'none'])
    p.add_argument('--optimizer', type=str, default='sgd', choices=['sgd', 'adam', 'rmsprop'])
    p.add_argument('--concept-lr', type=float, default=0.01)
    p.add_argument('--class-lr', type=float, default=0.01)
    p.add_argument('--weight-decay', type=float, default=4e-5)
    p.add_argument('--scheduler-step', type=int, default=1000)
    p.add_argument('--hidden-dim', type=int, default=None)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--save-dir', type=str, default=None)
    return p.parse_known_args()[0]


def build_optimizer(params, args, lr):
    if args.optimizer == 'adam':
        return torch.optim.Adam(params, lr=lr, weight_decay=args.weight_decay)
    if args.optimizer == 'rmsprop':
        return torch.optim.RMSprop(params, lr=lr, momentum=0.9, weight_decay=args.weight_decay)
    return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=args.weight_decay)


def run_concept_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    total, count = 0.0, 0
    for batch in tqdm(loader, leave=False, desc='concept-train' if optimizer else 'concept-eval'):
        x, _, c = batch[:3]
        concept_mask = batch[3] if len(batch) > 3 else torch.ones_like(c)
        x, c = x.to(device), c.float().to(device)
        concept_mask = concept_mask.float().to(device)
        out = model(x)
        loss = model.concept_loss(out, c, concept_mask=concept_mask)
        if optimizer is not None:
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        total += float(loss.detach().cpu()) * x.size(0); count += x.size(0)
    return total / max(count, 1)


def run_class_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    total, count = 0.0, 0
    for batch in tqdm(loader, leave=False, desc='class-train' if optimizer else 'class-eval'):
        _, y, c = batch[:3]
        y, c = y.to(device), c.float().to(device)
        y_logits = model.task_head(c)
        loss = F.cross_entropy(y_logits, y)
        if optimizer is not None:
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        total += float(loss.detach().cpu()) * c.size(0); count += c.size(0)
    return total / max(count, 1)


def protocol(args):
    return {
        'training_mode': 'independent',
        'hidden_dim': args.hidden_dim,
        'use_relu': False,
        'use_sigmoid': True,
        'concept_epochs': args.concept_epochs,
        'class_epochs': args.class_epochs,
    }


def payload(model, cfgs, epoch, metrics, args, stage):
    data = checkpoint_payload(model, cfgs, 'indcbm', epoch, metrics)
    data['protocol'] = {**protocol(args), 'stage': stage}
    return data


def main():
    args = parse_args(); cfgs = load_project_configs(); set_seed(cfgs.seed)
    device = resolve_device(args.device, cfgs.device)
    dm = build_datamodule(cfgs); train_loader, val_loader = dm.train_dataloader(), dm.val_dataloader()
    # Independent CBM: the task head consumes concept probabilities / binary GT concepts, not raw concept logits.
    model = StandardCBM(cfgs, hidden_dim=args.hidden_dim, use_sigmoid=True).to(device)
    if args.weighted_loss == 'multiple':
        model.set_concept_loss_weights(concept_imbalance_weights(train_loader, device))

    save_dir = args.save_dir or output_root(cfgs.exp_name, 'indcbm')
    out_dirs = training_output_dirs(save_dir)
    concept_best_path = os.path.join(out_dirs['checkpoints'], 'concept_best.pt')
    best_path = os.path.join(out_dirs['checkpoints'], 'best.pt')
    last_path = os.path.join(out_dirs['checkpoints'], 'last.pt')
    history = []

    concept_params = list(model.encoder.parameters()) + list(model.concept_head.parameters())
    concept_optimizer = build_optimizer(concept_params, args, args.concept_lr)
    concept_scheduler = torch.optim.lr_scheduler.StepLR(concept_optimizer, step_size=args.scheduler_step, gamma=0.1)
    best_c_f1 = -1.0
    for epoch in range(args.concept_epochs):
        train_loss = run_concept_epoch(model, train_loader, device, concept_optimizer)
        val_loss = run_concept_epoch(model, val_loader, device)
        metrics = evaluate_model(model, val_loader, device)
        history.append({'stage': 'concept', 'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss, **{f'val_{k}': v for k, v in metrics.items()}})
        print(f"[indcbm:concept] epoch={epoch:03d} loss={train_loss:.4f} val_c_f1={metrics['c_f1']:.4f} val_y_acc={metrics['y_acc']:.4f}")
        if metrics['c_f1'] > best_c_f1:
            best_c_f1 = metrics['c_f1']
            torch.save(payload(model, cfgs, epoch, metrics, args, 'concept'), concept_best_path)
        concept_scheduler.step()

    model.load_state_dict(torch.load(concept_best_path, map_location=device)['state_dict'])
    for p in model.encoder.parameters(): p.requires_grad = False
    for p in model.concept_head.parameters(): p.requires_grad = False
    class_optimizer = build_optimizer(model.task_head.parameters(), args, args.class_lr)
    class_scheduler = torch.optim.lr_scheduler.StepLR(class_optimizer, step_size=args.scheduler_step, gamma=0.1)
    best_y_acc = -1.0
    for epoch in range(args.class_epochs):
        train_loss = run_class_epoch(model, train_loader, device, class_optimizer)
        val_loss = run_class_epoch(model, val_loader, device)
        metrics = evaluate_model(model, val_loader, device)
        history.append({'stage': 'class', 'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss, **{f'val_{k}': v for k, v in metrics.items()}})
        print(f"[indcbm:class] epoch={epoch:03d} loss={train_loss:.4f} val_c_f1={metrics['c_f1']:.4f} val_y_acc={metrics['y_acc']:.4f}")
        if metrics['y_acc'] > best_y_acc:
            best_y_acc = metrics['y_acc']
            torch.save(payload(model, cfgs, epoch, metrics, args, 'class'), best_path)
        class_scheduler.step()

    final_metrics = evaluate_model(model, val_loader, device)
    torch.save(payload(model, cfgs, args.class_epochs - 1, final_metrics, args, 'class'), last_path)
    test_loader = get_test_loader(dm, val_loader)

    model.load_state_dict(torch.load(last_path, map_location=device)['state_dict'])
    test_metrics_last = evaluate_model(model, test_loader, device)
    model.load_state_dict(torch.load(best_path, map_location=device)['state_dict'])
    test_metrics_best = evaluate_model(model, test_loader, device)

    save_json({'method': 'indcbm', 'exp_name': cfgs.exp_name, 'dataset': cfgs.data.dataset, 'checkpoint': 'last.pt', 'metrics': test_metrics_last}, os.path.join(out_dirs['reports'], 'test_last.json'))
    save_json({'method': 'indcbm', 'exp_name': cfgs.exp_name, 'dataset': cfgs.data.dataset, 'checkpoint': 'best.pt', 'selection_metric': 'val_y_acc', 'metrics': test_metrics_best}, os.path.join(out_dirs['reports'], 'test_best.json'))
    save_json({'method': 'indcbm', 'config': {'exp_name': cfgs.exp_name, 'dataset': cfgs.data.dataset, 'args': vars(args), 'protocol': protocol(args)}, 'best_c_f1': best_c_f1, 'best_y_acc': best_y_acc, 'final_metrics': final_metrics, 'test_metrics_last': test_metrics_last, 'test_metrics_best': test_metrics_best, 'history': history}, os.path.join(out_dirs['reports'], 'metrics.json'))


if __name__ == '__main__':
    main()
