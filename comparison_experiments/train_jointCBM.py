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
    resolve_device,
    save_json,
    set_seed,
    output_root,
    training_output_dirs,
)


def parse_args():
    p = argparse.ArgumentParser('Train joint sigmoid CBM on local datasets')
    p.add_argument('--epochs', type=int, default=1000)
    # Official joint-CBM experiments commonly use a small lambda (e.g. 0.01);
    # 1.0 over-emphasizes concept supervision on sparse local concept sets.
    p.add_argument('--attr-loss-weight', type=float, default=0.01)
    # Keep imbalance reweighting opt-in: the official parser defaults to no
    # weighted loss, and SkinCon's sparse long-tail concepts make per-concept
    # reweighting numerically dominant even after zero-positive safeguards.
    p.add_argument('--weighted-loss', type=str, default='none', choices=['multiple', 'none'])
    p.add_argument('--optimizer', type=str, default='sgd', choices=['sgd', 'adam', 'rmsprop'])
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--weight-decay', type=float, default=4e-5)
    p.add_argument('--scheduler-step', type=int, default=1000)
    p.add_argument('--normalize-loss', action='store_true', default=True)
    p.add_argument('--no-normalize-loss', action='store_false', dest='normalize_loss')
    p.add_argument('--hidden-dim', type=int, default=None)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--save-dir', type=str, default=None)
    return p.parse_known_args()[0]



def protocol(args):
    return {
        'training_mode': 'joint_sigmoid',
        'hidden_dim': args.hidden_dim,
        'use_relu': False,
        'use_sigmoid': True,
        'epochs': args.epochs,
        'attr_loss_weight': args.attr_loss_weight,
        'weighted_loss': args.weighted_loss,
    }

def build_optimizer(model, args):
    if args.optimizer == 'adam':
        return torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.optimizer == 'rmsprop':
        return torch.optim.RMSprop(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    return torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)


def official_joint_loss(model, out, y, c, args, concept_mask=None):
    task = F.cross_entropy(out['y_logits'], y)
    concept = model.concept_loss(out, c, concept_mask=concept_mask)
    numerator = task + args.attr_loss_weight * out['c_prob'].shape[1] * concept
    if args.normalize_loss:
        return numerator / (1.0 + args.attr_loss_weight * out['c_prob'].shape[1])
    return numerator


def run_epoch(model, loader, device, args, optimizer=None):
    model.train(optimizer is not None)
    total, count = 0.0, 0
    for batch in tqdm(loader, leave=False, desc='train' if optimizer else 'eval'):
        x, y, c = batch[:3]
        concept_mask = batch[3] if len(batch) > 3 else torch.ones_like(c)
        x, y, c = x.to(device), y.to(device), c.float().to(device)
        concept_mask = concept_mask.float().to(device)
        out = model(x)
        loss = official_joint_loss(model, out, y, c, args, concept_mask=concept_mask)
        if optimizer is not None:
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        total += float(loss.detach().cpu()) * x.size(0); count += x.size(0)
    return total / max(count, 1)


def main():
    args = parse_args(); cfgs = load_project_configs(); set_seed(cfgs.seed)
    device = resolve_device(args.device, cfgs.device)
    dm = build_datamodule(cfgs); train_loader, val_loader = dm.train_dataloader(), dm.val_dataloader()
    model = StandardCBM(cfgs, hidden_dim=args.hidden_dim, use_relu=False, use_sigmoid=True).to(device)
    if args.weighted_loss == 'multiple':
        model.set_concept_loss_weights(concept_imbalance_weights(train_loader, device))
    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.scheduler_step, gamma=0.1)
    save_dir = args.save_dir or output_root(cfgs.exp_name, 'jcbm')
    out_dirs = training_output_dirs(save_dir)
    best_path, last_path = os.path.join(out_dirs['checkpoints'], 'best.pt'), os.path.join(out_dirs['checkpoints'], 'last.pt')
    best_y_acc, history = -1.0, []
    for epoch in range(args.epochs):
        train_loss = run_epoch(model, train_loader, device, args, optimizer)
        val_loss = run_epoch(model, val_loader, device, args)
        metrics = evaluate_model(model, val_loader, device)
        history.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss, **{f'val_{k}': v for k, v in metrics.items()}})
        print(f"[jcbm] epoch={epoch:03d} loss={train_loss:.4f} val_c_acc={metrics['c_acc']:.4f} val_y_acc={metrics['y_acc']:.4f}")
        if metrics['y_acc'] > best_y_acc:
            best_y_acc = metrics['y_acc']
            torch.save(checkpoint_payload(model, cfgs, 'jcbm', epoch, metrics, protocol(args)), best_path)
        scheduler.step()
    final_metrics = evaluate_model(model, val_loader, device)
    torch.save(checkpoint_payload(model, cfgs, 'jcbm', args.epochs - 1, final_metrics, protocol(args)), last_path)
    test_loader = get_test_loader(dm, val_loader)

    last_checkpoint = torch.load(last_path, map_location=device)
    model.load_state_dict(last_checkpoint['state_dict'])
    test_metrics_last = evaluate_model(model, test_loader, device)

    best_checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(best_checkpoint['state_dict'])
    test_metrics_best = evaluate_model(model, test_loader, device)

    save_json({'method': 'jcbm', 'exp_name': cfgs.exp_name, 'dataset': cfgs.data.dataset, 'checkpoint': 'last.pt', 'metrics': test_metrics_last}, os.path.join(out_dirs['reports'], 'test_last.json'))
    save_json({'method': 'jcbm', 'exp_name': cfgs.exp_name, 'dataset': cfgs.data.dataset, 'checkpoint': 'best.pt', 'selection_metric': 'val_y_acc', 'metrics': test_metrics_best}, os.path.join(out_dirs['reports'], 'test_best.json'))
    save_json({'method': 'jcbm', 'config': {'exp_name': cfgs.exp_name, 'dataset': cfgs.data.dataset, 'args': vars(args), 'protocol': protocol(args)}, 'best_y_acc': best_y_acc, 'final_metrics': final_metrics, 'test_metrics_last': test_metrics_last, 'test_metrics_best': test_metrics_best, 'history': history}, os.path.join(out_dirs['reports'], 'metrics.json'))


if __name__ == '__main__':
    main()
