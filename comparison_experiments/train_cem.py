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

from comparison_experiments.models.cem import ConceptEmbeddingModel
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
    p = argparse.ArgumentParser('Train official CEM on local datasets')
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--emb-dim', type=int, default=16)
    p.add_argument('--training-intervention-prob', type=float, default=0.25)
    p.add_argument('--embedding-activation', type=str, default='leakyrelu', choices=['none', 'sigmoid', 'relu', 'leakyrelu'])
    p.add_argument('--shared-prob-gen', action='store_true', default=True)
    p.add_argument('--separate-prob-gen', action='store_false', dest='shared_prob_gen')
    # The official CEM usage path does not enable CBM-style concept imbalance
    # weighting by default; keep it opt-in for datasets that genuinely need it.
    p.add_argument('--weighted-loss', type=str, default='none', choices=['multiple', 'none'])
    p.add_argument('--concept-loss-weight', type=float, default=1.0)
    p.add_argument('--task-loss-weight', type=float, default=1.0)
    p.add_argument('--optimizer', type=str, default='sgd', choices=['sgd', 'adam'])
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--weight-decay', type=float, default=4e-5)
    p.add_argument('--lr-scheduler-factor', type=float, default=0.1)
    p.add_argument('--lr-scheduler-patience', type=int, default=10)
    p.add_argument('--val-every', type=int, default=5)
    p.add_argument('--early-stopping-patience', type=int, default=15)
    p.add_argument('--hidden-dim', type=int, default=None)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--save-dir', type=str, default=None)
    return p.parse_known_args()[0]


def build_optimizer(model, args):
    if args.optimizer == 'adam':
        return torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    return torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)


def run_epoch(model, loader, device, args, optimizer=None):
    model.train(optimizer is not None)
    total, count = 0.0, 0
    for batch in tqdm(loader, leave=False, desc='train' if optimizer else 'eval'):
        x, y, c = batch[:3]
        concept_mask = batch[3] if len(batch) > 3 else torch.ones_like(c)
        x, y, c = x.to(device), y.to(device), c.float().to(device)
        concept_mask = concept_mask.float().to(device)
        out = model(x, c_true=c, intervention_prob=args.training_intervention_prob if optimizer is not None else 0.0)
        loss = args.concept_loss_weight * model.concept_loss(out, c, concept_mask=concept_mask) + args.task_loss_weight * model.task_loss(out, y)
        if optimizer is not None:
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        total += float(loss.detach().cpu()) * x.size(0); count += x.size(0)
    return total / max(count, 1)


def main():
    args = parse_args(); cfgs = load_project_configs(); set_seed(cfgs.seed)
    device = resolve_device(args.device, cfgs.device)
    dm = build_datamodule(cfgs); train_loader, val_loader = dm.train_dataloader(), dm.val_dataloader()
    model = ConceptEmbeddingModel(cfgs, emb_dim=args.emb_dim, hidden_dim=args.hidden_dim, shared_prob_gen=args.shared_prob_gen, embedding_activation=args.embedding_activation).to(device)
    if args.weighted_loss == 'multiple':
        model.set_concept_loss_weights(concept_imbalance_weights(train_loader, device))
    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=args.lr_scheduler_patience, factor=args.lr_scheduler_factor, min_lr=1e-5)
    save_dir = args.save_dir or output_root(cfgs.exp_name, 'cem')
    out_dirs = training_output_dirs(save_dir)
    best_path, last_path = os.path.join(out_dirs['checkpoints'], 'best.pt'), os.path.join(out_dirs['checkpoints'], 'last.pt')
    best_y_acc, best_val_loss, bad_checks, history = -1.0, float('inf'), 0, []
    last_epoch = -1
    for epoch in range(args.epochs):
        last_epoch = epoch
        train_loss = run_epoch(model, train_loader, device, args, optimizer)
        row = {'epoch': epoch, 'train_loss': train_loss}
        if (epoch + 1) % args.val_every == 0 or epoch == args.epochs - 1:
            val_loss = run_epoch(model, val_loader, device, args)
            metrics = evaluate_model(model, val_loader, device)
            row.update({'val_loss': val_loss, **{f'val_{k}': v for k, v in metrics.items()}})
            print(f"[cem] epoch={epoch:03d} loss={train_loss:.4f} val_loss={val_loss:.4f} val_c_acc={metrics['c_acc']:.4f} val_y_acc={metrics['y_acc']:.4f}")
            if metrics['y_acc'] > best_y_acc:
                best_y_acc = metrics['y_acc']; torch.save(checkpoint_payload(model, cfgs, 'cem', epoch, metrics), best_path)
            if val_loss < best_val_loss:
                best_val_loss, bad_checks = val_loss, 0
            else:
                bad_checks += 1
        history.append(row)
        scheduler.step(train_loss)
        if bad_checks >= args.early_stopping_patience:
            break
    final_metrics = evaluate_model(model, val_loader, device)
    torch.save(checkpoint_payload(model, cfgs, 'cem', last_epoch, final_metrics), last_path)
    test_loader = get_test_loader(dm, val_loader)

    last_checkpoint = torch.load(last_path, map_location=device)
    model.load_state_dict(last_checkpoint['state_dict'])
    test_metrics_last = evaluate_model(model, test_loader, device)

    best_checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(best_checkpoint['state_dict'])
    test_metrics_best = evaluate_model(model, test_loader, device)

    save_json({'method': 'cem', 'exp_name': cfgs.exp_name, 'dataset': cfgs.data.dataset, 'checkpoint': 'last.pt', 'metrics': test_metrics_last}, os.path.join(out_dirs['reports'], 'test_last.json'))
    save_json({'method': 'cem', 'exp_name': cfgs.exp_name, 'dataset': cfgs.data.dataset, 'checkpoint': 'best.pt', 'selection_metric': 'val_y_acc', 'metrics': test_metrics_best}, os.path.join(out_dirs['reports'], 'test_best.json'))
    save_json({'method': 'cem', 'config': {'exp_name': cfgs.exp_name, 'dataset': cfgs.data.dataset, 'args': vars(args)}, 'best_y_acc': best_y_acc, 'final_metrics': final_metrics, 'test_metrics_last': test_metrics_last, 'test_metrics_best': test_metrics_best, 'history': history}, os.path.join(out_dirs['reports'], 'metrics.json'))


if __name__ == '__main__':
    main()
