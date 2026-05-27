import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if os.path.join(PROJECT_ROOT, 'comparison_experiments') not in sys.path:
    sys.path.insert(0, os.path.join(PROJECT_ROOT, 'comparison_experiments'))

from configs import get_configs
from data import get_datamodules
from metrics import compute_concept_metric, compute_task_metric
from models.crf import ReCBM
from comparison_experiments.common import resolve_device, save_json, set_seed
from comparison_experiments.models.cbm import StandardCBM
from comparison_experiments.models.cem import ConceptEmbeddingModel
from comparison_experiments.models.ecbm import OfficialECBM
from comparison_experiments.models.probcbm import ProbCBM
from comparison_experiments.eval_relation_plugin_corruption import (
    ecbm_gradient_logits_from_prob,
    ecbm_forward_from_x,
    probcbm_logits_from_prob,
)


def parse_args():
    p = argparse.ArgumentParser('Concept sensitivity analysis for ReCBM and comparison baselines')
    p.add_argument('--method', required=True, choices=['recbm', 'cbm', 'cem', 'probcbm', 'ecbm'])
    p.add_argument('--ckpt', required=True)
    p.add_argument('--split', default='test', choices=['test', 'val', 'validation'])
    p.add_argument('--corruption', default='hard_flip', choices=['hard_flip', 'missing'])
    p.add_argument('--missing-value', type=float, default=0.5)
    p.add_argument('--ratios', type=str, default='0.0,0.1,0.2,0.3,0.4,0.5')
    p.add_argument('--importance-mode', default='logit_l2', choices=['logit_l2', 'y_acc_drop'])
    p.add_argument('--recbm-state', default='refined', choices=['raw', 'refined'])
    p.add_argument('--ecbm-y-mode', default='gradient', choices=['concept_path', 'gradient'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--num-batches', type=int, default=-1)
    p.add_argument('--save-dir', type=str, default=None)
    # Official ECBM GradientInference defaults.
    p.add_argument('--ecbm-inference-lr-c', type=float, default=0.1)
    p.add_argument('--ecbm-inference-lr-y', type=float, default=0.1)
    p.add_argument('--ecbm-inference-lambda-xy', type=float, default=1.0)
    p.add_argument('--ecbm-inference-lambda-xc', type=float, default=1.0)
    p.add_argument('--ecbm-inference-lambda-cy', type=float, default=0.01)
    p.add_argument('--ecbm-inference-patience', type=int, default=10)
    p.add_argument('--ecbm-inference-delta', type=float, default=1.0)
    return p.parse_known_args()[0]


def get_loader(cfgs, split):
    dm = get_datamodules(cfgs)
    if split in {'val', 'validation'}:
        dm.setup('fit')
        return dm.val_dataloader()
    try:
        dm.setup('test')
        return dm.test_dataloader()
    except Exception:
        dm.setup('fit')
        return dm.val_dataloader()


def build_model(args, cfgs):
    ckpt = torch.load(args.ckpt, map_location='cpu')
    state = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
    if args.method == 'recbm':
        model = ReCBM(cfgs)
        model.load_state_dict(state, strict=False)
    elif args.method == 'cbm':
        model = StandardCBM(cfgs)
        model.load_state_dict(state)
    elif args.method == 'cem':
        model = ConceptEmbeddingModel(cfgs)
        model.load_state_dict(state)
    elif args.method == 'probcbm':
        protocol = dict(ckpt.get('protocol') or {})
        model = ProbCBM(
            cfgs,
            hidden_dim=int(protocol.get('hidden_dim', 16)),
            class_hidden_dim=int(protocol.get('class_hidden_dim', 128)),
            n_samples_train=int(protocol.get('n_samples_train', 50)),
            n_samples_inference=int(protocol.get('n_samples_inference', 50)),
            intervention_prob=float(protocol.get('intervention_prob', 0.5)),
            vib_beta=float(protocol.get('vib_beta', 5e-5)),
        )
        model.load_state_dict(state)
    else:
        hid_size = int(state['energy_model.y_embedding'].shape[1])
        model = OfficialECBM(cfgs, hid_size=hid_size)
        model.load_state_dict(state)
    return model


def recbm_forward(model, x, state):
    _, _, raw, unc = model.extract_raw_concepts(x)
    refined, _ = model.refine_concepts(raw, unc)
    c = raw if state == 'raw' else refined
    logits = model.task_head_raw(c) if state == 'raw' else model.task_head_refined(c)
    return {'c_prob': c, 'y_logits': logits, 'uncertainty': unc}


def forward_model(model, args, x, c_true):
    if args.method == 'recbm':
        return recbm_forward(model, x, args.recbm_state)
    if args.method == 'ecbm':
        return ecbm_forward_from_x(model, x, c_true)
    return model(x)


def corrupt(c_prob, mode, missing_value, mask):
    out = c_prob.clone()
    if mode == 'hard_flip':
        selected = out[mask]
        out[mask] = torch.where(selected >= 0.5, torch.zeros_like(selected), torch.ones_like(selected))
    else:
        out[mask] = float(missing_value)
    return out.clamp(1e-6, 1 - 1e-6)


def concept_to_task(model, args, c_prob, x, c_true, out, replace_mask=None):
    if args.method == 'recbm':
        logits = model.task_head_raw(c_prob) if args.recbm_state == 'raw' else model.task_head_refined(c_prob)
        return logits, c_prob
    if args.method == 'cbm':
        task_input = model._task_input_from_prob(c_prob)
        return model.task_head(task_input), task_input
    if args.method == 'cem':
        c_emb = model._concept_embedding(out['pos_embeddings'], out['neg_embeddings'], c_prob)
        return model.c2y_model(c_emb), c_emb
    if args.method == 'probcbm':
        logits = probcbm_logits_from_prob(model, c_prob, out, replace_mask=replace_mask)
        native = out['pred_embeddings'].permute(0, 2, 1, 3)
        if replace_mask is None or not replace_mask.any():
            return logits, native.flatten(1)
        proto = F.normalize(model.concept_vectors, p=2, dim=-1)
        mixed = proto[0].unsqueeze(0) * (1 - c_prob).unsqueeze(-1) + proto[1].unsqueeze(0) * c_prob.unsqueeze(-1)
        emb = torch.where(replace_mask.unsqueeze(1).unsqueeze(-1), mixed.unsqueeze(1), native)
        return logits, emb.flatten(1)
    if args.ecbm_y_mode == 'gradient':
        logits = ecbm_gradient_logits_from_prob(model, c_prob, x, c_true, args)
    else:
        logits = -model.energy_model.cy_energy_from_concepts((c_prob >= 0.5).float())
    return logits, c_prob


def tensor_metrics(c_prob, logits, c_true, y_true):
    c_acc, c_f1 = compute_concept_metric(c_prob.cpu(), c_true.cpu())
    y_acc, y_f1 = compute_task_metric(torch.softmax(logits.cpu(), 1), y_true.cpu())
    return {'c_acc': float(c_acc), 'c_f1': float(c_f1), 'y_acc': float(y_acc), 'y_f1': float(y_f1)}


def collect_clean(model, args, loader, device):
    bufs = {k: [] for k in ['x', 'y', 'c', 'c_prob', 'logits', 'repr']}
    extras = []
    with torch.no_grad():
        for i, (x, y, c) in enumerate(loader):
            if args.num_batches > 0 and i >= args.num_batches:
                break
            x, y, c = x.to(device), y.to(device), c.float().to(device)
            out = forward_model(model, args, x, c)
            logits, rep = concept_to_task(model, args, out['c_prob'], x, c, out)
            for k, v in [('x', x), ('y', y), ('c', c), ('c_prob', out['c_prob']), ('logits', logits), ('repr', rep)]:
                bufs[k].append(v.detach().cpu())
            extras.append({k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in out.items()})
    data = {k: torch.cat(v, 0) for k, v in bufs.items()}
    return data, extras


def batched_out_from_data(model, args, data, start, end, device):
    x = data['x'][start:end].to(device)
    c = data['c'][start:end].to(device)
    return forward_model(model, args, x, c)


def evaluate_mask(model, args, data, mask, device):
    logits_all, repr_all = [], []
    batch = 256
    for start in range(0, data['x'].shape[0], batch):
        end = min(start + batch, data['x'].shape[0])
        x = data['x'][start:end].to(device)
        c_true = data['c'][start:end].to(device)
        c_prob = data['c_prob'][start:end].to(device)
        local_mask = mask[start:end].to(device)
        out = forward_model(model, args, x, c_true)
        damaged = corrupt(c_prob, args.corruption, args.missing_value, local_mask)
        logits, rep = concept_to_task(model, args, damaged, x, c_true, out, replace_mask=local_mask if args.method == 'probcbm' else None)
        logits_all.append(logits.detach().cpu())
        repr_all.append(rep.detach().cpu())
    logits = torch.cat(logits_all, 0)
    rep = torch.cat(repr_all, 0)
    damaged = corrupt(data['c_prob'], args.corruption, args.missing_value, mask)
    metrics = tensor_metrics(damaged, logits, data['c'], data['y'])
    metrics.update({
        'delta_c_prob_l1': float((damaged - data['c_prob']).abs().mean().item()),
        'delta_task_repr_l2': float((rep - data['repr']).pow(2).sum(1).sqrt().mean().item()),
        'delta_logits_l2': float((logits - data['logits']).pow(2).sum(1).sqrt().mean().item()),
    })
    return metrics


def per_concept_importance(model, args, data, device):
    clean_y = tensor_metrics(data['c_prob'], data['logits'], data['c'], data['y'])['y_acc']
    rows = []
    n = data['c_prob'].shape[1]
    for j in range(n):
        mask = torch.zeros_like(data['c_prob'], dtype=torch.bool)
        mask[:, j] = True
        m = evaluate_mask(model, args, data, mask, device)
        row = {'concept_idx': j, **m, 'y_acc_drop': clean_y - m['y_acc']}
        rows.append(row)
    key = 'delta_logits_l2' if args.importance_mode == 'logit_l2' else 'y_acc_drop'
    rows = sorted(rows, key=lambda r: r[key], reverse=True)
    for rank, row in enumerate(rows, 1):
        row['rank'] = rank
    return rows


def sweep(model, args, data, ranked_rows, device):
    ratios = [float(x) for x in args.ratios.split(',') if x.strip()]
    n_concepts = data['c_prob'].shape[1]
    rank = [r['concept_idx'] for r in ranked_rows]
    out = {'random': [], 'topk_important': []}
    gen = torch.Generator().manual_seed(args.seed)
    for ratio in ratios:
        random_mask = torch.rand(data['c_prob'].shape, generator=gen) < ratio
        k = int(round(ratio * n_concepts))
        top_mask = torch.zeros_like(data['c_prob'], dtype=torch.bool)
        if k > 0:
            top_mask[:, rank[:k]] = True
        out['random'].append({'ratio': ratio, **evaluate_mask(model, args, data, random_mask, device)})
        out['topk_important'].append({'ratio': ratio, 'k': k, **evaluate_mask(model, args, data, top_mask, device)})
    return out


def save_tsv(rows: List[Dict], path):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(rows[0].keys())
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\t'.join(keys) + '\n')
        for row in rows:
            f.write('\t'.join(str(row[k]) for k in keys) + '\n')


def main():
    args = parse_args()
    cfgs = get_configs()
    set_seed(args.seed)
    device = resolve_device(args.device, cfgs.device)
    model = build_model(args, cfgs).eval().to(device)
    loader = get_loader(cfgs, args.split)
    data, _ = collect_clean(model, args, loader, device)
    clean = tensor_metrics(data['c_prob'], data['logits'], data['c'], data['y'])
    ranked = per_concept_importance(model, args, data, device)
    curves = sweep(model, args, data, ranked, device)
    save_dir = args.save_dir or os.path.join('sensitivity_experiments', 'outputs', cfgs.exp_name, args.method, args.corruption)
    os.makedirs(save_dir, exist_ok=True)
    result = {'config': vars(args), 'clean': clean, 'importance': ranked, 'curves': curves}
    save_json(result, os.path.join(save_dir, 'sensitivity.json'))
    save_tsv(ranked, os.path.join(save_dir, 'per_concept_importance.tsv'))
    save_tsv(curves['random'], os.path.join(save_dir, 'random_curve.tsv'))
    save_tsv(curves['topk_important'], os.path.join(save_dir, 'topk_important_curve.tsv'))
    print(json.dumps({'clean': clean, 'save_dir': save_dir}, indent=2))


if __name__ == '__main__':
    main()
