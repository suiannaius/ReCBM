import argparse
import csv
import os
from collections import defaultdict

import matplotlib.pyplot as plt

METHOD_ORDER = ['recbm', 'cbm', 'cem', 'probcbm', 'ecbm']
METHOD_LABEL = {'recbm': 'ReCBM', 'cbm': 'CBM', 'cem': 'CEM', 'probcbm': 'ProbCBM', 'ecbm': 'ECBM'}


def parse_args():
    p = argparse.ArgumentParser('Plot sensitivity experiment outputs')
    p.add_argument('--root', default='sensitivity_experiments/outputs')
    p.add_argument('--dataset', required=True)
    p.add_argument('--corruption', required=True, choices=['hard_flip', 'missing'])
    p.add_argument('--metric', default='y_acc', choices=['c_acc', 'c_f1', 'y_acc', 'y_f1', 'delta_c_prob_l1', 'delta_task_repr_l2', 'delta_logits_l2'])
    p.add_argument('--top-n', type=int, default=10)
    p.add_argument('--out-dir', default=None)
    return p.parse_args()


def read_tsv(path):
    with open(path, 'r', encoding='utf-8') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def as_float(rows):
    out = []
    for row in rows:
        converted = {}
        for k, v in row.items():
            try:
                converted[k] = float(v)
            except ValueError:
                converted[k] = v
        out.append(converted)
    return out


def load_runs(root, dataset, corruption):
    runs = {}
    for method in METHOD_ORDER:
        base = os.path.join(root, dataset, method, corruption)
        random_path = os.path.join(base, 'random_curve.tsv')
        topk_path = os.path.join(base, 'topk_important_curve.tsv')
        imp_path = os.path.join(base, 'per_concept_importance.tsv')
        if all(os.path.exists(p) for p in [random_path, topk_path, imp_path]):
            runs[method] = {
                'random': as_float(read_tsv(random_path)),
                'topk': as_float(read_tsv(topk_path)),
                'importance': as_float(read_tsv(imp_path)),
            }
    return runs


def plot_curve_family(runs, metric, family, out_path, title):
    plt.figure(figsize=(7.2, 4.6))
    for method in METHOD_ORDER:
        if method not in runs:
            continue
        rows = runs[method][family]
        xs = [r['ratio'] for r in rows]
        ys = [r[metric] for r in rows]
        plt.plot(xs, ys, marker='o', linewidth=2, label=METHOD_LABEL[method])
    plt.xlabel('Corruption ratio')
    plt.ylabel(metric)
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_random_vs_topk(runs, metric, out_path, title):
    n = len(runs)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * max(n, 1), 4.2), squeeze=False)
    for ax, method in zip(axes[0], [m for m in METHOD_ORDER if m in runs]):
        rand = runs[method]['random']
        topk = runs[method]['topk']
        ax.plot([r['ratio'] for r in rand], [r[metric] for r in rand], marker='o', label='random')
        ax.plot([r['ratio'] for r in topk], [r[metric] for r in topk], marker='s', label='top-k important')
        ax.set_title(METHOD_LABEL[method])
        ax.set_xlabel('Corruption ratio')
        ax.set_ylabel(metric)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_importance(runs, top_n, out_path, title):
    methods = [m for m in METHOD_ORDER if m in runs]
    fig, axes = plt.subplots(len(methods), 1, figsize=(8, 2.5 * max(len(methods), 1)), squeeze=False)
    for ax, method in zip(axes[:, 0], methods):
        rows = runs[method]['importance'][:top_n]
        labels = [str(int(r['concept_idx'])) for r in rows]
        vals = [r['delta_logits_l2'] for r in rows]
        ax.bar(labels, vals)
        ax.set_title(METHOD_LABEL[method])
        ax.set_ylabel('delta_logits_l2')
        ax.grid(axis='y', alpha=0.25)
    axes[-1, 0].set_xlabel('Concept index')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main():
    args = parse_args()
    runs = load_runs(args.root, args.dataset, args.corruption)
    if not runs:
        raise FileNotFoundError('No complete sensitivity runs found for the requested dataset/corruption.')
    out_dir = args.out_dir or os.path.join(args.root, args.dataset, '_plots', args.corruption)
    os.makedirs(out_dir, exist_ok=True)
    plot_curve_family(
        runs, args.metric, 'random',
        os.path.join(out_dir, f'random_{args.metric}.png'),
        f'{args.dataset} / {args.corruption}: random corruption',
    )
    plot_curve_family(
        runs, args.metric, 'topk',
        os.path.join(out_dir, f'topk_{args.metric}.png'),
        f'{args.dataset} / {args.corruption}: top-k important corruption',
    )
    plot_random_vs_topk(
        runs, args.metric,
        os.path.join(out_dir, f'random_vs_topk_{args.metric}.png'),
        f'{args.dataset} / {args.corruption}: random vs top-k',
    )
    plot_importance(
        runs, args.top_n,
        os.path.join(out_dir, f'top{args.top_n}_importance.png'),
        f'{args.dataset} / {args.corruption}: top concept sensitivity',
    )
    print(out_dir)


if __name__ == '__main__':
    main()
