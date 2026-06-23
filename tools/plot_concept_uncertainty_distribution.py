import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = ROOT / "eval_experiments"
for path in (ROOT, EVAL_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from eval_common import (  # noqa: E402
    build_configs_from_remaining_argv,
    build_model_and_datamodule,
    concat_tensor_list,
    evaluate_concept_set,
    extract_raw_concepts,
    get_eval_dataloader,
    set_eval_seed,
    unpack_batch,
)


DATASET_CONFIG_ALIASES = {
    "skin": "configs/skin.yaml",
    "skincon": "configs/skin.yaml",
    "wbc": "configs/wbc.yaml",
    "wbcatt": "configs/wbc.yaml",
    "chexpert": "configs/chexpert.yaml",
    "cub112": "configs/cub_112.yaml",
    "cub_112": "configs/cub_112.yaml",
    "cub300": "configs/cub_300.yaml",
    "cub_300": "configs/cub_300.yaml",
    "synthetic": "configs/synthetic.yaml",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot raw concept uncertainty distribution during inference."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Dataset alias, e.g. skin, wbc, chexpert, cub112, synthetic. Optional if --configs is given.",
    )
    parser.add_argument(
        "--configs",
        type=str,
        default=None,
        help="Config yaml path. Takes precedence over --dataset.",
    )
    parser.add_argument("--ckpt", type=str, required=True, help="Checkpoint path.")
    parser.add_argument("--split", type=str, default="test", choices=["test", "val", "validation"])
    parser.add_argument("--num-batches", type=int, default=-1)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--save-prefix", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--normalize",
        type=str,
        default="count",
        choices=["count", "percent"],
        help="Y-axis value for the bar plot.",
    )
    args, remaining = parser.parse_known_args()

    if args.configs is None:
        if args.dataset is None:
            raise ValueError("Provide either --configs or --dataset.")
        dataset_key = args.dataset.lower()
        if dataset_key not in DATASET_CONFIG_ALIASES:
            known = ", ".join(sorted(DATASET_CONFIG_ALIASES))
            raise ValueError(f"Unknown --dataset={args.dataset}. Known aliases: {known}")
        args.configs = DATASET_CONFIG_ALIASES[dataset_key]

    if args.save_prefix is None:
        args.save_prefix = args.dataset or Path(args.configs).stem
    if args.save_dir is None:
        args.save_dir = str(ROOT / "figures" / "uncertainty_distribution" / args.save_prefix)

    return args, remaining


def make_config_argv(args, remaining):
    config_argv = ["--configs", args.configs] + remaining
    if len(config_argv) % 2 != 0:
        raise ValueError(
            "Config overrides must be key-value pairs, e.g. --device 4. "
            f"Got trailing arguments: {remaining}"
        )
    return config_argv


def uncertainty_bins():
    edges = np.linspace(0.0, 1.0, 11)
    labels = [f"[{edges[i]:.1f},{edges[i + 1]:.1f})" for i in range(len(edges) - 2)]
    labels.append("[0.9,1.0]")
    return edges, labels


def histogram(values):
    edges, labels = uncertainty_bins()
    counts, _ = np.histogram(values, bins=edges)
    return labels, counts


def safe_mean(values):
    if values.size == 0:
        return None
    return float(np.mean(values))

def safe_median(values):
    if values.size == 0:
        return None
    return float(np.median(values))


def collect_inference_outputs(model, loader, device, num_batches):
    buffers = {"u_raw": [], "c_raw": [], "c": [], "y": []}
    for batch_idx, batch in enumerate(loader):
        if num_batches > 0 and batch_idx >= num_batches:
            break
        x, y, c, _ = unpack_batch(batch)
        x = x.to(device)
        _, _, c_raw, u_raw = extract_raw_concepts(model, x)
        buffers["u_raw"].append(u_raw.detach().cpu())
        buffers["c_raw"].append(c_raw.detach().cpu())
        buffers["c"].append(c.float().detach().cpu())
        buffers["y"].append(y.detach().cpu())

    return {key: concat_tensor_list(value) for key, value in buffers.items()}


def build_summary(data, labels, counts):
    u_raw = data["u_raw"]
    c_raw = data["c_raw"]
    c_gt = data["c"]
    correct_mask = ((c_raw >= 0.5) == (c_gt >= 0.5)).numpy()
    u_np = u_raw.numpy()
    values = u_np.reshape(-1)
    correct_values = u_np[correct_mask]
    wrong_values = u_np[~correct_mask]
    _, correct_counts = histogram(correct_values)
    _, wrong_counts = histogram(wrong_values)
    c_metrics = evaluate_concept_set(c_raw, c_gt)

    def make_bin_rows(bin_counts, denominator):
        rows = []
        for label, count in zip(labels, bin_counts):
            count = int(count)
            rows.append(
                {
                    "bin": label,
                    "count": count,
                    "percent": float(count / denominator * 100.0) if denominator > 0 else 0.0,
                }
            )
        return rows

    total = int(values.size)
    correct_total = int(correct_values.size)
    wrong_total = int(wrong_values.size)

    return {
        "n_samples": int(u_raw.shape[0]),
        "n_concepts": int(u_raw.shape[1]),
        "n_positions": total,
        "correct_concept_positions": correct_total,
        "wrong_concept_positions": wrong_total,
        "concept_acc": c_metrics["acc"],
        "concept_f1": c_metrics["f1"],
        "uncertainty_mean": float(values.mean()),
        "uncertainty_std": float(values.std()),
        "uncertainty_min": float(values.min()),
        "uncertainty_max": float(values.max()),
        "uncertainty_median": float(np.median(values)),
        "uncertainty_mean_on_correct_concepts": safe_mean(correct_values),
        "uncertainty_median_on_correct_concepts": safe_median(correct_values),
        "uncertainty_mean_on_wrong_concepts": safe_mean(wrong_values),
        "uncertainty_median_on_wrong_concepts": safe_median(wrong_values),
        "bins": make_bin_rows(counts, total),
        "bins_correct": make_bin_rows(correct_counts, correct_total),
        "bins_wrong": make_bin_rows(wrong_counts, wrong_total),
    }


def save_tsv(summary, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write("bin\tcount\tpercent\n")
        for row in summary["bins"]:
            f.write(f"{row['bin']}\t{row['count']}\t{row['percent']:.6f}\n")
    print(f"[saved] {path}")


def save_json(summary, path, args):
    payload = {
        "experiment": "concept_uncertainty_distribution",
        "config": vars(args),
        "summary": summary,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[saved] {path}")


def plot_histogram(summary, path, normalize):
    labels = [row["bin"] for row in summary["bins"]]
    ylabel = "Percent of concept positions" if normalize == "percent" else "Concept positions"

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), sharey=(normalize == "percent"))
    fig.suptitle("Inference-time Concept Uncertainty Distribution", y=0.98)

    def fmt(value):
        return "NA" if value is None else f"{value:.4f}"

    def plot_group(ax, rows, title, mean_key, median_key, count_key, color):
        heights = [row["percent"] if normalize == "percent" else row["count"] for row in rows]
        x = np.arange(len(labels))
        ax.bar(x, heights, color=color, edgecolor="#1F2937", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_xlabel("Raw concept uncertainty interval")
        ax.set_title(title, pad=10)
        ax.grid(axis="y", color="#D1D5DB", linewidth=0.8, alpha=0.8)
        ax.set_axisbelow(True)
        text = (
            f"n={summary[count_key]}\n"
            f"mean={fmt(summary[mean_key])}\n"
            f"median={fmt(summary[median_key])}"
        )
        local_max = max(heights) if len(heights) > 0 else 0.0
        if local_max > 0:
            ax.set_ylim(0, local_max * 1.25)
        ax.text(
            0.03,
            0.96,
            text,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "#D1D5DB", "alpha": 0.88, "pad": 4},
        )
        return local_max

    max_left = plot_group(
        axes[0],
        summary["bins_correct"],
        "Correct Concepts",
        "uncertainty_mean_on_correct_concepts",
        "uncertainty_median_on_correct_concepts",
        "correct_concept_positions",
        "#3B82C4",
    )
    max_right = plot_group(
        axes[1],
        summary["bins_wrong"],
        "Wrong Concepts",
        "uncertainty_mean_on_wrong_concepts",
        "uncertainty_median_on_wrong_concepts",
        "wrong_concept_positions",
        "#D97706",
    )
    axes[0].set_ylabel(ylabel)
    max_height = max(max_left, max_right)
    if normalize == "percent" and max_height > 0:
        for ax in axes:
            ax.set_ylim(0, max_height * 1.25)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {path}")

def main():
    args, remaining = parse_args()
    set_eval_seed(args.seed)
    configs = build_configs_from_remaining_argv(make_config_argv(args, remaining))
    model, datamodule, device = build_model_and_datamodule(configs, args.ckpt, args.split)
    loader = get_eval_dataloader(datamodule, args.split)

    data = collect_inference_outputs(model, loader, device, args.num_batches)
    labels, counts = histogram(data["u_raw"].numpy().reshape(-1))
    summary = build_summary(data, labels, counts)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.save_prefix}_{args.split}_concept_uncertainty"
    save_tsv(summary, save_dir / f"{stem}.tsv")
    save_json(summary, save_dir / f"{stem}.json", args)
    plot_histogram(summary, save_dir / f"{stem}.png", args.normalize)

    print("\n[summary]")
    print(f"n_samples={summary['n_samples']}, n_concepts={summary['n_concepts']}")
    print(f"concept_acc={summary['concept_acc']:.6f}, concept_f1={summary['concept_f1']:.6f}")
    print(
        f"uncertainty mean={summary['uncertainty_mean']:.6f}, "
        f"median={summary['uncertainty_median']:.6f}, "
        f"std={summary['uncertainty_std']:.6f}"
    )
    print(
        "correct uncertainty "
        f"mean={summary['uncertainty_mean_on_correct_concepts']}, "
        f"median={summary['uncertainty_median_on_correct_concepts']}"
    )
    print(
        "wrong uncertainty "
        f"mean={summary['uncertainty_mean_on_wrong_concepts']}, "
        f"median={summary['uncertainty_median_on_wrong_concepts']}"
    )


if __name__ == "__main__":
    main()
