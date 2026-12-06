"""Oracle class-subset verification.

For each candidate class y, use only the extracted class-specific subset S_y as
ground-truth concept input, mask all other concepts as unknown, and evaluate the
result as a one-vs-rest verifier for "is this sample class y?".
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn import metrics as sk_metrics

from eval_oracle_class_minimal_concept_set import (
    BATCH_SIZE,
    PROJECT_ROOT,
    SELECTED_U_VALUE,
    SOURCE_DIRS,
    UNKNOWN_C_VALUE,
    UNKNOWN_U_VALUE,
    build_configs,
    build_model_and_datamodule,
    cache_split,
    get_names,
    json_dumps,
    parse_json_list,
    predict_y_h2,
    refine_concepts_from_prob,
    selected_names,
    set_eval_seed,
    setup_for_split,
    write_tsv,
)
from metrics import compute_concept_metric


SUMMARY_FIELDS = [
    "dataset", "subset_source", "select_split", "eval_split", "class_id", "class_name",
    "selected_concept_indices", "selected_concept_names", "set_size", "valid_set",
    "eval_n", "positive_n", "negative_n",
    "full_concept_F1_all", "unknown_concept_F1_all", "oracle_concept_F1_all",
    "full_auroc", "oracle_auroc", "full_auprc", "oracle_auprc",
    "full_balanced_acc", "oracle_balanced_acc",
    "full_precision", "oracle_precision", "full_recall", "oracle_recall",
    "full_specificity", "oracle_specificity", "full_binary_F1", "oracle_binary_F1",
    "full_mean_pos_score", "oracle_mean_pos_score",
    "full_mean_neg_score", "oracle_mean_neg_score",
]

AGG_FIELDS = [
    "dataset", "subset_source", "select_split", "eval_split", "rows", "valid_rows",
    "avg_set_size_valid",
    "macro_full_auroc_valid", "macro_oracle_auroc_valid",
    "macro_full_auprc_valid", "macro_oracle_auprc_valid",
    "macro_full_balanced_acc_valid", "macro_oracle_balanced_acc_valid",
    "macro_full_precision_valid", "macro_oracle_precision_valid",
    "macro_full_recall_valid", "macro_oracle_recall_valid",
    "macro_full_specificity_valid", "macro_oracle_specificity_valid",
    "macro_full_binary_F1_valid", "macro_oracle_binary_F1_valid",
]



def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate class-specific oracle subsets as one-vs-rest verifiers."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--select_split", default="val", choices=["train", "val", "validation", "test"])
    parser.add_argument("--eval_split", default="test", choices=["val", "validation", "test"])
    parser.add_argument("--subset_sources", default="greedy,ranked")
    parser.add_argument("--subset-summary", default="")
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.max_samples < 0:
        raise ValueError("--max_samples must be non-negative")
    return args


def as_bool(value):
    return str(value).strip().lower() not in {"0", "false", "no", "n"}


def subset_summary_path(args, source):
    return os.path.join(
        PROJECT_ROOT,
        "minset_extraction",
        SOURCE_DIRS[source],
        args.dataset,
        f"{args.select_split}_to_{args.eval_split}",
        Path(args.checkpoint).stem,
        "class_minimal_set_summary.tsv",
    )


def output_dir(args):
    return os.path.join(
        PROJECT_ROOT,
        "minset_extraction",
        "results_oracle_class_subset_verification",
        args.dataset,
        f"{args.select_split}_to_{args.eval_split}",
        Path(args.checkpoint).stem,
    )


def load_subset_rows(path, source):
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="	"):
            rows.append({
                "subset_source": source,
                "class_id": int(row["class_id"]),
                "selected_concept_indices": [
                    int(idx) for idx in parse_json_list(row.get("selected_concept_indices", "[]"))
                ],
                "selected_concept_names": [
                    str(name) for name in parse_json_list(row.get("selected_concept_names", "[]"))
                ],
                "valid_set": as_bool(row.get("valid_set", True)),
            })
    return rows


def discover_subset_rows(args):
    if args.subset_summary:
        path = os.path.abspath(args.subset_summary)
        if not os.path.exists(path):
            raise FileNotFoundError(f"--subset-summary not found: {path}")
        pass
        return load_subset_rows(path, "custom")

    rows = []
    sources = [s.strip().lower() for s in args.subset_sources.split(",") if s.strip()]
    for source in sources:
        if source not in SOURCE_DIRS:
            raise ValueError(f"Unknown subset source={source!r}")
        path = subset_summary_path(args, source)
        if not os.path.exists(path):
            pass
            continue
        pass
        rows.extend(load_subset_rows(path, source))
    if not rows:
        raise FileNotFoundError("No subset summary rows were loaded")
    return rows


def concept_f1(c_prob, c_true):
    _, c_f1 = compute_concept_metric(c_prob, c_true)
    return float(c_f1.item() if torch.is_tensor(c_f1) else c_f1)


def safe_auc(y_true, score, kind):
    if len(np.unique(y_true)) < 2:
        return float("nan")
    if kind == "roc":
        return float(sk_metrics.roc_auc_score(y_true, score))
    return float(sk_metrics.average_precision_score(y_true, score))


def binary_metrics(y_true, score, pred_pos):
    tp = int(((pred_pos == 1) & (y_true == 1)).sum())
    tn = int(((pred_pos == 0) & (y_true == 0)).sum())
    fp = int(((pred_pos == 1) & (y_true == 0)).sum())
    fn = int(((pred_pos == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    binary_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "auroc": safe_auc(y_true, score, "roc"),
        "auprc": safe_auc(y_true, score, "pr"),
        "balanced_acc": 0.5 * (recall + specificity),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "binary_F1": binary_f1,
        "mean_pos_score": float(score[y_true == 1].mean()) if (y_true == 1).any() else float("nan"),
        "mean_neg_score": float(score[y_true == 0].mean()) if (y_true == 0).any() else float("nan"),
    }


def one_vs_rest(y, logits, class_id):
    y_true = (y.numpy().astype(np.int64) == int(class_id)).astype(np.int64)
    score = F.softmax(logits, dim=1).numpy()[:, int(class_id)]
    pred_pos = (logits.argmax(dim=1).numpy().astype(np.int64) == int(class_id)).astype(np.int64)
    return binary_metrics(y_true, score, pred_pos)


@torch.no_grad()
def oracle_forward(model, c_gt, selected, device):
    c_chunks, logit_chunks = [], []
    n_samples, n_concepts = c_gt.shape
    selected = [int(idx) for idx in selected]
    for start in range(0, n_samples, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_samples)
        c_used = torch.full((end - start, n_concepts), UNKNOWN_C_VALUE, device=device)
        u_used = torch.full((end - start, n_concepts), UNKNOWN_U_VALUE, device=device)
        if selected:
            c_used[:, selected] = c_gt[start:end, selected].to(device)
            u_used[:, selected] = SELECTED_U_VALUE
        p_refined, _ = refine_concepts_from_prob(model, c_used.float(), u_used.float())
        c_chunks.append(p_refined.detach().cpu())
        logit_chunks.append(predict_y_h2(model, p_refined).detach().cpu())
    return torch.cat(c_chunks, dim=0), torch.cat(logit_chunks, dim=0)


def add_metrics(row, prefix, values):
    for key, value in values.items():
        row[f"{prefix}_{key}"] = value


def mean(rows, key):
    vals = [float(row[key]) for row in rows if not np.isnan(float(row[key]))]
    return float(np.mean(vals)) if vals else float("nan")


def make_row(args, subset_row, class_names, concept_names, cache, full_logits, unknown_c, oracle_c, oracle_logits):
    class_id = int(subset_row["class_id"])
    selected = [int(idx) for idx in subset_row["selected_concept_indices"]]
    names = subset_row["selected_concept_names"] or selected_names(selected, concept_names)
    is_pos = cache["y"] == class_id
    row = {}
    row["dataset"] = args.dataset
    row["subset_source"] = subset_row["subset_source"]
    row["select_split"] = args.select_split
    row["eval_split"] = args.eval_split
    row["class_id"] = class_id
    row["class_name"] = class_names[class_id] if class_id < len(class_names) else "class_" + str(class_id)
    row["selected_concept_indices"] = json_dumps(selected)
    row["selected_concept_names"] = json_dumps(names)
    row["set_size"] = len(selected)
    row["valid_set"] = bool(subset_row["valid_set"])
    row["eval_n"] = int(cache["y"].numel())
    row["positive_n"] = int(is_pos.sum().item())
    row["negative_n"] = int((~is_pos).sum().item())
    row["full_concept_F1_all"] = concept_f1(cache["p_refined"], cache["c_gt"])
    row["unknown_concept_F1_all"] = concept_f1(unknown_c, cache["c_gt"])
    row["oracle_concept_F1_all"] = concept_f1(oracle_c, cache["c_gt"])
    add_metrics(row, "full", one_vs_rest(cache["y"], full_logits, class_id))
    add_metrics(row, "oracle", one_vs_rest(cache["y"], oracle_logits, class_id))
    return row


def aggregate(args, rows):
    out = []
    sources = sorted(set([row["subset_source"] for row in rows]))
    for source in sources:
        source_rows = [row for row in rows if row["subset_source"] == source]
        valid_rows = [row for row in source_rows if row["valid_set"]]
        agg = dict()
        agg["dataset"] = args.dataset
        agg["subset_source"] = source
        agg["select_split"] = args.select_split
        agg["eval_split"] = args.eval_split
        agg["rows"] = len(source_rows)
        agg["valid_rows"] = len(valid_rows)
        agg["avg_set_size_valid"] = mean(valid_rows, "set_size") if valid_rows else float("nan")
        for metric in ["auroc", "auprc", "balanced_acc", "precision", "recall", "specificity", "binary_F1"]:
            agg["macro_full_" + metric + "_valid"] = mean(valid_rows, "full_" + metric) if valid_rows else float("nan")
            agg["macro_oracle_" + metric + "_valid"] = mean(valid_rows, "oracle_" + metric) if valid_rows else float("nan")
        out.append(agg)
    return out


@torch.no_grad()
def main():
    args = parse_args()
    out_dir = output_dir(args)
    summary_path = os.path.join(out_dir, "oracle_class_subset_verification_summary.tsv")
    aggregate_path = os.path.join(out_dir, "oracle_class_subset_verification_aggregate.tsv")
    if (os.path.exists(summary_path) or os.path.exists(aggregate_path)) and not args.overwrite:
        pass
        return
    set_eval_seed(args.seed)
    configs = build_configs(args.config)
    model, datamodule, device = build_model_and_datamodule(configs, args.checkpoint, args.eval_split)
    setup_for_split(datamodule, args.eval_split)
    concept_names, class_names = get_names(datamodule, int(configs.data.n_concepts), int(configs.data.n_classes))
    subset_rows = discover_subset_rows(args)
    pass
    cache = cache_split(model, datamodule, args.eval_split, args.max_samples, device)
    full_logits = predict_y_h2(model, cache["p_refined"].to(device)).detach().cpu()
    unknown_c, _ = oracle_forward(model, cache["c_gt"], [], device)
    rows = []
    for subset_row in subset_rows:
        oracle_c, oracle_logits = oracle_forward(model, cache["c_gt"], subset_row["selected_concept_indices"], device)
        rows.append(make_row(args, subset_row, class_names, concept_names, cache, full_logits, unknown_c, oracle_c, oracle_logits))
    rows.sort(key=lambda row: (row["subset_source"], int(row["class_id"])))
    write_tsv(summary_path, rows, SUMMARY_FIELDS)
    write_tsv(aggregate_path, aggregate(args, rows), AGG_FIELDS)
    pass


if __name__ == "__main__":
    main()
