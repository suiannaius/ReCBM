import csv
import json
import os
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Sequence

import torch


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def to_float(value: Any) -> float:
    if torch.is_tensor(value):
        return float(value.detach().cpu().item())
    return float(value)


def to_int(value: Any) -> int:
    if torch.is_tensor(value):
        return int(value.detach().cpu().item())
    return int(value)


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def tensor_to_list(tensor: torch.Tensor, precision: int = 6) -> List[float]:
    values = tensor.detach().cpu().flatten().tolist()
    return [round(float(v), precision) for v in values]


def normalize_01(values: torch.Tensor) -> torch.Tensor:
    values = values.float()
    min_value = values.min()
    max_value = values.max()
    if float(max_value.item()) <= 0.0:
        return torch.zeros_like(values)
    if float((max_value - min_value).item()) < 1e-12:
        return torch.ones_like(values)
    return (values - min_value) / (max_value - min_value)


def safe_mean(values: Sequence[float]) -> float:
    if len(values) == 0:
        return 0.0
    return float(sum(values) / len(values))


def write_tsv(path: str, rows: List[Dict[str, Any]], fieldnames: List[str] = None) -> None:
    ensure_dir(os.path.dirname(path))
    if len(rows) == 0 and fieldnames is None:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("")
        pass
        return

    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row.keys():
                if key not in fieldnames:
                    fieldnames.append(key)

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    pass


def summarize_rows(
    rows: Iterable[Dict[str, Any]],
    group_keys: Sequence[str],
    metric_keys: Sequence[str],
) -> List[Dict[str, Any]]:
    groups: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in group_keys)].append(row)

    summary_rows: List[Dict[str, Any]] = []
    for group_values, group_rows in sorted(groups.items(), key=lambda item: item[0]):
        out = {key: value for key, value in zip(group_keys, group_values)}
        out["n"] = len(group_rows)
        for metric_key in metric_keys:
            vals = [
                float(row[metric_key])
                for row in group_rows
                if metric_key in row and row[metric_key] not in ["", None]
            ]
            out[f"{metric_key}_mean"] = safe_mean(vals)
        summary_rows.append(out)
    return summary_rows


def make_matched_low_vs_high(
    rows: Iterable[Dict[str, Any]],
    low_condition: str,
    high_condition: str,
    metric_keys: Sequence[str],
) -> List[Dict[str, Any]]:
    indexed = {
        (row["sample_index"], row["K"], row["condition"]): row
        for row in rows
    }
    out_rows: List[Dict[str, Any]] = []
    keys = sorted({(row["sample_index"], row["K"]) for row in rows})
    for sample_index, k_value in keys:
        low = indexed.get((sample_index, k_value, low_condition))
        high = indexed.get((sample_index, k_value, high_condition))
        if low is None or high is None:
            continue
        out = {
            "dataset": low["dataset"],
            "split": low["split"],
            "sample_index": sample_index,
            "K": k_value,
            "low_condition": low_condition,
            "high_condition": high_condition,
            "low_pred_y": low.get("cf_pred_y", ""),
            "high_pred_y": high.get("cf_pred_y", ""),
        }
        for metric_key in metric_keys:
            if metric_key in low and metric_key in high:
                low_value = float(low[metric_key])
                high_value = float(high[metric_key])
                out[f"low_{metric_key}"] = low_value
                out[f"high_{metric_key}"] = high_value
                out[f"delta_low_minus_high_{metric_key}"] = low_value - high_value
        out_rows.append(out)
    return out_rows
