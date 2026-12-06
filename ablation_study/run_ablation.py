#!/usr/bin/env python3
"""Train, evaluate, and aggregate the ReCBM component ablations.

This is the only user-facing entry point for the ablation study. It delegates
training and metric computation to the repository's canonical entry points so
the ablations use exactly the same protocol as the full model.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Dict, List, Sequence

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
# When this file is launched as ``python ablation_study/run_ablation.py``,
# Python puts ``ablation_study/`` rather than the repository root at the front
# of sys.path.  ReCBM checkpoints contain a pickled ``configs.Configs`` object,
# so torch.load() must be able to import the top-level configs package.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULT_ROOT = PROJECT_ROOT / "ablation_study" / "results"
CHECKPOINT_ROOT = PROJECT_ROOT / "checkpoints" / "ablation"

DATASETS = ("cub112", "wbc", "synthetic")
ABLATIONS = (
    "full",
    "no_co",
    "no_imp",
    "no_exc",
    "no_co_imp",
    "no_co_exc",
    "no_imp_exc",
    "no_relations",
    "no_gating",
)
DEFAULT_SEEDS = (0, 1, 2)
CONFIG_PATHS = {
    "cub112": "configs/cub_112.yaml",
    "wbc": "configs/wbc.yaml",
    "synthetic": "configs/synthetic.yaml",
}


def configure_workspace(workspace_root: str | None, config_override: str | None) -> None:
    """Isolate a rerun while preserving the historical directory layout by default."""
    global RESULT_ROOT, CHECKPOINT_ROOT
    if workspace_root:
        root = Path(workspace_root).expanduser().resolve()
        RESULT_ROOT = root / "results"
        CHECKPOINT_ROOT = root / "checkpoints"
    if config_override:
        CONFIG_PATHS["synthetic"] = str(Path(config_override).expanduser().resolve())
ABLATION_CONFIG = {
    "full": {"disabled_relations": [], "gating_mode": "normal"},
    "no_co": {"disabled_relations": ["co"], "gating_mode": "normal"},
    "no_imp": {"disabled_relations": ["imp"], "gating_mode": "normal"},
    "no_exc": {"disabled_relations": ["exc"], "gating_mode": "normal"},
    "no_co_imp": {"disabled_relations": ["co", "imp"], "gating_mode": "normal"},
    "no_co_exc": {"disabled_relations": ["co", "exc"], "gating_mode": "normal"},
    "no_imp_exc": {"disabled_relations": ["imp", "exc"], "gating_mode": "normal"},
    "no_relations": {
        "disabled_relations": ["co", "imp", "exc"],
        "gating_mode": "normal",
    },
    "no_gating": {"disabled_relations": [], "gating_mode": "all_one"},
}
CORRUPTIONS = ("flip", "missing")


def parse_selection(value: str, allowed: Sequence[str], label: str) -> List[str]:
    if value == "all":
        return list(allowed)
    values = [item.strip() for item in value.split(",") if item.strip()]
    invalid = sorted(set(values) - set(allowed))
    if invalid:
        raise ValueError(f"Unknown {label}: {invalid}; expected one of {list(allowed)} or 'all'")
    if not values:
        raise ValueError(f"At least one {label} is required")
    return values


def parse_seeds(value: str) -> List[int]:
    if value == "all":
        return list(DEFAULT_SEEDS)
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not seeds:
        raise ValueError("At least one seed is required")
    return seeds


def ablation_overrides(ablation: str) -> List[str]:
    spec = ABLATION_CONFIG[ablation]
    return [
        "--model.disabled_relations",
        repr(spec["disabled_relations"]),
        "--model.gating_mode",
        spec["gating_mode"],
    ]


def experiment_name(dataset: str, ablation: str, seed: int) -> str:
    return f"{dataset}/{ablation}/seed_{seed}"


def checkpoint_path(dataset: str, ablation: str, seed: int) -> Path:
    return CHECKPOINT_ROOT / dataset / ablation / f"seed_{seed}" / "best.pt"


def training_is_complete(dataset: str, ablation: str, seed: int) -> bool:
    checkpoint_dir = checkpoint_path(dataset, ablation, seed).parent
    exp_name = experiment_name(dataset, ablation, seed)
    report_candidates = (CHECKPOINT_ROOT.parent / "training_reports" / exp_name,)
    checkpoints_ok = (checkpoint_dir / "best.pt").exists() and (checkpoint_dir / "last.pt").exists()
    reports_ok = any(
        (report_dir / "test_metrics_best.json").exists()
        and (report_dir / "test_metrics_last.json").exists()
        for report_dir in report_candidates
    )
    return checkpoints_ok and reports_ok


def ratio_tag(corruption_ratio: float) -> str:
    return f"ratio_{corruption_ratio:g}".replace(".", "p")


def result_root(corruption_ratio: float) -> Path:
    # Preserve the original 50% result layout for backward compatibility, but
    # isolate every other corruption severity so an eval never overwrites an
    # existing paper result.
    if math.isclose(corruption_ratio, 0.5, rel_tol=0.0, abs_tol=1e-12):
        return RESULT_ROOT
    return RESULT_ROOT / ratio_tag(corruption_ratio)


def result_dir(dataset: str, ablation: str, seed: int, corruption_ratio: float = 0.5) -> Path:
    return result_root(corruption_ratio) / dataset / ablation / f"seed_{seed}"


def run_command(
    command: Sequence[str],
    dry_run: bool = False,
    env: Dict[str, str] | None = None,
) -> None:
    printable = " ".join(command)
    print(f"[run] {printable}", flush=True)
    if dry_run:
        return
    subprocess.run(command, cwd=PROJECT_ROOT, check=True, env=env)


def train_one(
    dataset: str,
    ablation: str,
    seed: int,
    device: str,
    dry_run: bool,
    max_epochs: int | None,
    overwrite: bool,
) -> None:
    if training_is_complete(dataset, ablation, seed) and not overwrite:
        print(f"[skip completed] {dataset}/{ablation}/seed_{seed}")
        return
    exp_name = experiment_name(dataset, ablation, seed)
    command = [
        sys.executable,
        "main.py",
        "--configs",
        CONFIG_PATHS[dataset],
        "--exp_name",
        exp_name,
        "--seed",
        str(seed),
        "--device",
        str(device),
        "--ckpt.save_dir",
        str(CHECKPOINT_ROOT),
        "--eval.save_dir",
        str(CHECKPOINT_ROOT.parent / "training_reports"),
        "--log.save_dir",
        str(CHECKPOINT_ROOT.parent / "logs"),
        "--xlxs.save_dir",
        str(CHECKPOINT_ROOT.parent / "xlxs"),
        "--relations.save_dir",
        str(CHECKPOINT_ROOT.parent / "relations"),
        *ablation_overrides(ablation),
    ]
    if max_epochs is not None:
        command.extend(["--opt.max_epochs", str(max_epochs)])
    train_env = os.environ.copy()
    train_env["WANDB_MODE"] = "offline"
    run_command(command, dry_run=dry_run, env=train_env)


def _nested_get(obj: Any, path: Sequence[str], default: Any = None) -> Any:
    current = obj
    for key in path:
        if isinstance(current, dict):
            if key not in current:
                return default
            current = current[key]
        elif hasattr(current, key):
            current = getattr(current, key)
        else:
            return default
    return current


def validate_checkpoint_config(path: Path, ablation: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {path}. Run --stage train first.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = _nested_get(checkpoint, ("hyper_parameters", "cfgs"), {})
    actual_disabled = list(_nested_get(cfg, ("model", "disabled_relations"), []))
    actual_gating = str(_nested_get(cfg, ("model", "gating_mode"), "normal"))
    expected = ABLATION_CONFIG[ablation]
    if sorted(actual_disabled) != sorted(expected["disabled_relations"]) or actual_gating != expected["gating_mode"]:
        raise ValueError(
            f"Checkpoint ablation mismatch for {path}: "
            f"found disabled_relations={actual_disabled}, gating_mode={actual_gating}; "
            f"expected {expected}"
        )


def _add_result_metadata(
    path: Path,
    dataset: str,
    ablation: str,
    seed: int,
    eval_seed: int,
    corruption_ratio: float,
) -> None:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    payload["ablation"] = {
        "dataset": dataset,
        "variant": ablation,
        "train_seed": seed,
        "eval_seed": eval_seed,
        "corruption_ratio": corruption_ratio,
        **ABLATION_CONFIG[ablation],
    }
    summary = payload.get("summary", {})
    prefix = "masked_c_raw_corrupted_to_c_raw_corrupted_refined" if payload.get("experiment") == "random_flip" else "masked_c_raw_missing_to_c_raw_missing_refined"
    repaired = summary.get(f"{prefix}_wrong_to_correct_count_per_sample")
    damaged = summary.get(f"{prefix}_correct_to_wrong_count_per_sample")
    if isinstance(repaired, (int, float)) and isinstance(damaged, (int, float)):
        summary[f"{prefix}_net_recovery_count_per_sample"] = float(repaired) - float(damaged)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def eval_one(
    dataset: str,
    ablation: str,
    seed: int,
    device: str,
    dry_run: bool,
    num_batches: int,
    corruption_ratio: float,
) -> None:
    ckpt = checkpoint_path(dataset, ablation, seed)
    if not dry_run:
        validate_checkpoint_config(ckpt, ablation)
    out_dir = result_dir(dataset, ablation, seed, corruption_ratio)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_seed = seed
    common = [
        "--dataset",
        dataset,
        "--ckpt",
        str(ckpt),
        "--split",
        "test",
        "--seed",
        str(eval_seed),
        "--configs",
        CONFIG_PATHS[dataset],
        "--device",
        str(device),
        *ablation_overrides(ablation),
    ]
    if num_batches > 0:
        common.extend(["--num-batches", str(num_batches)])

    jobs = [
        (
            "flip",
            "eval_experiments/eval_random_flip.py",
            ["--flip-ratio", str(corruption_ratio), "--flip-mode", "hard", "--uncertainty-target", "1.0"],
        ),
        (
            "missing",
            "eval_experiments/eval_concept_missing.py",
            ["--missing-ratio", str(corruption_ratio), "--missing-value", "0.5", "--uncertainty-target", "1.0"],
        ),
    ]
    for corruption, script, extra in jobs:
        output = out_dir / f"{corruption}.json"
        command = [sys.executable, script, *common, "--save-path", str(output), *extra]
        run_command(command, dry_run=dry_run)
        if not dry_run:
            _add_result_metadata(
                output,
                dataset,
                ablation,
                seed,
                eval_seed,
                corruption_ratio,
            )


def _numeric_summary(payload: Dict[str, Any]) -> Dict[str, float]:
    result: Dict[str, float] = {}
    for key, value in payload.get("summary", {}).items():
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
            result[key] = float(value)
    return result


def load_result(
    dataset: str,
    ablation: str,
    seed: int,
    corruption: str,
    corruption_ratio: float = 0.5,
) -> Dict[str, Any]:
    path = result_dir(dataset, ablation, seed, corruption_ratio) / f"{corruption}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing result: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    metadata = payload.get("ablation", {})
    expected = (dataset, ablation, seed, seed)
    actual = (
        metadata.get("dataset"),
        metadata.get("variant"),
        metadata.get("train_seed"),
        metadata.get("eval_seed"),
    )
    if actual != expected:
        raise ValueError(f"Result metadata mismatch in {path}: found {actual}, expected {expected}")
    return payload


def write_aggregate(
    datasets: Sequence[str],
    ablations: Sequence[str],
    seeds: Sequence[int],
    corruption_ratio: float,
) -> None:
    grouped: Dict[tuple, List[float]] = defaultdict(list)
    mask_fingerprints: Dict[tuple, set] = defaultdict(set)
    for dataset in datasets:
        for ablation in ablations:
            for seed in seeds:
                for corruption in CORRUPTIONS:
                    payload = load_result(
                        dataset, ablation, seed, corruption, corruption_ratio
                    )
                    fingerprint_key = "raw_flip_mask_sha256" if corruption == "flip" else "raw_missing_mask_sha256"
                    fingerprint = payload.get("summary", {}).get(fingerprint_key)
                    if not isinstance(fingerprint, str) or not fingerprint:
                        raise ValueError(
                            f"Missing paired-mask fingerprint {fingerprint_key} for "
                            f"{dataset}/{ablation}/seed_{seed}/{corruption}"
                        )
                    mask_fingerprints[(dataset, seed, corruption)].add(fingerprint)
                    for metric, value in _numeric_summary(payload).items():
                        grouped[(dataset, ablation, corruption, metric)].append(value)

    for key, fingerprints in sorted(mask_fingerprints.items()):
        if len(fingerprints) != 1:
            raise ValueError(f"Corruption masks are not paired across ablations for {key}")

    expected_count = len(seeds)
    rows: List[Dict[str, Any]] = []
    means: Dict[tuple, float] = {}
    for key, values in sorted(grouped.items()):
        if len(values) != expected_count:
            raise ValueError(f"Incomplete aggregate group {key}: got {len(values)}, expected {expected_count}")
        means[key] = mean(values)

    for (dataset, ablation, corruption, metric), avg in sorted(means.items()):
        values = grouped[(dataset, ablation, corruption, metric)]
        baseline = means.get((dataset, "full", corruption, metric))
        rows.append({
            "dataset": dataset,
            "ablation": ablation,
            "corruption": corruption,
            "metric": metric,
            "n_seeds": len(values),
            "mean": avg,
            "std": stdev(values) if len(values) > 1 else 0.0,
            "delta_vs_full": "" if baseline is None else avg - baseline,
        })

    output_root = result_root(corruption_ratio)
    output_root.mkdir(parents=True, exist_ok=True)
    fieldnames = ["dataset", "ablation", "corruption", "metric", "n_seeds", "mean", "std", "delta_vs_full"]
    for suffix, delimiter in (("csv", ","), ("tsv", "\t")):
        path = output_root / f"ablation_summary.{suffix}"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter=delimiter)
            writer.writeheader()
            writer.writerows(rows)
        print(f"[saved] {path}")
    json_path = output_root / "ablation_summary.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "protocol": {
                    "datasets": list(datasets),
                    "ablations": list(ablations),
                    "seeds": list(seeds),
                    "flip_ratio": corruption_ratio,
                    "flip_mode": "hard",
                    "missing_ratio": corruption_ratio,
                    "missing_value": 0.5,
                },
                "rows": rows,
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )
    print(f"[saved] {json_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ReCBM relation/gating ablations")
    parser.add_argument("--ablation", default="all", help=f"One/comma-separated {ABLATIONS}, or all")
    parser.add_argument("--dataset", default="all", help=f"One/comma-separated {DATASETS}, or all")
    parser.add_argument("--seed", default="all", help="One/comma-separated integer seeds, or all (0,1,2)")
    parser.add_argument("--stage", choices=("train", "eval", "all", "aggregate"), default="all")
    parser.add_argument("--device", default="0", help="Lightning device index used by training/evaluation configs")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them")
    parser.add_argument("--overwrite", action="store_true", help="Rerun a completed training cell")
    parser.add_argument("--num-batches", type=int, default=-1, help="Limit eval batches for smoke tests")
    parser.add_argument(
        "--corruption-ratio",
        type=float,
        default=0.5,
        help=(
            "Fraction of concepts corrupted during flip/missing evaluation. "
            "The default 0.5 keeps the legacy output layout; other values are "
            "written under results/ratio_<value>/ so existing results survive."
        ),
    )
    parser.add_argument("--max-epochs", type=int, default=None, help="Override epochs for training smoke tests")
    parser.add_argument("--workspace-root", default=None, help="Isolated ablation artifact root")
    parser.add_argument("--config", default=None, help="Override config path for one selected dataset")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    datasets = parse_selection(args.dataset, DATASETS, "dataset")
    if args.config and len(datasets) != 1:
        raise ValueError("--config requires exactly one selected dataset")
    configure_workspace(args.workspace_root, args.config)
    ablations = parse_selection(args.ablation, ABLATIONS, "ablation")
    seeds = parse_seeds(args.seed)
    if not 0.0 <= args.corruption_ratio <= 1.0:
        raise ValueError("--corruption-ratio must be in [0, 1]")

    if args.stage in {"train", "all"}:
        for dataset in datasets:
            for ablation in ablations:
                for seed in seeds:
                    train_one(dataset, ablation, seed, args.device, args.dry_run, args.max_epochs, args.overwrite)
    if args.stage in {"eval", "all"}:
        for dataset in datasets:
            for ablation in ablations:
                for seed in seeds:
                    eval_one(
                        dataset,
                        ablation,
                        seed,
                        args.device,
                        args.dry_run,
                        args.num_batches,
                        args.corruption_ratio,
                    )
    if args.stage == "aggregate" or (args.stage == "all" and not args.dry_run):
        write_aggregate(datasets, ablations, seeds, args.corruption_ratio)


if __name__ == "__main__":
    main()
