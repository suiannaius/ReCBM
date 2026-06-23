import argparse
import os
import shutil
import sys
import tempfile

import torch

from eval_common import (
    parse_eval_args_common,
    set_eval_seed,
    unpack_batch,
    build_configs_from_remaining_argv,
    build_model_and_datamodule,
    get_eval_dataloader,
    save_json,
    save_table_tsv,
    extract_raw_concepts,
    refine_concepts_from_prob,
    concat_tensor_list,
    add_state_metrics,
    add_masked_transition_rates,
    run_quiet_subprocess,
)


ORDERED_KEYS = [
    "band_low",
    "band_high",
    "band_coverage",
    "band_raw_error_rate",
    "c_raw_f1",
    "c_natural_refined_f1",
    "c_band_u_selective_f1",
    "delta_c_f1",
    "y_raw_h1_acc",
    "y_natural_refined_h2_acc",
    "y_band_u_selective_h2_acc",
    "delta_y_acc",
    "band_wrong_to_correct_count",
    "band_correct_to_wrong_count",
    "band_net_correct_gain_count",
    "band_wrong_to_correct_rate",
    "band_correct_to_wrong_rate",
]


def parse_exp_args(remaining):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--band-low", type=float, default=0.4)
    parser.add_argument("--band-high", type=float, default=0.6)
    parser.add_argument("--sweep-bands", type=str, default=None)
    parser.add_argument("--uncertainty-target", type=float, default=1.0)
    return parser.parse_known_args(remaining)


def _band_tag(low, high):
    def tag(x):
        return str(float(x)).rstrip("0").rstrip(".").replace(".", "p").replace("-", "m")
    return f"{tag(low)}_{tag(high)}"


def _strip_arg(argv, name, has_value=True):
    out = []
    skip_next = False
    for idx, item in enumerate(argv):
        if skip_next:
            skip_next = False
            continue
        if item == name:
            if has_value and idx + 1 < len(argv):
                skip_next = True
            continue
        out.append(item)
    return out


def parse_band_specs(value):
    specs = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Invalid band spec {part!r}; expected low:high")
        low, high = part.split(":", 1)
        specs.append((float(low), float(high)))
    if not specs:
        raise ValueError("--sweep-bands provided but no bands parsed")
    return specs


def run_band_sweep(common_args, exp_args):
    bands = parse_band_specs(exp_args.sweep_bands)
    base_root, base_ext = os.path.splitext(common_args.save_path)
    if base_ext == "":
        base_ext = ".json"

    child_argv_base = sys.argv[1:]
    for arg_name in ["--sweep-bands", "--band-low", "--band-high", "--save-path"]:
        child_argv_base = _strip_arg(child_argv_base, arg_name, has_value=True)

    header = None
    rows = []
    tmp_dir = tempfile.mkdtemp(prefix="ReCBM_probability_band_uncertainty_")
    try:
        for low, high in bands:
            band_path = os.path.join(tmp_dir, f"band_{_band_tag(low, high)}{base_ext}")
            cmd = [
                sys.executable,
                __file__,
                *child_argv_base,
                "--band-low",
                str(low),
                "--band-high",
                str(high),
                "--save-path",
                band_path,
            ]
            print(f"[sweep] running probability_band={low}:{high}")
            run_quiet_subprocess(cmd)

            table_path = os.path.splitext(band_path)[0] + "_table.tsv"
            with open(table_path, "r", encoding="utf-8") as f:
                table_lines = [line.rstrip("\n") for line in f.readlines()]
            if len(table_lines) < 2:
                raise RuntimeError(f"Invalid table file: {table_path}")
            if header is None:
                header = table_lines[0].split("\t")
            rows.append([f"{low}:{high}"] + table_lines[1].split("\t"))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    sweep_path = f"{base_root}_sweep_table.tsv"
    os.makedirs(os.path.dirname(sweep_path), exist_ok=True)
    with open(sweep_path, "w", encoding="utf-8") as f:
        f.write("\t".join(["band"] + header) + "\n")
        for row in rows:
            f.write("\t".join(row) + "\n")
    print(f"[saved] {sweep_path}")


def validate_band(low, high):
    if not 0.0 <= low <= 1.0:
        raise ValueError(f"--band-low must be in [0, 1], got {low}")
    if not 0.0 <= high <= 1.0:
        raise ValueError(f"--band-high must be in [0, 1], got {high}")
    if low > high:
        raise ValueError(f"--band-low must be <= --band-high, got {low}>{high}")


def safe_rate(num, den):
    return float(num / den) if den > 0 else 0.0


def add_band_transition(summary, c_before, c_after, c_true, band_mask):
    target = c_true >= 0.5
    before_correct = (c_before >= 0.5) == target
    after_correct = (c_after >= 0.5) == target
    raw_wrong = band_mask & (~before_correct)
    raw_correct = band_mask & before_correct
    wrong_to_correct = raw_wrong & after_correct
    correct_to_wrong = raw_correct & (~after_correct)

    wrong_count = float(raw_wrong.float().sum().item())
    correct_count = float(raw_correct.float().sum().item())
    w2c = float(wrong_to_correct.float().sum().item())
    c2w = float(correct_to_wrong.float().sum().item())
    summary["band_wrong_to_correct_count"] = w2c
    summary["band_correct_to_wrong_count"] = c2w
    summary["band_net_correct_gain_count"] = w2c - c2w
    summary["band_wrong_to_correct_rate"] = safe_rate(w2c, wrong_count)
    summary["band_correct_to_wrong_rate"] = safe_rate(c2w, correct_count)


@torch.no_grad()
def main():
    common_args, remaining = parse_eval_args_common(
        "Probability-band uncertainty intervention for ambiguous concept predictions"
    )
    set_eval_seed(common_args.seed)
    exp_args, config_remaining = parse_exp_args(remaining)
    if exp_args.sweep_bands is not None:
        run_band_sweep(common_args, exp_args)
        return

    validate_band(exp_args.band_low, exp_args.band_high)
    if not 0.0 <= exp_args.uncertainty_target <= 1.0:
        raise ValueError(f"--uncertainty-target must be in [0, 1], got {exp_args.uncertainty_target}")

    configs = build_configs_from_remaining_argv(config_remaining)
    model, datamodule, device = build_model_and_datamodule(configs, common_args.ckpt, common_args.split)
    loader = get_eval_dataloader(datamodule, common_args.split)

    buffers = {k: [] for k in [
        "y", "c", "c_raw", "u_raw", "c_natural_refined", "c_band_u_refined", "c_band_u_selective", "band_mask",
    ]}

    for batch_idx, batch in enumerate(loader):
        if common_args.num_batches > 0 and batch_idx >= common_args.num_batches:
            break
        x, y, c, _ = unpack_batch(batch)
        x = x.to(device)
        y = y.to(device)
        c = c.to(device).float()

        _, _, c_raw, u_raw = extract_raw_concepts(model, x)
        c_natural_refined, _ = refine_concepts_from_prob(model, c_raw, u_raw)

        band_mask = (c_raw >= float(exp_args.band_low)) & (c_raw <= float(exp_args.band_high))
        u_band = u_raw.clone()
        u_band[band_mask] = float(exp_args.uncertainty_target)
        c_band_u_refined, _ = refine_concepts_from_prob(model, c_raw, u_band)
        c_band_u_selective = torch.where(band_mask, c_band_u_refined, c_raw)

        buffers["y"].append(y.detach().cpu())
        buffers["c"].append(c.detach().cpu())
        buffers["c_raw"].append(c_raw.detach().cpu())
        buffers["u_raw"].append(u_raw.detach().cpu())
        buffers["c_natural_refined"].append(c_natural_refined.detach().cpu())
        buffers["c_band_u_refined"].append(c_band_u_refined.detach().cpu())
        buffers["c_band_u_selective"].append(c_band_u_selective.detach().cpu())
        buffers["band_mask"].append(band_mask.detach().cpu())

    data = {k: concat_tensor_list(v) for k, v in buffers.items()}
    y = data["y"]
    c = data["c"]
    c_raw = data["c_raw"]
    c_natural = data["c_natural_refined"]
    c_selective = data["c_band_u_selective"]
    band_mask = data["band_mask"].bool()

    summary = {
        "band_low": float(exp_args.band_low),
        "band_high": float(exp_args.band_high),
        "uncertainty_target": float(exp_args.uncertainty_target),
        "band_count": float(band_mask.float().sum().item()),
        "band_coverage": float(band_mask.float().mean().item()),
    }
    raw_correct = (c_raw >= 0.5) == (c >= 0.5)
    band_wrong_count = float((band_mask & (~raw_correct)).float().sum().item())
    band_count = float(band_mask.float().sum().item())
    summary["band_raw_error_rate"] = safe_rate(band_wrong_count, band_count)
    summary["global_raw_error_rate"] = float((~raw_correct).float().mean().item())

    add_state_metrics(
        summary,
        model,
        {
            "c_raw": c_raw,
            "c_natural_refined": c_natural,
            "c_band_u_selective": c_selective,
        },
        y,
        c,
    )
    summary["delta_c_f1"] = summary["c_band_u_selective_f1"] - summary["c_raw_f1"]
    summary["delta_c_acc"] = summary["c_band_u_selective_acc"] - summary["c_raw_acc"]
    summary["delta_y_acc"] = summary["y_band_u_selective_h2_acc"] - summary["y_raw_h1_acc"]
    summary["delta_y_f1"] = summary["y_band_u_selective_h2_f1"] - summary["y_raw_h1_f1"]

    add_band_transition(summary, c_raw, c_selective, c, band_mask)
    add_masked_transition_rates(
        summary,
        "c_raw",
        "c_band_u_selective",
        c_raw,
        c_selective,
        c,
        band_mask,
    )

    result = {
        "experiment": "probability_band_uncertainty",
        "config": {
            "band_low": exp_args.band_low,
            "band_high": exp_args.band_high,
            "uncertainty_target": exp_args.uncertainty_target,
            "split": common_args.split,
            "num_batches": common_args.num_batches,
        },
        "summary": summary,
    }
    save_json(result, common_args.save_path)
    save_table_tsv(summary, ORDERED_KEYS, common_args.save_path)

    print("\n[probability_band_uncertainty key metrics]")
    for key in ORDERED_KEYS:
        value = summary.get(key)
        if isinstance(value, float):
            print(f"{key:<45s}: {value:.6f}")
        else:
            print(f"{key:<45s}: {value}")


if __name__ == "__main__":
    main()
