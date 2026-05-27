import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import torch

from eval_common import (
    parse_eval_args_common,
    set_eval_seed,
    build_configs_from_remaining_argv,
    build_model_and_datamodule,
    get_eval_dataloader,
    save_json,
    save_table_tsv,
    extract_raw_concepts,
    refine_concepts_from_prob,
    add_state_metrics,
    concat_tensor_list,
)


def use_default_save_path_with_exp_name(common_args):
    has_explicit_save_path = (
        "--save-path" in sys.argv
        or any(arg.startswith("--save-path=") for arg in sys.argv[1:])
    )
    if has_explicit_save_path or common_args.dataset is None:
        return

    script_name = os.path.splitext(os.path.basename(sys.argv[0]))[0]
    save_name = script_name.replace("eval_", "")
    result_group = common_args.exp_name if common_args.exp_name is not None else common_args.dataset
    common_args.save_path = f"eval_results/{result_group}/{save_name}.json"


def get_ordered_table_keys():
    return [
        "y_raw_h1_acc",
        "y_raw_refined_h1_acc",
        "y_raw_refined_h2_acc",
        "y_raw_intervene_on_c_h1_acc",
        "y_raw_intervene_on_c_refined_h1_acc",
        "y_raw_intervene_on_c_refined_h2_acc",
        "c_raw_f1",
        "c_raw_refined_f1",
        "c_raw_intervene_on_c_f1",
        "c_raw_intervene_on_c_refined_f1",
        "raw_prediction_wrong_ratio",
        "candidate_intervention_ratio",
        "selected_intervention_ratio",
    ]


def print_table_metrics(summary):
    ordered_keys = get_ordered_table_keys()
    print("\n" + "=" * 100)
    print("[oracle_concept_and_uncertainty_intervention] Ordered Table Metrics")
    print("=" * 100)
    for key in ordered_keys:
        value = summary.get(key, None)
        if value is None:
            print(f"{key:95s}: MISSING")
        elif isinstance(value, float):
            print(f"{key:95s}: {value:.6f}")
        else:
            print(f"{key:95s}: {value}")
    print("-" * 100)
    print("TSV values:")
    print("\t".join("" if summary.get(key, None) is None else f"{float(summary[key]):.6f}" for key in ordered_keys))
    print("=" * 100 + "\n")


def _ratio_tag(ratio):
    return str(ratio).replace(".", "p").replace("-", "m")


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


def run_ratio_sweep(common_args, exp_args):
    ratios = [float(x.strip()) for x in exp_args.sweep_ratios.split(",") if x.strip() != ""]
    if len(ratios) == 0:
        raise ValueError("--sweep-ratios was provided but no ratios were parsed.")

    base_root, base_ext = os.path.splitext(common_args.save_path)
    if base_ext == "":
        base_ext = ".json"

    child_argv_base = sys.argv[1:]
    for arg_name in ["--sweep-ratios", "--intervention-ratio", "--save-path"]:
        child_argv_base = _strip_arg(child_argv_base, arg_name, has_value=True)

    header = None
    rows = []
    tmp_dir = tempfile.mkdtemp(prefix="ReCBM_concept_intervention_sweep_")
    try:
        for ratio in ratios:
            ratio_path = os.path.join(tmp_dir, f"ratio_{_ratio_tag(ratio)}{base_ext}")
            cmd = [
                sys.executable,
                __file__,
                *child_argv_base,
                "--intervention-ratio",
                str(ratio),
                "--save-path",
                ratio_path,
            ]
            print("\n" + "=" * 100)
            print(f"[sweep] running intervention_ratio={ratio}")
            print("=" * 100)
            subprocess.run(cmd, check=True)

            table_path = os.path.splitext(ratio_path)[0] + "_table.tsv"
            with open(table_path, "r", encoding="utf-8") as f:
                table_lines = [line.rstrip("\n") for line in f.readlines()]
            if len(table_lines) < 2:
                raise RuntimeError(f"Invalid table file: {table_path}")
            if header is None:
                header = table_lines[0].split("\t")
            rows.append([str(ratio)] + table_lines[1].split("\t"))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    sweep_path = f"{base_root}_sweep_table.tsv"
    os.makedirs(os.path.dirname(sweep_path), exist_ok=True)
    with open(sweep_path, "w", encoding="utf-8") as f:
        f.write("\t".join(["ratio"] + header) + "\n")
        for row in rows:
            f.write("\t".join(row) + "\n")
    print(f"[saved] {sweep_path}")


@torch.no_grad()
def sample_subset_from_mask(base_mask: torch.Tensor, sample_ratio: float) -> torch.Tensor:
    # Always consume one random tensor so all sweep ratios preserve the same RNG trajectory.
    sample_ratio = max(0.0, min(1.0, float(sample_ratio)))
    rand = torch.rand_like(base_mask.float())
    return base_mask.bool() & (rand < sample_ratio)


@torch.no_grad()
def oracle_intervene_concept_positions(
    raw_concept_prob: torch.Tensor,
    concept_gt: torch.Tensor,
    candidate_mask: torch.Tensor,
    intervention_ratio: float = 0.3,
):
    selected_intervention_mask = sample_subset_from_mask(
        candidate_mask, intervention_ratio
    )
    intervened_concept_prob = raw_concept_prob.clone()
    intervened_concept_prob[selected_intervention_mask] = concept_gt[
        selected_intervention_mask
    ]
    intervened_concept_prob = intervened_concept_prob.clamp(1e-6, 1.0 - 1e-6)
    return intervened_concept_prob, selected_intervention_mask


@torch.no_grad()
def lock_uncertainty_on_selected_positions(
    raw_uncertainty: torch.Tensor,
    selected_mask: torch.Tensor,
    locked_uncertainty_value: float = 0.0,
):
    locked_uncertainty = raw_uncertainty.clone()
    locked_uncertainty[selected_mask] = locked_uncertainty_value
    return locked_uncertainty.clamp(0.0, 1.0)


@torch.no_grad()
def compute_acc_on_subset(
    concept_prob: torch.Tensor,
    concept_gt: torch.Tensor,
    subset_mask: torch.Tensor,
):
    if subset_mask.sum() == 0:
        return 0.0
    concept_pred_binary = (concept_prob >= 0.5).float()
    concept_gt_binary = (concept_gt >= 0.5).float()
    return float(
        (concept_pred_binary[subset_mask] == concept_gt_binary[subset_mask]).float().mean().item()
    )


def print_key_metrics(summary: dict, experiment: str = "concept_intervention"):
    print("\n" + "=" * 100)
    print(f"[{experiment}] Key Metrics")
    print("=" * 100)

    groups = [
        ("Raw / baseline", [
            "y_raw_h1_acc",
            "y_raw_refined_h1_acc",
            "y_raw_refined_h2_acc",
            "c_raw_f1",
            "c_raw_refined_f1",
        ]),
        ("After concept intervention", [
            "y_raw_intervene_on_c_h1_acc",
            "y_raw_intervene_on_c_refined_h1_acc",
            "y_raw_intervene_on_c_refined_h2_acc",
            "c_raw_intervene_on_c_f1",
            "c_raw_intervene_on_c_refined_f1",
        ]),
        ("Coverage", [
            "raw_prediction_wrong_ratio",
            "candidate_intervention_ratio",
            "selected_intervention_ratio",
        ]),
    ]

    for title, keys in groups:
        print("-" * 100)
        print(f"[{title}]")
        print("-" * 100)
        for key in keys:
            if key in summary:
                value = summary[key]
                if isinstance(value, float):
                    print(f"{key:75s}: {value:.6f}")
                else:
                    print(f"{key:75s}: {value}")

    print("=" * 100 + "\n")


def main():
    common_args, remaining = parse_eval_args_common("Concept intervention and uncertainty locking evaluation")
    use_default_save_path_with_exp_name(common_args)

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--intervention-ratio",
        type=float,
        default=0.0,
        help="Ratio of candidate concept positions to replace with concept GT.",
    )
    parser.add_argument(
        "--wrong-only-intervention",
        action="store_true",
        help="If set, intervention candidates are only raw-wrong concept positions. Otherwise all concept positions are candidates.",
    )
    parser.add_argument(
        "--locked-uncertainty-value",
        type=float,
        default=0.0,
        help="Uncertainty value assigned to selected intervention positions in the locked condition.",
    )
    parser.add_argument(
        "--sweep-ratios",
        type=str,
        default=None,
        help="Comma-separated intervention ratios for producing a sweep TSV.",
    )
    exp_args, config_remaining = parser.parse_known_args(remaining)
    set_eval_seed(common_args.seed)
    if exp_args.sweep_ratios is not None:
        run_ratio_sweep(common_args, exp_args)
        return

    configs = build_configs_from_remaining_argv(config_remaining)
    model, datamodule, device = build_model_and_datamodule(
        configs, common_args.ckpt, common_args.split
    )
    loader = get_eval_dataloader(datamodule, common_args.split)

    all_y = []
    all_c_gt = []

    all_p_raw = []
    all_p_baseline_refined = []
    all_p_intervened = []
    all_p_intervened_refined = []
    all_p_intervened_locked_refined = []

    all_raw_prediction_wrong_mask = []
    all_candidate_intervention_mask = []
    all_selected_intervention_mask = []

    for batch_idx, batch in enumerate(loader):
        if common_args.num_batches > 0 and batch_idx >= common_args.num_batches:
            break

        x, y, c_gt = batch
        x = x.to(device)
        y = y.to(device)
        c_gt = c_gt.to(device).float()

        # raw outputs
        _, _, p_raw, u_raw = extract_raw_concepts(model, x)

        # baseline refined
        p_baseline_refined, _ = refine_concepts_from_prob(model, p_raw, u_raw)

        # Track raw-wrong positions only as a diagnostic; selection ignores this mask.
        p_raw_binary = (p_raw >= 0.5).float()
        c_gt_binary = (c_gt >= 0.5).float()
        raw_prediction_wrong_mask = (p_raw_binary != c_gt_binary)

        if exp_args.wrong_only_intervention:
            candidate_intervention_mask = raw_prediction_wrong_mask
        else:
            candidate_intervention_mask = torch.ones_like(p_raw, dtype=torch.bool)

        # Randomly intervene on a subset of candidate concept positions.
        p_intervened, selected_intervention_mask = (
            oracle_intervene_concept_positions(
                raw_concept_prob=p_raw,
                concept_gt=c_gt,
                candidate_mask=candidate_intervention_mask,
                intervention_ratio=exp_args.intervention_ratio,
            )
        )

        # refine after concept intervention, original uncertainty
        p_intervened_refined, _ = refine_concepts_from_prob(model, p_intervened, u_raw)

        # refine after concept intervention + lock intervened positions
        u_locked = lock_uncertainty_on_selected_positions(
            raw_uncertainty=u_raw,
            selected_mask=selected_intervention_mask,
            locked_uncertainty_value=exp_args.locked_uncertainty_value,
        )
        p_intervened_locked_refined, _ = refine_concepts_from_prob(
            model, p_intervened, u_locked
        )

        # collect
        all_y.append(y.detach().cpu())
        all_c_gt.append(c_gt.detach().cpu())

        all_p_raw.append(p_raw.detach().cpu())
        all_p_baseline_refined.append(p_baseline_refined.detach().cpu())
        all_p_intervened.append(p_intervened.detach().cpu())
        all_p_intervened_refined.append(p_intervened_refined.detach().cpu())
        all_p_intervened_locked_refined.append(
            p_intervened_locked_refined.detach().cpu()
        )

        all_raw_prediction_wrong_mask.append(raw_prediction_wrong_mask.detach().cpu())
        all_candidate_intervention_mask.append(candidate_intervention_mask.detach().cpu())
        all_selected_intervention_mask.append(selected_intervention_mask.detach().cpu())

    y_all = concat_tensor_list(all_y)
    c_gt_all = concat_tensor_list(all_c_gt)

    p_raw_all = concat_tensor_list(all_p_raw)
    p_baseline_refined_all = concat_tensor_list(all_p_baseline_refined)
    p_intervened_all = concat_tensor_list(all_p_intervened)
    p_intervened_refined_all = concat_tensor_list(all_p_intervened_refined)
    p_intervened_locked_refined_all = concat_tensor_list(all_p_intervened_locked_refined)

    raw_prediction_wrong_mask_all = concat_tensor_list(all_raw_prediction_wrong_mask).bool()
    candidate_intervention_mask_all = concat_tensor_list(all_candidate_intervention_mask).bool()
    selected_intervention_mask_all = concat_tensor_list(all_selected_intervention_mask).bool()

    summary = {}
    add_state_metrics(
        summary,
        model,
        {
            "c_raw": p_raw_all,
            "c_raw_refined": p_baseline_refined_all,
            "c_raw_intervene_on_c": p_intervened_all,
            "c_raw_intervene_on_c_refined_keep_u": p_intervened_refined_all,
            "c_raw_intervene_on_c_refined": p_intervened_locked_refined_all,
        },
        y_all,
        c_gt_all,
    )

    summary.update({
        "raw_prediction_wrong_ratio": float(raw_prediction_wrong_mask_all.float().mean().item()),
        "candidate_intervention_ratio": float(candidate_intervention_mask_all.float().mean().item()),
        "selected_intervention_ratio": float(selected_intervention_mask_all.float().mean().item()),
    })

    # Local effects on the randomly intervened positions.
    acc_direct_on_selected = compute_acc_on_subset(
        p_intervened_all,
        c_gt_all,
        selected_intervention_mask_all,
    )
    acc_intervened_refined_on_selected = compute_acc_on_subset(
        p_intervened_refined_all,
        c_gt_all,
        selected_intervention_mask_all,
    )
    acc_locked_refined_on_selected = compute_acc_on_subset(
        p_intervened_locked_refined_all,
        c_gt_all,
        selected_intervention_mask_all,
    )

    summary[
        "selected_intervention_positions_direct_to_refined_keep_u_acc_drop"
    ] = float(acc_direct_on_selected - acc_intervened_refined_on_selected)

    summary[
        "selected_intervention_positions_refined_keep_u_to_locked_acc_gain"
    ] = float(acc_locked_refined_on_selected - acc_intervened_refined_on_selected)

    summary.update({
        "gain_y_raw_intervene_on_c_h1_minus_y_raw_h1_acc": (
            summary["y_raw_intervene_on_c_h1_acc"] - summary["y_raw_h1_acc"]
        ),
        "gain_y_raw_intervene_on_c_h1_minus_y_raw_h1_f1": (
            summary["y_raw_intervene_on_c_h1_f1"] - summary["y_raw_h1_f1"]
        ),
        "gain_y_raw_intervene_on_c_refined_h1_minus_y_raw_h1_acc": (
            summary["y_raw_intervene_on_c_refined_h1_acc"] - summary["y_raw_h1_acc"]
        ),
        "gain_y_raw_intervene_on_c_refined_h1_minus_y_raw_h1_f1": (
            summary["y_raw_intervene_on_c_refined_h1_f1"] - summary["y_raw_h1_f1"]
        ),
        "gain_y_raw_intervene_on_c_refined_h2_minus_y_raw_refined_h2_acc": (
            summary["y_raw_intervene_on_c_refined_h2_acc"] - summary["y_raw_refined_h2_acc"]
        ),
        "gain_y_raw_intervene_on_c_refined_h2_minus_y_raw_refined_h2_f1": (
            summary["y_raw_intervene_on_c_refined_h2_f1"] - summary["y_raw_refined_h2_f1"]
        ),
    })

    result = {
        "experiment": "concept_and_uncertainty_intervention",
        "config": {
            "common": vars(common_args),
            "exp": vars(exp_args),
        },
        "naming": {
            "c_raw": "raw concept probabilities from x -> c_raw",
            "c_raw_refined": "relation network output from g(c_raw, u_raw)",
            "c_raw_intervene_on_c": "selected concept positions replaced by concept GT",
            "c_raw_intervene_on_c_refined_keep_u": "g(c_raw_intervene_on_c, u_raw), diagnostic only",
            "c_raw_intervene_on_c_refined": "g(c_raw_intervene_on_c, u_locked), where selected intervention positions have uncertainty locked",
            "y_*_h1": "task prediction from the corresponding concept state through task_head_raw",
        },
        "summary": summary,
        "notes": {
            "protocol": (
                "A random subset of candidate concept positions is replaced with concept GT. "
                "If wrong_only_intervention is true, candidates are only raw-wrong concept positions; "
                "otherwise all concept positions are candidates. "
                "We compare raw, baseline refinement, intervened direct prediction through h1, "
                "intervened then refined with original uncertainty, and intervened then refined "
                "after locking selected-position uncertainty."
            ),
            "caveat": (
                "This is an oracle diagnostic experiment because concept ground truth is used "
                "to replace the selected concept positions."
            ),
        },
    }

    print_key_metrics(summary, experiment="concept_and_uncertainty_intervention")
    print_table_metrics(summary)
    save_table_tsv(summary, get_ordered_table_keys(), common_args.save_path)
    save_json(result, common_args.save_path)


if __name__ == "__main__":
    main()
