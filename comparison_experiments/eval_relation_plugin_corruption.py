import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
for path in [PROJECT_ROOT, CURRENT_DIR]:
    if path not in sys.path:
        sys.path.insert(0, path)

from configs import get_configs
from data import get_datamodules
from metrics import compute_concept_metric, compute_task_metric
from models.crf import ReCBM
from comparison_experiments.common import output_root, relation_plugin_output_dir, resolve_device, save_json, set_seed, run_quiet_subprocess
from comparison_experiments.models.cbm import StandardCBM
from comparison_experiments.models.cem import ConceptEmbeddingModel
from comparison_experiments.models.ecbm import OfficialECBM
from comparison_experiments.models.probcbm import ProbCBM
from comparison_experiments.models.scbm import SCBM


def parse_args():
    p = argparse.ArgumentParser(
        "Evaluate a frozen ReCBM relation network as a plug-and-play repair module for trained baselines."
    )
    p.add_argument("--method", default=None, choices=["cbm", "jcbm", "indcbm", "cem", "ecbm", "probcbm", "scbm"])
    p.add_argument("--methods", type=str, default=None, help="Comma-separated methods to run sequentially, e.g. cbm,jcbm,indcbm,cem,probcbm,ecbm.")
    p.add_argument("--baseline-ckpt", default=None)
    p.add_argument(
        "--baseline-exp-name",
        default=None,
        help="Experiment-name folder under comparison_experiments/outputs used to resolve default baseline checkpoints. "
             "Defaults to cfgs.exp_name when omitted.",
    )
    p.add_argument("--relation-ckpt", required=True)
    p.add_argument("--split", default="test", choices=["test", "val", "validation"])
    p.add_argument("--corruption", default="hard_flip", choices=["hard_flip", "invert_flip", "missing"])
    p.add_argument("--corruption-ratio", type=float, default=0.3)
    p.add_argument("--sweep-ratios", type=str, default=None)
    p.add_argument("--missing-value", type=float, default=0.5)
    p.add_argument("--uncertainty-target", type=float, default=0.95)
    p.add_argument(
        "--base-uncertainty-mode",
        default="baseline",
        choices=["entropy", "zero", "baseline"],
        help="Relation-net uncertainty before corrupted entries are marked high. "
        "'baseline' uses model-provided uncertainty when available, otherwise entropy.",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--num-batches", type=int, default=-1)
    p.add_argument("--save-path", type=str, default=None)
    p.add_argument(
        "--ecbm-task-path",
        default="concept_only",
        choices=["concept_only", "gradient_inference"],
        help="For fair concept-intervention comparisons, use 'concept_only' so y is computed only from the supplied concept prediction. "
        "Use 'gradient_inference' only to reproduce official ECBM-style joint inference.",
    )
    # Official ECBM GradientInference defaults.
    p.add_argument("--ecbm-inference-lr-c", type=float, default=0.1)
    p.add_argument("--ecbm-inference-lr-y", type=float, default=0.1)
    p.add_argument("--ecbm-inference-lambda-xy", type=float, default=1.0)
    p.add_argument("--ecbm-inference-lambda-xc", type=float, default=1.0)
    p.add_argument("--ecbm-inference-lambda-cy", type=float, default=0.01)
    p.add_argument("--ecbm-inference-patience", type=int, default=10)
    p.add_argument("--ecbm-inference-delta", type=float, default=1.0)
    args, _ = p.parse_known_args()
    if args.methods is None and args.method is None:
        p.error("one of --method or --methods is required")
    return args


def mode_name(corruption: str):
    return "corrupted" if corruption in {"hard_flip", "invert_flip"} else "missing"


def ordered_table_keys(corruption: str):
    mode = mode_name(corruption)
    return [
        "y_raw_h1_acc",
        f"y_raw_{mode}_h1_acc",
        f"y_raw_{mode}_refined_h1_acc",
        "c_raw_acc",
        f"c_raw_{mode}_acc",
        f"c_raw_{mode}_refined_acc",
        "c_raw_refined_acc",
        "c_raw_f1",
        f"c_raw_{mode}_f1",
        f"c_raw_{mode}_refined_f1",
        "c_raw_refined_f1",
        f"masked_c_raw_{mode}_to_c_raw_{mode}_refined_wrong_to_correct_count_per_sample",
        f"masked_c_raw_{mode}_to_c_raw_{mode}_refined_correct_to_wrong_count_per_sample",
        f"masked_c_raw_{mode}_acc",
        f"masked_c_raw_{mode}_l1_gt",
        f"masked_c_raw_{mode}_refined_acc",
        f"masked_c_raw_{mode}_refined_l1_gt",
    ]


def ratio_tag(ratio):
    return str(ratio).replace(".", "p").replace("-", "m")


def strip_arg(argv, name, has_value=True):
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




def default_baseline_ckpt(cfgs, method, baseline_exp_name=None):
    exp_name = baseline_exp_name or cfgs.exp_name
    return os.path.join(output_root(exp_name, method), "checkpoints", "last.pt")


def run_methods(args, cfgs):
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    if not methods:
        raise ValueError("--methods was provided but no valid methods were parsed.")
    valid_methods = {"cbm", "jcbm", "indcbm", "cem", "ecbm", "probcbm", "scbm"}
    invalid = [method for method in methods if method not in valid_methods]
    if invalid:
        raise ValueError(f"Unknown methods in --methods: {invalid}")
    child_argv = sys.argv[1:]
    for name in ["--methods", "--method", "--baseline-ckpt", "--save-path"]:
        child_argv = strip_arg(child_argv, name, has_value=True)
    for method in methods:
        cmd = [
            sys.executable,
            __file__,
            *child_argv,
            "--method", method,
            "--baseline-ckpt", default_baseline_ckpt(cfgs, method, args.baseline_exp_name),
        ]
        print("\n" + "=" * 100)
        print(f"[methods] running method={method}")
        print("=" * 100)
        subprocess.run(cmd, check=True)


def default_save_path(cfgs, args):
    output_exp_name = args.baseline_exp_name or cfgs.exp_name
    root = output_root(output_exp_name, args.method)
    return os.path.join(relation_plugin_output_dir(root, args.corruption), f"relation_plugin_{args.corruption}.json")


def ensure_parent_dir(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def save_table_tsv(summary, save_path, corruption):
    table_path = os.path.splitext(save_path)[0] + "_table.tsv"
    ensure_parent_dir(table_path)
    keys = ordered_table_keys(corruption)
    with open(table_path, "w", encoding="utf-8") as f:
        f.write("\t".join(keys) + "\n")
        f.write("\t".join(f"{float(summary[k]):.6f}" for k in keys) + "\n")
    print(f"[saved] {table_path}")


def concise_json_summary(summary, corruption):
    mode = mode_name(corruption)
    actual_ratio_key = f"raw_{'flip' if mode == 'corrupted' else 'missing'}_ratio_actual"
    return {
        "actual_corruption_ratio": summary[actual_ratio_key],
        "baseline": {
            "concept_acc": summary["c_raw_acc"],
            "concept_f1": summary["c_raw_f1"],
            "y_acc": summary["y_raw_h1_acc"],
            "y_f1": summary["y_raw_h1_f1"],
        },
        "plugin_relation": {
            "concept_acc": summary[f"c_raw_{mode}_refined_acc"],
            "concept_f1": summary[f"c_raw_{mode}_refined_f1"],
            "y_acc": summary[f"y_raw_{mode}_refined_h1_acc"],
            "y_f1": summary[f"y_raw_{mode}_refined_h1_f1"],
        },
    }


def run_ratio_sweep(args, cfgs):
    sweep_start = time.perf_counter()
    ratios = [float(x.strip()) for x in args.sweep_ratios.split(",") if x.strip()]
    if not ratios:
        raise ValueError("--sweep-ratios was provided but no valid ratios were parsed.")

    base_save_path = args.save_path or default_save_path(cfgs, args)
    base_root, base_ext = os.path.splitext(base_save_path)
    if not base_ext:
        base_ext = ".json"

    child_argv = sys.argv[1:]
    for name in ["--sweep-ratios", "--corruption-ratio", "--save-path"]:
        child_argv = strip_arg(child_argv, name, has_value=True)

    rows = []
    ratio_results = []
    header = None
    ratios_dir = f"{base_root}_ratios"
    os.makedirs(ratios_dir, exist_ok=True)
    for name in os.listdir(ratios_dir):
        if name.startswith("ratio_") and (name.endswith(".json") or name.endswith("_table.tsv")):
            os.remove(os.path.join(ratios_dir, name))

    with tempfile.TemporaryDirectory(prefix="relation_plugin_ratio_sweep_") as tmp_dir:
        for ratio in ratios:
            ratio_filename = f"ratio_{ratio_tag(ratio)}{base_ext}"
            ratio_path = os.path.join(tmp_dir, ratio_filename)
            cmd = [
                sys.executable,
                __file__,
                *child_argv,
                "--corruption-ratio", str(ratio),
                "--save-path", ratio_path,
            ]
            # print("\n" + "=" * 100)
            print(f"[sweep] running corruption_ratio={ratio}")
            # print("=" * 100)
            run_quiet_subprocess(cmd)
            table_path = os.path.splitext(ratio_path)[0] + "_table.tsv"
            with open(table_path, "r", encoding="utf-8") as f:
                lines = [line.rstrip("\n") for line in f.readlines()]
            if len(lines) < 2:
                raise RuntimeError(f"Invalid table file: {table_path}")
            if header is None:
                header = lines[0].split("\t")
            rows.append([str(ratio)] + lines[1].split("\t"))
            with open(ratio_path, "r", encoding="utf-8") as f:
                ratio_result = json.load(f)
            ratio_results.append({
                "ratio": ratio,
                "runtime_seconds": ratio_result["runtime_seconds"],
                "summary": ratio_result["summary"],
            })
            if abs(ratio) < 1e-12:
                shutil.copyfile(ratio_path, os.path.join(ratios_dir, ratio_filename))

    # Clean baselines do not depend on the corruption ratio. SCBM/other stochastic
    # heads can otherwise show tiny subprocess-to-subprocess drift across a sweep.
    invariant_columns = {
        "y_raw_h1_acc",
        "y_raw_h1_f1",
        "c_raw_acc",
        "c_raw_f1",
        "c_raw_refined_acc",
        "c_raw_refined_f1",
    }
    if rows and header:
        baseline = rows[0]
        for col_idx, col_name in enumerate(["ratio", *header]):
            if col_name in invariant_columns:
                for row in rows[1:]:
                    row[col_idx] = baseline[col_idx]
    if ratio_results:
        baseline_summary = ratio_results[0]["summary"]
        for ratio_result in ratio_results[1:]:
            for col_name in invariant_columns:
                if col_name in baseline_summary and col_name in ratio_result["summary"]:
                    ratio_result["summary"][col_name] = baseline_summary[col_name]


    sweep_path = f"{base_root}_sweep_table.tsv"
    ensure_parent_dir(sweep_path)
    with open(sweep_path, "w", encoding="utf-8") as f:
        f.write("\t".join(["ratio"] + header) + "\n")
        for row in rows:
            f.write("\t".join(row) + "\n")
    sweep_json_path = f"{base_root}_sweep.json"
    save_json({
        "experiment": "relation_plugin_corruption_sweep",
        "method": args.method,
        "corruption": args.corruption,
        "split": args.split,
        "runtime_seconds": time.perf_counter() - sweep_start,
        "ratios": ratio_results,
    }, sweep_json_path)
    print(f"[saved] {sweep_path}")


def build_baseline(method: str, cfgs, ckpt: Dict):
    protocol = dict(ckpt.get("protocol") or {})
    if method in {"cbm", "jcbm", "indcbm"}:
        model = StandardCBM(
            cfgs,
            hidden_dim=protocol.get("hidden_dim"),
            use_relu=bool(protocol.get("use_relu", False)),
            use_sigmoid=bool(protocol.get("use_sigmoid", method == "jcbm")),
        )
    elif method == "cem":
        model = ConceptEmbeddingModel(cfgs)
    elif method == "ecbm":
        state = ckpt["state_dict"]
        hid_size = int(state["energy_model.y_embedding"].shape[1])
        model = OfficialECBM(cfgs, hid_size=hid_size)
    elif method == "probcbm":
        model = ProbCBM(
            cfgs,
            hidden_dim=int(protocol.get("hidden_dim", 16)),
            class_hidden_dim=int(protocol.get("class_hidden_dim", 128)),
            n_samples_train=int(protocol.get("n_samples_train", 50)),
            n_samples_inference=int(protocol.get("n_samples_inference", 50)),
            intervention_prob=float(protocol.get("intervention_prob", 0.5)),
            vib_beta=float(protocol.get("vib_beta", 5e-5)),
        )
    elif method == "scbm":
        model = SCBM(
            cfgs,
            cov_type=protocol.get("cov_type", "amortized"),
            num_monte_carlo=int(protocol.get("num_monte_carlo", 50)),
            concept_learning=protocol.get("concept_learning", "hard"),
            straight_through=bool(protocol.get("straight_through", True)),
            head_hidden_dim=protocol.get("head_hidden_dim"),
            reg_precision=protocol.get("reg_precision"),
            reg_weight=float(protocol.get("reg_weight", 1.0)),
            total_epochs=int(protocol.get("total_epochs", 300)),
        )
    else:
        raise ValueError(method)
    model.load_state_dict(ckpt["state_dict"])
    return model


def load_relation_model(cfgs, relation_ckpt_path: str):
    model = ReCBM(cfgs)
    ckpt = torch.load(relation_ckpt_path, map_location="cpu")
    state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[relation load] missing={len(missing)}, unexpected={len(unexpected)}")
    return model


def get_loader(cfgs, split: str):
    dm = get_datamodules(cfgs)
    if split in {"val", "validation"}:
        dm.setup("fit")
        return dm.val_dataloader()
    try:
        dm.setup("test")
        return dm.test_dataloader()
    except Exception:
        dm.setup("fit")
        return dm.val_dataloader()


def ecbm_forward_from_x(model: OfficialECBM, x, c_true):
    _, _, xc_energy = model(x, c_true, is_train=True, use_cy=False)
    c_prob = torch.softmax(-xc_energy, dim=2)[..., 1]
    c_binary = (c_prob >= 0.5).float()
    y_logits = -model.energy_model.cy_energy_from_concepts(c_binary)
    return {"c_prob": c_prob, "y_logits": y_logits, "uncertainty": None}


def forward_baseline(model, method: str, x, c_true):
    if method == "ecbm":
        return ecbm_forward_from_x(model, x, c_true)
    return model(x)


class GradientEarlyStopping:
    def __init__(self, patience=10, delta=1.0):
        self.patience = int(patience)
        self.delta = float(delta)
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def step(self, xy_energy_mean):
        score = -float(xy_energy_mean.detach().cpu())
        if self.best_score is None:
            self.best_score = score
        elif score <= self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0


def ecbm_concept_only_logits_from_prob(model, c_prob):
    c_binary = (c_prob >= 0.5).float()
    return -model.energy_model.cy_energy_from_concepts(c_binary)


def ecbm_gradient_logits_from_prob(model, c_prob, x, c_true, args):
    # Official GradientInference optimizes batch-shaped y_prob and c_prob logits.
    # Here the supplied concept state initializes c_prob, so corrupted/refined
    # states can still affect the downstream ECBM inference.
    with torch.enable_grad():
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        p = c_prob.detach().clamp(1e-6, 1.0 - 1e-6)
        c_init = torch.stack([torch.log1p(-p), torch.log(p)], dim=-1)
        model.energy_model.y_prob = torch.nn.Parameter(
            torch.zeros(x.shape[0], model.energy_model.num_classes, 1, device=x.device)
        )
        model.energy_model.c_prob = torch.nn.Parameter(c_init.clone())
        optimizer = torch.optim.Adam([
            {"params": [model.energy_model.c_prob], "lr": args.ecbm_inference_lr_c},
            {"params": [model.energy_model.y_prob], "lr": args.ecbm_inference_lr_y},
        ])
        stopper = GradientEarlyStopping(args.ecbm_inference_patience, args.ecbm_inference_delta)
        while not stopper.early_stop:
            optimizer.zero_grad()
            out_xy, out_cy, out_c, _ = model(x, c_true, is_train=False, use_cy=True)
            cpt_loss = out_c.new_zeros([])
            for i in range(out_c.shape[1]):
                cpt_loss = cpt_loss + out_c[:, i, :].mean()
            loss = (
                args.ecbm_inference_lambda_xy * out_xy.mean()
                + args.ecbm_inference_lambda_xc * cpt_loss
                + args.ecbm_inference_lambda_cy * out_cy.mean()
            )
            stopper.step(out_xy.mean())
            loss.backward()
            optimizer.step()
        _, _, _, (y_prob, _) = model(x, c_true, is_train=False, use_cy=False)
        return y_prob.squeeze(-1).clamp_min(1e-8).log().detach()


def probcbm_logits_from_prob(model, c_prob, out, replace_mask=None):
    native = out["pred_embeddings"].permute(0, 2, 1, 3)
    if replace_mask is None or not replace_mask.any():
        return out["y_logits"]
    proto = F.normalize(model.concept_vectors, p=2, dim=-1)
    mixed = (
        proto[0].unsqueeze(0) * (1.0 - c_prob).unsqueeze(-1)
        + proto[1].unsqueeze(0) * c_prob.unsqueeze(-1)
    )
    replacement = mixed.unsqueeze(1)
    mask = replace_mask.unsqueeze(1).unsqueeze(-1)
    embeddings = torch.where(mask, replacement, native)
    _, class_prob = model._class_prob_from_embeddings(embeddings)
    return class_prob.log()


def scbm_logits_from_prob(model, c_prob, out, replace_mask=None):
    if out is None or "c_mcmc_prob" not in out:
        return model.task_logits_from_concepts(c_prob)

    native_c_prob = out["c_prob"]
    no_replacements = replace_mask is None or not replace_mask.any()
    if no_replacements and torch.allclose(c_prob, native_c_prob, atol=1e-6, rtol=1e-5):
        return out["y_logits"]

    native_mcmc_prob = out["c_mcmc_prob"]
    native_mcmc_logits = out["c_mcmc_logits"]
    if replace_mask is not None and replace_mask.any():
        mcmc_prob = native_mcmc_prob.clone()
        mcmc_logits = native_mcmc_logits.clone()
        replacement = c_prob.unsqueeze(-1).expand_as(mcmc_prob).clamp(1e-6, 1.0 - 1e-6)
        mask = replace_mask.unsqueeze(-1).expand_as(mcmc_prob)
        mcmc_prob = torch.where(mask, replacement, mcmc_prob)
        mcmc_logits = torch.where(mask, torch.logit(replacement), mcmc_logits)
    else:
        mcmc_prob = c_prob.unsqueeze(-1).expand_as(native_mcmc_prob).clamp(1e-6, 1.0 - 1e-6)
        mcmc_logits = torch.logit(mcmc_prob)
    return model.intervene(mcmc_prob, mcmc_logits)


def task_logits_from_prob(model, method: str, c_prob, x=None, c_true=None, out=None, replace_mask=None, args=None):
    if method in {"cbm", "jcbm", "indcbm", "cem"}:
        return model.task_logits_from_concepts(c_prob, x=x, out=out)
    if method == "scbm":
        return scbm_logits_from_prob(model, c_prob, out, replace_mask=replace_mask)
    if method == "ecbm":
        if getattr(args, "ecbm_task_path", "concept_only") == "gradient_inference":
            return ecbm_gradient_logits_from_prob(model, c_prob, x, c_true, args)
        return ecbm_concept_only_logits_from_prob(model, c_prob)
    if method == "probcbm":
        return probcbm_logits_from_prob(model, c_prob, out, replace_mask=replace_mask)
    raise ValueError(method)


def entropy_uncertainty(c_prob):
    p = c_prob.clamp(1e-6, 1.0 - 1e-6)
    log2 = torch.log(torch.tensor(2.0, device=p.device))
    return (-(p * p.log() + (1.0 - p) * (1.0 - p).log()) / log2).clamp(0.0, 1.0)


def base_uncertainty(out, c_prob, mode: str):
    if mode == "zero":
        return torch.zeros_like(c_prob)
    if mode == "baseline" and out.get("uncertainty") is not None:
        return out["uncertainty"].clamp(0.0, 1.0)
    return entropy_uncertainty(c_prob)


def corrupt(c_prob, corruption: str, ratio: float, missing_value: float):
    mask = torch.rand_like(c_prob) < ratio
    corrupted = c_prob.clone()
    if corruption == "hard_flip":
        selected = corrupted[mask]
        corrupted[mask] = torch.where(
            selected >= 0.5, torch.zeros_like(selected), torch.ones_like(selected)
        )
    elif corruption == "invert_flip":
        corrupted[mask] = 1.0 - corrupted[mask]
    elif corruption == "missing":
        corrupted[mask] = float(missing_value)
    else:
        raise ValueError(corruption)
    return corrupted.clamp(1e-6, 1.0 - 1e-6), mask


def refine(relation_model, c_prob, uncertainty):
    return relation_model.concept_relation_net(c_prob, uncertainty)["p_refined"]


def relation_matrices(relation_model):
    with torch.no_grad():
        A_co, A_imp, A_exc = relation_model.concept_relation_net.get_A()
    return A_co.detach().cpu(), A_imp.detach().cpu(), A_exc.detach().cpu()


def relation_violation_metrics(c_prob, A_co, A_imp, A_exc, threshold=0.5):
    p = c_prob.detach().cpu()
    imp_mask = (A_imp > threshold).float()
    co_mask = (A_co > threshold).float()
    exc_mask = (A_exc > threshold).float()

    v_imp = F.relu(p.unsqueeze(2) - p.unsqueeze(1))
    v_co = (p.unsqueeze(2) - p.unsqueeze(1)).abs()
    v_exc = F.relu(p.unsqueeze(2) + p.unsqueeze(1) - 1.0)

    batch_size = p.shape[0]
    return {
        "imp_violation": float(((v_imp * imp_mask.unsqueeze(0)).sum() / (imp_mask.sum() * batch_size + 1e-8)).item()),
        "co_violation": float(((v_co * co_mask.unsqueeze(0)).sum() / (co_mask.sum() * batch_size + 1e-8)).item()),
        "exc_violation": float(((v_exc * exc_mask.unsqueeze(0)).sum() / (exc_mask.sum() * batch_size + 1e-8)).item()),
    }


def add_relation_violation_metrics(summary, c_state, c_prob, A_co, A_imp, A_exc, threshold=0.5):
    for metric_name, value in relation_violation_metrics(c_prob, A_co, A_imp, A_exc, threshold).items():
        summary[f"{c_state}_{metric_name}"] = value


def add_relation_violation_gains(summary, before_state, after_state):
    for relation_name in ["imp", "co", "exc"]:
        before_key = f"{before_state}_{relation_name}_violation"
        after_key = f"{after_state}_{relation_name}_violation"
        summary[f"{before_state}_to_{after_state}_{relation_name}_violation_gain"] = (
            summary[before_key] - summary[after_key]
        )


def concept_metrics(c_prob, c_true) -> Tuple[float, float]:
    acc, f1 = compute_concept_metric(c_prob, c_true)
    return float(acc), float(f1)


def task_metrics(logits, y_true) -> Tuple[float, float]:
    acc, f1 = compute_task_metric(torch.softmax(logits, dim=1), y_true)
    return float(acc), float(f1)


def append_metrics(summary: Dict[str, float], prefix: str, c_prob, y_logits, c_true, y_true):
    c_acc, c_f1 = concept_metrics(c_prob, c_true)
    y_acc, y_f1 = task_metrics(y_logits, y_true)
    summary[f"{prefix}_c_acc"] = c_acc
    summary[f"{prefix}_c_f1"] = c_f1
    summary[f"{prefix}_y_acc"] = y_acc
    summary[f"{prefix}_y_f1"] = y_f1


def masked_acc(c_prob, c_true, mask):
    if mask.sum() == 0:
        return 0.0
    return float((((c_prob >= 0.5) == (c_true >= 0.5))[mask]).float().mean().item())


def masked_l1(c_prob, c_true, mask):
    if mask.sum() == 0:
        return 0.0
    return float((c_prob[mask] - c_true[mask]).abs().mean().item())


def add_masked_metrics(summary, mode, before, after, c_true, mask):
    target = c_true >= 0.5
    pred_before = before >= 0.5
    pred_after = after >= 0.5
    before_correct = pred_before == target
    after_correct = pred_after == target
    wrong_before = mask & (~before_correct)
    correct_before = mask & before_correct
    wrong_to_correct = wrong_before & after_correct
    correct_to_wrong = correct_before & (~after_correct)
    prefix = f"masked_c_raw_{mode}"
    transition = f"{prefix}_to_c_raw_{mode}_refined"
    wrong_to_correct_count = float(wrong_to_correct.float().sum().item())
    correct_to_wrong_count = float(correct_to_wrong.float().sum().item())
    sample_count = float(before.shape[0])
    summary[f"{transition}_wrong_to_correct_count"] = wrong_to_correct_count
    summary[f"{transition}_correct_to_wrong_count"] = correct_to_wrong_count
    summary[f"{transition}_wrong_to_correct_count_per_sample"] = (
        wrong_to_correct_count / sample_count if sample_count > 0 else 0.0
    )
    summary[f"{transition}_correct_to_wrong_count_per_sample"] = (
        correct_to_wrong_count / sample_count if sample_count > 0 else 0.0
    )
    summary[f"{transition}_wrong_to_correct_rate"] = (
        float(wrong_to_correct_count / wrong_before.float().sum().item())
        if wrong_before.any() else 0.0
    )
    summary[f"{transition}_correct_to_wrong_rate"] = (
        float(correct_to_wrong_count / correct_before.float().sum().item())
        if correct_before.any() else 0.0
    )
    summary[f"{prefix}_acc"] = masked_acc(before, c_true, mask)
    summary[f"{prefix}_l1_gt"] = masked_l1(before, c_true, mask)
    summary[f"{prefix}_refined_acc"] = masked_acc(after, c_true, mask)
    summary[f"{prefix}_refined_l1_gt"] = masked_l1(after, c_true, mask)


def main():
    run_start = time.perf_counter()
    args = parse_args()
    cfgs = get_configs()
    if args.methods is not None:
        run_methods(args, cfgs)
        return
    set_seed(args.seed)
    if args.sweep_ratios is not None:
        run_ratio_sweep(args, cfgs)
        return
    device = resolve_device(args.device, cfgs.device)

    baseline_path = args.baseline_ckpt or default_baseline_ckpt(cfgs, args.method, args.baseline_exp_name)
    baseline_ckpt = torch.load(baseline_path, map_location="cpu")
    baseline = build_baseline(args.method, cfgs, baseline_ckpt).eval().to(device)
    relation_model = load_relation_model(cfgs, args.relation_ckpt).eval().to(device)
    loader = get_loader(cfgs, args.split)

    keys = [
        "y", "c", "clean", "clean_refined", mode_name(args.corruption),
        f"{mode_name(args.corruption)}_refined", "mask", "y_clean", "y_clean_refined",
        f"y_{mode_name(args.corruption)}", f"y_{mode_name(args.corruption)}_refined",
    ]
    buffers = {k: [] for k in keys}
    for batch_idx, batch in enumerate(loader):
        if args.num_batches > 0 and batch_idx >= args.num_batches:
            break
        x, y, c = batch[:3]
        x, y, c = x.to(device), y.to(device), c.float().to(device)
        with torch.no_grad():
            out = forward_baseline(baseline, args.method, x, c)
            clean = out["c_prob"]
            damaged, mask = corrupt(clean, args.corruption, args.corruption_ratio, args.missing_value)
            clean_uncertainty = base_uncertainty(out, clean, args.base_uncertainty_mode)
            clean_refined = refine(relation_model, clean, clean_uncertainty)
            damaged_uncertainty = clean_uncertainty.clone()
            damaged_uncertainty[mask] = float(args.uncertainty_target)
            damaged_refined = refine(relation_model, damaged, damaged_uncertainty)

        clean_replace_mask = None
        damaged_replace_mask = mask if args.method in {"probcbm", "scbm"} else None
        damaged_refined_replace_mask = mask if args.method == "probcbm" else None
        y_clean = task_logits_from_prob(baseline, args.method, clean, x=x, c_true=c, out=out, replace_mask=clean_replace_mask, args=args)
        y_clean_refined = task_logits_from_prob(baseline, args.method, clean_refined, x=x, c_true=c, out=out, replace_mask=clean_replace_mask, args=args)
        y_damaged = task_logits_from_prob(baseline, args.method, damaged, x=x, c_true=c, out=out, replace_mask=damaged_replace_mask, args=args)
        y_damaged_refined = task_logits_from_prob(baseline, args.method, damaged_refined, x=x, c_true=c, out=out, replace_mask=damaged_refined_replace_mask, args=args)
        mode = mode_name(args.corruption)
        for key, value in [
            ("y", y), ("c", c), ("clean", clean), ("clean_refined", clean_refined),
            (mode, damaged), (f"{mode}_refined", damaged_refined), ("mask", mask),
            ("y_clean", y_clean), ("y_clean_refined", y_clean_refined),
            (f"y_{mode}", y_damaged), (f"y_{mode}_refined", y_damaged_refined),
        ]:
            buffers[key].append(value.detach().cpu())

    data = {k: torch.cat(v, dim=0) for k, v in buffers.items()}
    data["mask"] = data["mask"].bool()
    mode = mode_name(args.corruption)
    summary: Dict[str, float] = {
        f"raw_{'flip' if mode == 'corrupted' else 'missing'}_ratio_actual": float(data["mask"].float().mean().item())
    }
    raw_c_acc, raw_c_f1 = concept_metrics(data["clean"], data["c"])
    damaged_c_acc, damaged_c_f1 = concept_metrics(data[mode], data["c"])
    damaged_refined_c_acc, damaged_refined_c_f1 = concept_metrics(data[f"{mode}_refined"], data["c"])
    clean_refined_c_acc, clean_refined_c_f1 = concept_metrics(data["clean_refined"], data["c"])
    raw_y_acc, raw_y_f1 = task_metrics(data["y_clean"], data["y"])
    damaged_y_acc, damaged_y_f1 = task_metrics(data[f"y_{mode}"], data["y"])
    damaged_refined_y_acc, damaged_refined_y_f1 = task_metrics(data[f"y_{mode}_refined"], data["y"])
    clean_refined_y_acc, clean_refined_y_f1 = task_metrics(data["y_clean_refined"], data["y"])

    summary.update({
        "y_raw_h1_acc": raw_y_acc,
        "y_raw_h1_f1": raw_y_f1,
        f"y_raw_{mode}_h1_acc": damaged_y_acc,
        f"y_raw_{mode}_h1_f1": damaged_y_f1,
        f"y_raw_{mode}_refined_h1_acc": damaged_refined_y_acc,
        f"y_raw_{mode}_refined_h1_f1": damaged_refined_y_f1,
        "c_raw_acc": raw_c_acc,
        f"c_raw_{mode}_acc": damaged_c_acc,
        f"c_raw_{mode}_refined_acc": damaged_refined_c_acc,
        "c_raw_refined_acc": clean_refined_c_acc,
        "c_raw_f1": raw_c_f1,
        f"c_raw_{mode}_f1": damaged_c_f1,
        f"c_raw_{mode}_refined_f1": damaged_refined_c_f1,
        "c_raw_refined_f1": clean_refined_c_f1,
    })
    add_masked_metrics(summary, mode, data[mode], data[f"{mode}_refined"], data["c"], data["mask"])
    A_co, A_imp, A_exc = relation_matrices(relation_model)
    for state, c_prob in [
        ("c_raw", data["clean"]),
        ("c_raw_refined", data["clean_refined"]),
        (f"c_raw_{mode}", data[mode]),
        (f"c_raw_{mode}_refined", data[f"{mode}_refined"]),
    ]:
        add_relation_violation_metrics(summary, state, c_prob, A_co, A_imp, A_exc)
    add_relation_violation_gains(summary, "c_raw", "c_raw_refined")
    add_relation_violation_gains(summary, f"c_raw_{mode}", f"c_raw_{mode}_refined")

    if args.save_path is None:
        args.save_path = default_save_path(cfgs, args)
    result = {
        "experiment": "relation_plugin_corruption",
        "method": args.method,
        "corruption": args.corruption,
        "corruption_ratio": args.corruption_ratio,
        "split": args.split,
        "runtime_seconds": time.perf_counter() - run_start,
        "summary": summary,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    save_table_tsv(summary, args.save_path, args.corruption)
    save_json(result, args.save_path)


if __name__ == "__main__":
    main()
