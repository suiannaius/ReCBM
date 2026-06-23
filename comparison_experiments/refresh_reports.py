import argparse
import json
import os
import sys
from types import SimpleNamespace

import torch

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
for path in [PROJECT_ROOT, CURRENT_DIR]:
    if path not in sys.path:
        sys.path.insert(0, path)

from configs import get_configs
from data import get_datamodules
from comparison_experiments.common import (
    evaluate_model,
    get_test_loader,
    output_root,
    resolve_device,
    save_json,
    set_seed,
    training_output_dirs,
)
from comparison_experiments.models.cbm import StandardCBM
from comparison_experiments.models.cem import ConceptEmbeddingModel
from comparison_experiments.models.ecbm import OfficialECBM, EBMLossConcept, EBMLossLabel
from comparison_experiments.models.probcbm import ProbCBM
from comparison_experiments.models.scbm import SCBM
from comparison_experiments.train_ecbm import official_gradient_inference_metrics, report_metrics, run_epoch as run_ecbm_epoch


MODEL_ORDER = ["cbm", "indcbm", "jcbm", "cem", "probcbm", "ecbm", "scbm"]


def parse_args():
    parser = argparse.ArgumentParser(
        "Refresh comparison_experiments test reports from existing checkpoints without retraining."
    )
    parser.add_argument("--configs", required=True)
    parser.add_argument("--methods", default=",".join(MODEL_ORDER))
    parser.add_argument("--exp-name", default=None)
    parser.add_argument("--split", default="test", choices=["test", "val", "validation"])
    parser.add_argument("--checkpoints", default="last,best", help="Comma-separated checkpoint labels, e.g. last,best.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--update-metrics-json", action="store_true", default=True)
    parser.add_argument("--no-update-metrics-json", action="store_false", dest="update_metrics_json")
    parser.add_argument("--official-ecbm", action="store_true", default=True)
    parser.add_argument("--no-official-ecbm", action="store_false", dest="official_ecbm")
    # Keep these aligned with train_ecbm.py defaults.
    parser.add_argument("--ecbm-inference-lr-c", type=float, default=0.1)
    parser.add_argument("--ecbm-inference-lr-y", type=float, default=0.1)
    parser.add_argument("--ecbm-inference-lambda-xy", type=float, default=1.0)
    parser.add_argument("--ecbm-inference-lambda-xc", type=float, default=1.0)
    parser.add_argument("--ecbm-inference-lambda-cy", type=float, default=0.01)
    parser.add_argument("--ecbm-inference-patience", type=int, default=10)
    parser.add_argument("--ecbm-inference-delta", type=float, default=1.0)
    return parser.parse_args()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print(f"[saved] {path}")


def infer_standard_hidden_dim(state):
    first_weight = state.get("task_head.net.0.weight")
    return int(first_weight.shape[0]) if first_weight is not None else None


def build_standard_cbm(cfgs, method, ckpt):
    protocol = dict(ckpt.get("protocol") or {})
    hidden_dim = protocol.get("hidden_dim", infer_standard_hidden_dim(ckpt["state_dict"]))
    if method == "indcbm":
        use_sigmoid = bool(protocol.get("use_sigmoid", True))
        use_relu = bool(protocol.get("use_relu", False))
    elif method == "jcbm":
        use_sigmoid = bool(protocol.get("use_sigmoid", True))
        use_relu = bool(protocol.get("use_relu", False))
    else:
        use_sigmoid = bool(protocol.get("use_sigmoid", False))
        use_relu = bool(protocol.get("use_relu", False))
    return StandardCBM(cfgs, hidden_dim=hidden_dim, use_relu=use_relu, use_sigmoid=use_sigmoid)


def infer_cem_emb_dim(state):
    for key, value in state.items():
        if key.endswith("embeddings.weight") and value.ndim == 2:
            return int(value.shape[1])
    return 16


def infer_cem_hidden_dim(state):
    first_weight = state.get("task_head.net.0.weight")
    return int(first_weight.shape[0]) if first_weight is not None else None


def build_cem(cfgs, ckpt):
    state = ckpt["state_dict"]
    return ConceptEmbeddingModel(
        cfgs,
        emb_dim=infer_cem_emb_dim(state),
        hidden_dim=infer_cem_hidden_dim(state),
    )


def build_probcbm(cfgs, ckpt):
    protocol = dict(ckpt.get("protocol") or {})
    return ProbCBM(
        cfgs,
        hidden_dim=int(protocol.get("hidden_dim", 16)),
        class_hidden_dim=int(protocol.get("class_hidden_dim", 128)),
        n_samples_train=int(protocol.get("n_samples_train", 50)),
        n_samples_inference=int(protocol.get("n_samples_inference", 50)),
        intervention_prob=float(protocol.get("intervention_prob", 0.5)),
        vib_beta=float(protocol.get("vib_beta", 5e-5)),
    )


def build_scbm(cfgs, ckpt):
    protocol = dict(ckpt.get("protocol") or {})
    return SCBM(
        cfgs,
        cov_type=protocol.get("cov_type", "amortized"),
        num_monte_carlo=int(protocol.get("num_monte_carlo", 100)),
        concept_learning=protocol.get("concept_learning", "hard"),
        straight_through=bool(protocol.get("straight_through", True)),
        head_hidden_dim=protocol.get("head_hidden_dim"),
        reg_precision=protocol.get("reg_precision"),
        reg_weight=float(protocol.get("reg_weight", 1.0)),
        total_epochs=int(protocol.get("total_epochs", 300)),
    )


def build_ecbm(cfgs, ckpt):
    state = ckpt["state_dict"]
    hid_size = int(state["energy_model.y_embedding"].shape[1])
    return OfficialECBM(cfgs, hid_size=hid_size)


def build_model(cfgs, method, ckpt):
    if method in {"cbm", "indcbm", "jcbm"}:
        return build_standard_cbm(cfgs, method, ckpt)
    if method == "cem":
        return build_cem(cfgs, ckpt)
    if method == "probcbm":
        return build_probcbm(cfgs, ckpt)
    if method == "scbm":
        return build_scbm(cfgs, ckpt)
    if method == "ecbm":
        return build_ecbm(cfgs, ckpt)
    raise ValueError(f"Unknown method: {method}")


def get_loader(cfgs, split):
    dm = get_datamodules(cfgs)
    if split in {"val", "validation"}:
        dm.setup("fit")
        return dm.val_dataloader()
    dm.setup("fit")
    return get_test_loader(dm, dm.val_dataloader())


def ecbm_report(cfgs, ckpt, loader, device):
    model = build_ecbm(cfgs, ckpt).to(device)
    model.load_state_dict(ckpt["state_dict"])
    loss_label, loss_concept = EBMLossLabel(), EBMLossConcept()
    args = SimpleNamespace(lambda_xy=3.0, lambda_xc=1.0, lambda_cy=1.0)
    with torch.no_grad():
        return report_metrics(run_ecbm_epoch(model, loader, device, loss_label, loss_concept, args))


def standard_report(cfgs, method, ckpt, loader, device):
    model = build_model(cfgs, method, ckpt).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return evaluate_model(model, loader, device)


def official_ecbm_args(args, hid_size):
    return SimpleNamespace(
        hid_size=hid_size,
        cy_perturb_prob=0.2,
        cy_permute_prob=0.2,
        inference_lr_c=args.ecbm_inference_lr_c,
        inference_lr_y=args.ecbm_inference_lr_y,
        inference_lambda_xy=args.ecbm_inference_lambda_xy,
        inference_lambda_xc=args.ecbm_inference_lambda_xc,
        inference_lambda_cy=args.ecbm_inference_lambda_cy,
        inference_patience=args.ecbm_inference_patience,
        inference_delta=args.ecbm_inference_delta,
    )


def update_metrics_json(path, checkpoint_label, metrics, official_metrics=None):
    if not os.path.exists(path):
        return
    obj = load_json(path)
    obj[f"test_metrics_{checkpoint_label}"] = metrics
    if official_metrics is not None:
        obj[f"test_official_inference_{checkpoint_label}"] = official_metrics
    write_json(path, obj)


def refresh_one(cfgs, args, method, checkpoint_label, loader, device):
    root = output_root(args.exp_name or cfgs.exp_name, method)
    ckpt_path = os.path.join(root, "checkpoints", f"{checkpoint_label}.pt")
    if not os.path.exists(ckpt_path):
        print(f"[warn] missing checkpoint: {ckpt_path}")
        return

    ckpt = torch.load(ckpt_path, map_location=device)
    if method == "ecbm":
        metrics = ecbm_report(cfgs, ckpt, loader, device)
    else:
        metrics = standard_report(cfgs, method, ckpt, loader, device)

    reports_dir = training_output_dirs(root)["reports"]
    report = {
        "method": method,
        "exp_name": args.exp_name or cfgs.exp_name,
        "dataset": cfgs.data.dataset,
        "checkpoint": f"{checkpoint_label}.pt",
        "metrics": metrics,
    }
    if checkpoint_label == "best":
        report["selection_metric"] = "val_loss" if method == "ecbm" else "val_y_acc"
    save_json(report, os.path.join(reports_dir, f"test_{checkpoint_label}.json"))

    official_metrics = None
    if method == "ecbm" and args.official_ecbm:
        hid_size = int(ckpt["state_dict"]["energy_model.y_embedding"].shape[1])
        official_metrics = official_gradient_inference_metrics(
            cfgs,
            ckpt_path,
            loader,
            device,
            official_ecbm_args(args, hid_size),
        )
        official_report = {
            **report,
            "inference": "official_gradient_inference",
            "metrics": official_metrics,
        }
        save_json(
            official_report,
            os.path.join(reports_dir, f"test_official_inference_{checkpoint_label}.json"),
        )

    if args.update_metrics_json:
        update_metrics_json(os.path.join(reports_dir, "metrics.json"), checkpoint_label, metrics, official_metrics)


def main():
    args = parse_args()
    sys.argv = [sys.argv[0], "--configs", args.configs]
    cfgs = get_configs()
    if args.seed is None:
        args.seed = int(cfgs.seed)
    set_seed(args.seed)
    device = resolve_device(args.device, cfgs.device)
    loader = get_loader(cfgs, args.split)
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    checkpoints = [item.strip() for item in args.checkpoints.split(",") if item.strip()]
    for method in methods:
        if method not in MODEL_ORDER:
            raise ValueError(f"Unknown method: {method}")
        for checkpoint_label in checkpoints:
            refresh_one(cfgs, args, method, checkpoint_label, loader, device)


if __name__ == "__main__":
    main()
