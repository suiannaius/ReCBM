
import os
import sys
import argparse
from pathlib import Path
import torch
import pandas as pd

# Allow this script to be run directly from tools/ while still importing
# project modules that live at the repository root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs import get_configs
from data import get_datamodules
from tools.A_init import init_gnn_A_from_loader
from tools.A_init import logit
from tqdm import tqdm


def save_mats_to_xlsx(xlsx_path, mats: dict, concept_names=None, float_fmt="0.0000"):
    from openpyxl import Workbook
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    wb.remove(wb.active)

    for sheet_name, M in mats.items():
        ws = wb.create_sheet(title=sheet_name)
        M = M.detach().cpu()
        C = M.size(0)

        names = concept_names if concept_names is not None else [f"c{i}" for i in range(C)]

        ws.cell(row=1, column=1, value="")
        for j in range(C):
            ws.cell(row=1, column=2 + j, value=names[j])

        for i in range(C):
            ws.cell(row=2 + i, column=1, value=names[i])
            for j in range(C):
                cell = ws.cell(row=2 + i, column=2 + j, value=float(M[i, j].item()))
                cell.number_format = float_fmt

        ws.freeze_panes = "B2"
        ws.column_dimensions["A"].width = 28
        for j in range(C):
            ws.column_dimensions[get_column_letter(2 + j)].width = 16

    xlsx_dir = os.path.dirname(xlsx_path)
    if xlsx_dir:
        os.makedirs(xlsx_dir, exist_ok=True)
    wb.save(xlsx_path)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--save_pt", type=str, required=True, help="e.g. ./A_inits/skin_Ainit.pt")
    p.add_argument("--save_xlsx", type=str, default=None, help="e.g. ./A_inits/skin_Ainit.xlsx")
    p.add_argument("--max_batches", type=int, default=-1, help="-1 uses all train batches")
    p.add_argument("--laplace", type=float, default=1.0)
    p.add_argument("--min_support_count", type=int, default=5)
    p.add_argument(
        "--chexpert_min_pair_count",
        type=int,
        default=50,
        help="CheXpert-only: minimum pairwise observed samples for relation initialization.",
    )
    p.add_argument("--eps", type=float, default=1e-6)
    args, _unknown = p.parse_known_args()
    return args


@torch.no_grad()
def build_chexpert_A_init(configs, args):
    """
    CheXpert has many NaN concept labels. For relation discovery, NaN means
    unknown rather than negative, so estimate each relation from samples where
    both concepts in the pair are explicitly observed as 0/1. Uncertain -1 is
    also ignored for A_init.
    """
    metadata_dir = Path(getattr(configs.data, "metadata_dir", configs.data.data_dir))
    train_csv = metadata_dir / "train.csv"
    if not train_csv.exists():
        raise FileNotFoundError(f"CheXpert train.csv not found: {train_csv}")

    concept_names = list(configs.selected_concepts)
    df = pd.read_csv(train_csv)
    missing = [c for c in concept_names if c not in df.columns]
    if missing:
        raise KeyError(f"CheXpert concept columns not found: {missing}")

    raw = df[concept_names].apply(pd.to_numeric, errors="coerce")
    observed = raw.isin([0, 1])
    positives = raw.eq(1) & observed
    negatives = raw.eq(0) & observed

    obs = torch.tensor(observed.to_numpy(dtype="float32"))
    pos = torch.tensor(positives.to_numpy(dtype="float32"))
    neg = torch.tensor(negatives.to_numpy(dtype="float32"))

    C = len(concept_names)
    eye = torch.eye(C, dtype=pos.dtype)
    laplace = float(args.laplace)

    pair_count = obs.t() @ obs
    cnt1 = pos.sum(dim=0)
    cnt0 = neg.sum(dim=0)
    cnt11 = pos.t() @ pos
    cnt10 = pos.t() @ neg
    cnt01 = neg.t() @ pos

    # Matrix entry [i, j] uses only rows where the conditioning concept and the
    # target concept are both observed. This keeps missing mentions from acting
    # like confirmed negatives.
    cnt_i1_with_j_observed = cnt11 + cnt10
    cnt_j1_with_i_observed = cnt11 + cnt01

    Pj_given_i = (cnt11 + laplace) / (cnt_i1_with_j_observed + 2.0 * laplace)
    Pnotj_given_i = (cnt10 + laplace) / (cnt_i1_with_j_observed + 2.0 * laplace)
    Pi_given_j = (cnt11 + laplace) / (cnt_j1_with_i_observed + 2.0 * laplace)
    Pnoti_given_j = (cnt01 + laplace) / (cnt_j1_with_i_observed + 2.0 * laplace)

    cond_support_mask = (
        (cnt_i1_with_j_observed >= args.min_support_count)
        & (cnt_j1_with_i_observed >= args.min_support_count)
    )
    pair_support_mask = pair_count >= args.chexpert_min_pair_count
    support_mask = (cond_support_mask & pair_support_mask).float()

    A_co = Pj_given_i * Pi_given_j
    A_imp = Pj_given_i * (1.0 - Pi_given_j)
    A_exc = torch.minimum(Pnotj_given_i, Pnoti_given_j)

    A_co = (A_co * support_mask * (1.0 - eye)).clamp(0.0, 1.0)
    A_imp = (A_imp * support_mask * (1.0 - eye)).clamp(0.0, 1.0)
    A_exc = (A_exc * support_mask * (1.0 - eye)).clamp(0.0, 1.0)

    A_co_raw = logit(A_co, eps=args.eps)
    A_imp_raw = logit(A_imp, eps=args.eps)
    A_exc_raw = logit(A_exc, eps=args.eps)

    stats = {
        "N_rows": len(df),
        "observed_count": obs.sum(dim=0),
        "cnt1": cnt1,
        "cnt0": cnt0,
        "pair_count": pair_count,
        "cnt11": cnt11,
        "cnt10": cnt10,
        "cnt01": cnt01,
        "cnt_i1_with_j_observed": cnt_i1_with_j_observed,
        "cnt_j1_with_i_observed": cnt_j1_with_i_observed,
        "Pj_given_i": Pj_given_i,
        "Pnotj_given_i": Pnotj_given_i,
        "Pi_given_j": Pi_given_j,
        "Pnoti_given_j": Pnoti_given_j,
        "support_mask": support_mask,
        "min_support_count": int(args.min_support_count),
        "min_pair_count": int(args.chexpert_min_pair_count),
        "nan_policy": "pairwise_ignore_nan_and_uncertain_minus_one",
    }

    print(
        f"[CheXpert A_init] using {train_csv} with pairwise NaN/-1 masking: "
        f"rows={len(df)} mean_observed_per_concept={float(obs.sum(dim=0).mean()):.1f}",
        flush=True,
    )

    return {
        "A_co_init": A_co,
        "A_imp_init": A_imp,
        "A_exc_init": A_exc,
        "A_co_raw_init": A_co_raw,
        "A_imp_raw_init": A_imp_raw,
        "A_exc_raw_init": A_exc_raw,
        "concept_names": concept_names,
        "stats": {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in stats.items()},
    }


def main():
    args = parse_args()
    configs = get_configs()

    if configs.data.dataset.lower() == "chexpert":
        save_obj = build_chexpert_A_init(configs, args)
        out = save_obj
        concept_names = save_obj["concept_names"]
    else:
        datamodule = get_datamodules(configs)
        datamodule.setup("fit")
        train_loader = datamodule.train_dataloader()
        train_loader = tqdm(train_loader, desc="Train loader batches", total=len(train_loader))

        concept_names = getattr(datamodule, "concept_list", None)
        max_batches = None if args.max_batches < 0 else args.max_batches

        C = configs.data.n_concepts

        class _DummyGNN(torch.nn.Module):
            def __init__(self, C):
                super().__init__()
                self.A_co_raw = torch.nn.Parameter(torch.zeros(C, C))
                self.A_imp_raw = torch.nn.Parameter(torch.zeros(C, C))
                self.A_exc_raw = torch.nn.Parameter(torch.zeros(C, C))

        dummy_gnn = _DummyGNN(C)

        out = init_gnn_A_from_loader(
            concept_gnn=dummy_gnn,
            train_loader=train_loader,
            device="cpu",
            max_batches=max_batches,
            laplace=args.laplace,
            min_support_count=args.min_support_count,
            eps=args.eps,
            save_path=None,
        )

        save_obj = {
            "A_co_raw_init": out["A_co_raw_init"],
            "A_imp_raw_init": out["A_imp_raw_init"],
            "A_exc_raw_init": out["A_exc_raw_init"],
            "A_co_init": out["A_co_init"],
            "A_imp_init": out["A_imp_init"],
            "A_exc_init": out["A_exc_init"],
            "concept_names": concept_names,
            "stats": out["stats"],
        }

    save_pt_dir = os.path.dirname(args.save_pt)
    if save_pt_dir:
        os.makedirs(save_pt_dir, exist_ok=True)
    torch.save(save_obj, args.save_pt)
    print(f"[saved] pt -> {args.save_pt}")

    if args.save_xlsx is None:
        stem = os.path.splitext(args.save_pt)[0]
        xlsx_path = stem + ".xlsx"
    else:
        xlsx_path = args.save_xlsx
    save_mats_to_xlsx(
        xlsx_path,
        {
            "A_co_init": out["A_co_init"],
            "A_imp_init": out["A_imp_init"],
            "A_exc_init": out["A_exc_init"],
        },
        concept_names=concept_names,
    )
    print(f"[saved] xlsx -> {xlsx_path}")


if __name__ == "__main__":
    main()
