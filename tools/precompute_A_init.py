
import os
import sys
import argparse
from pathlib import Path
import torch

# Allow this script to be run directly from tools/ while still importing
# project modules that live at the repository root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs import get_configs
from data import get_datamodules
from tools.A_init import init_gnn_A_from_loader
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
    p.add_argument("--save_pt", type=str, required=True)
    p.add_argument("--save_xlsx", type=str, default=None)
    p.add_argument("--max_batches", type=int, default=-1, help="-1 uses all train batches")
    p.add_argument("--laplace", type=float, default=1.0)
    p.add_argument("--min_support_count", type=int, default=5)
    p.add_argument("--wilson_z", type=float, default=1.96)
    p.add_argument("--eps", type=float, default=1e-6)
    args, _unknown = p.parse_known_args()
    return args


def main():
    args = parse_args()
    configs = get_configs()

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
        wilson_z=args.wilson_z,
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
    pass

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
    pass


if __name__ == "__main__":
    main()
