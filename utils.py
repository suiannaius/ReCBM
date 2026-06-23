import torch
import wandb
import torchvision
import pytorch_lightning as pl

from pathlib import Path
from pytorch_lightning.loggers import CSVLogger, WandbLogger


def setup_logger(cfgs):
    pl.seed_everything(cfgs.seed)

    Path(cfgs.log.save_dir).mkdir(parents=True, exist_ok=True)

    if cfgs.log.logger == "wandb":
        logger = WandbLogger(
            cfgs.exp_name,
            cfgs.log.save_dir,
            project=cfgs.project_name,
            config=cfgs,
            settings=wandb.Settings(code_dir="."),
        )
    elif cfgs.log.logger == "csv":
        logger = CSVLogger(save_dir=cfgs.log.save_dir, name=cfgs.exp_name)
    else:
        logger = False
    return logger


def get_backbones(name, pretrained=True, input_dim=None, hidden_dim=128):
    if name in ["mlp", "vector_mlp"]:
        if input_dim is None:
            raise ValueError("input_dim is required for vector_mlp backbone")
        model = torch.nn.Sequential(
            torch.nn.Linear(int(input_dim), int(hidden_dim)),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(int(hidden_dim), int(hidden_dim)),
            torch.nn.ReLU(inplace=True),
        )
        return model, int(hidden_dim)

    weights = "DEFAULT" if pretrained else None
    model = getattr(torchvision.models, name)(weights=weights)
    if name.startswith("resnet"):
        n_features = list(model.modules())[-1].in_features
        model.fc = torch.nn.Identity()
    else:
        raise ValueError(f"Unsupported image encoder: {name}")
    return model, n_features
