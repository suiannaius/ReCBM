from .wbcatt import WBCAttDataModule
from .cub_112 import CUB112DataModule
from .synthetic import SyntheticDataModule



def get_datamodules(cfgs):
    name = cfgs.data.dataset.lower()
    if name == "wbcatt":
        return WBCAttDataModule(cfgs)
    elif name == "cub_112":
        return CUB112DataModule(cfgs)
    elif name == "synthetic":
        return SyntheticDataModule(cfgs)
    else:
        raise ValueError(f"Unknown dataset: {cfgs.data.dataset}")
