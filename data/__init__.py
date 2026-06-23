from .skincon import SkinConDataModule
from .skincon_ddi import SkinConDDIDataModule
from .wbcatt import WBCAttDataModule
from .cub import CUBDataModule
from .cub_112 import CUB112DataModule
from .chexpert import CheXpertDataModule
from .synthetic import SyntheticDataModule



def get_datamodules(cfgs):
    name = cfgs.data.dataset.lower()
    if name == "skincon":
        return SkinConDataModule(cfgs)
    elif name == "skincon_ddi":
        return SkinConDDIDataModule(cfgs)
    elif name == "wbcatt":
        return WBCAttDataModule(cfgs)
    elif name == "cub":
        return CUBDataModule(cfgs)
    elif name == "cub_112":
        return CUB112DataModule(cfgs)
    elif name == "chexpert":
        return CheXpertDataModule(cfgs)
    elif name == "synthetic":
        return SyntheticDataModule(cfgs)
    else:
        raise ValueError(f"Unknown dataset: {cfgs.data.dataset}")
