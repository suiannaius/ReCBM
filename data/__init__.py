from .skincon import SkinConDataModule
from .wbcatt import WBCAttDataModule
from .cub import CUBDataModule
from .cub_112 import CUB112DataModule
from .chexpert import CheXpertDataModule



def get_datamodules(cfgs):
    name = cfgs.data.dataset.lower()
    if name == "skincon":
        return SkinConDataModule(cfgs)
    elif name == "wbcatt":
        return WBCAttDataModule(cfgs)
    elif name == "cub":
        return CUBDataModule(cfgs)
    elif name == "cub_112":
        return CUB112DataModule(cfgs)
    elif name == "chexpert":
        return CheXpertDataModule(cfgs)
    else:
        raise ValueError(f"Unknown dataset: {cfgs.data.dataset}")
