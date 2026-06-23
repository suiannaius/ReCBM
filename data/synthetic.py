from pathlib import Path

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset


class SyntheticDataset(Dataset):
    def __init__(self, split_path):
        super().__init__()
        try:
            payload = torch.load(split_path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(split_path, map_location="cpu")
        self.x = payload["x"].float()
        self.y = payload["y"].long()
        self.c = payload["c"].float()

    def __len__(self):
        return self.y.numel()

    def __getitem__(self, index):
        return self.x[index], self.y[index], self.c[index]


class SyntheticDataModule(pl.LightningDataModule):
    def __init__(self, cfgs):
        super().__init__()
        self.data_dir = Path(cfgs.data.data_dir)
        self.batch_size = int(cfgs.data.batch_size)
        self.num_workers = int(getattr(cfgs.data, "num_workers", 0))

        with open(self.data_dir / "concept_names.txt", "r", encoding="utf-8") as f:
            self.concept_list = [line.strip() for line in f if line.strip()]
        with open(self.data_dir / "class_names.txt", "r", encoding="utf-8") as f:
            self.classes = [line.strip() for line in f if line.strip()]

    def setup(self, stage=None):
        if stage in [None, "fit"]:
            self.train_dataset = SyntheticDataset(self.data_dir / "train.pt")
            self.valid_dataset = SyntheticDataset(self.data_dir / "valid.pt")
        if stage in [None, "test"]:
            self.test_dataset = SyntheticDataset(self.data_dir / "test.pt")
        if stage == "predict" and not hasattr(self, "train_dataset"):
            self.train_dataset = SyntheticDataset(self.data_dir / "train.pt")

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.valid_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self):
        if not hasattr(self, "test_dataset"):
            self.test_dataset = SyntheticDataset(self.data_dir / "test.pt")
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def predict_dataloader(self):
        if not hasattr(self, "train_dataset"):
            self.train_dataset = SyntheticDataset(self.data_dir / "train.pt")
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
