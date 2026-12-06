import pickle
from pathlib import Path

import torch
import pytorch_lightning as pl
import torchvision.transforms as transforms

from PIL import Image
from torch.utils.data import Dataset, DataLoader


class CUB112Dataset(Dataset):
    def __init__(self, data_list, transform=None):
        super().__init__()
        self.data = data_list
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        img = Image.open(sample["img_path"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)

        y = int(sample["class_label"])
        c = torch.tensor(sample["attribute_label"], dtype=torch.float32)
        return img, y, c


class CUB112DataModule(pl.LightningDataModule):
    def __init__(self, cfgs):
        super().__init__()
        self.data_dir = Path(cfgs.data.data_dir)
        self.batch_size = cfgs.data.batch_size
        self.num_workers = getattr(cfgs.data, "num_workers", 4)
        self.img_size = cfgs.data.img_size

        with open(self.data_dir / "train.pkl", "rb") as f:
            self.train_list = pickle.load(f)
        with open(self.data_dir / "val.pkl", "rb") as f:
            self.val_list = pickle.load(f)
        with open(self.data_dir / "test.pkl", "rb") as f:
            self.test_list = pickle.load(f)

        with open(self.data_dir / "concept_names.txt", "r", encoding="utf-8") as f:
            self.concept_list = [line.strip() for line in f if line.strip()]

        with open(self.data_dir / "class_names.txt", "r", encoding="utf-8") as f:
            self.classes = [line.strip() for line in f if line.strip()]

        # Follow the transform configuration used by the original dataset implementation.
        self.train_transform = transforms.Compose([
            transforms.ColorJitter(brightness=32 / 255, saturation=(0.5, 1.5)),
            transforms.RandomResizedCrop(self.img_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[2, 2, 2]),
        ])
        self.eval_transform = transforms.Compose([
            transforms.CenterCrop(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[2, 2, 2]),
        ])

    def setup(self, stage=None):
        if stage in [None, "fit"]:
            self.train_dataset = CUB112Dataset(self.train_list, transform=self.train_transform)
            self.valid_dataset = CUB112Dataset(self.val_list, transform=self.eval_transform)

        if stage in [None, "test"]:
            self.test_dataset = CUB112Dataset(self.test_list, transform=self.eval_transform)

        if stage in [None, "predict"]:
            self.predict_dataset = CUB112Dataset(self.test_list, transform=self.eval_transform)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.valid_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def predict_dataloader(self):
        return DataLoader(
            self.predict_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
