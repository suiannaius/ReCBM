import pickle
from pathlib import Path

import torch
import pytorch_lightning as pl
import torchvision.transforms as transforms

from PIL import Image
from torch.utils.data import Dataset, DataLoader


class CUBDataset(Dataset):
    def __init__(self, data_list, transform=None, use_uncertain_label=False):
        super().__init__()
        self.data = data_list
        self.transform = transform
        self.use_uncertain_label = use_uncertain_label

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]

        img = Image.open(sample["img_path"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)

        y = int(sample["class_label"])
        if self.use_uncertain_label:
            c = torch.tensor(sample["uncertain_attribute_label"], dtype=torch.float32)
        else:
            c = torch.tensor(sample["attribute_label"], dtype=torch.float32)

        return img, y, c


class CUBDataModule(pl.LightningDataModule):
    def __init__(self, cfgs):
        super().__init__()
        self.data_dir = Path(cfgs.data.data_dir)
        self.batch_size = cfgs.data.batch_size
        self.img_size = cfgs.data.img_size
        self.img_mean = cfgs.data.img_mean
        self.img_std = cfgs.data.img_std
        self.num_workers = getattr(cfgs.data, "num_workers", 4)
        self.use_uncertain_label = getattr(cfgs.data, "use_uncertain_label", False)

        with open(self.data_dir / "train.pkl", "rb") as f:
            self.train_list = pickle.load(f)
        with open(self.data_dir / "val.pkl", "rb") as f:
            self.val_list = pickle.load(f)
        with open(self.data_dir / "test.pkl", "rb") as f:
            self.test_list = pickle.load(f)

        concept_path = self.data_dir / "concept_names.txt"
        class_path = self.data_dir / "class_names.txt"

        if concept_path.exists():
            with open(concept_path, "r", encoding="utf-8") as f:
                self.concept_list = [line.strip() for line in f if line.strip()]
        else:
            self.concept_list = [f"concept_{i}" for i in range(cfgs.data.n_concepts)]

        if class_path.exists():
            with open(class_path, "r", encoding="utf-8") as f:
                self.classes = [line.strip() for line in f if line.strip()]
        else:
            self.classes = [f"class_{i}" for i in range(cfgs.data.n_classes)]

        self.aug_transform = transforms.Compose([
            transforms.ColorJitter(brightness=32/255, saturation=(0.5, 1.5)),
            transforms.RandomResizedCrop(self.img_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.img_mean, std=self.img_std),
        ])

        self.noaug_transform = transforms.Compose([
            transforms.Resize(int(self.img_size * 256 / 224)),
            transforms.CenterCrop(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.img_mean, std=self.img_std),
        ])

    def setup(self, stage=None):
        if stage in [None, "fit"]:
            self.train_dataset = CUBDataset(
                self.train_list,
                transform=self.aug_transform,
                use_uncertain_label=self.use_uncertain_label,
            )
            self.valid_dataset = CUBDataset(
                self.val_list,
                transform=self.noaug_transform,
                use_uncertain_label=self.use_uncertain_label,
            )

        if stage in [None, "test"]:
            self.test_dataset = CUBDataset(
                self.test_list,
                transform=self.noaug_transform,
                use_uncertain_label=self.use_uncertain_label,
            )

        if stage in [None, "predict"]:
            self.predict_dataset = CUBDataset(
                self.test_list,
                transform=self.noaug_transform,
                use_uncertain_label=self.use_uncertain_label,
            )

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