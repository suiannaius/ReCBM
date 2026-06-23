from pathlib import Path

import pandas as pd
import pytorch_lightning as pl
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class SkinConDDIDataset(Dataset):
    def __init__(self, data_dir, dataframe, concept_list, transform):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.images = dataframe["ImageID"].tolist()
        self.labels = dataframe["label"].astype(int).tolist()
        self.concepts = [
            torch.tensor(row, dtype=torch.float32)
            for row in dataframe[concept_list].values
        ]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = Image.open(self.data_dir / "raw_data" / self.images[index]).convert("RGB")
        return self.transform(image), self.labels[index], self.concepts[index]


class SkinConDDIDataModule(pl.LightningDataModule):
    def __init__(self, cfgs):
        super().__init__()
        self.data_dir = Path(cfgs.data.data_dir)
        self.batch_size = cfgs.data.batch_size
        self.num_workers = getattr(cfgs.data, "num_workers", 4)

        annotations = pd.read_csv(self.data_dir / "meta_data" / "image.csv")
        metadata = pd.read_csv(self.data_dir / "meta_data" / "ddi_metadata.csv")
        self.concept_list = annotations.columns[2:50].tolist()
        self.classes = ["benign", "malignant"]

        annotations = annotations[annotations["Do not consider this image"] != 1].copy()
        metadata = metadata[["DDI_file", "malignant"]].copy()
        if metadata["malignant"].dtype == bool:
            metadata["label"] = metadata["malignant"].astype(int)
        else:
            metadata["label"] = (
                metadata["malignant"]
                .astype(str)
                .str.strip()
                .str.lower()
                .isin(["true", "1", "yes", "y"])
                .astype(int)
            )

        df = annotations.merge(
            metadata,
            left_on="ImageID",
            right_on="DDI_file",
            how="inner",
        )
        missing = [
            image_id
            for image_id in df["ImageID"].tolist()
            if not (self.data_dir / "raw_data" / image_id).exists()
        ]
        if len(missing) > 0:
            raise FileNotFoundError(
                f"{len(missing)} DDI image files referenced by metadata are missing; "
                f"first missing image: {missing[0]}"
            )
        self.dataframe = df.reset_index(drop=True)

        self.noaug_transform = transforms.Compose(
            [
                transforms.Resize(size=cfgs.data.img_size),
                transforms.CenterCrop(size=cfgs.data.img_size),
                transforms.ToTensor(),
                transforms.Normalize(cfgs.data.img_mean, cfgs.data.img_std),
            ]
        )

    def setup(self, stage=None):
        self.test_dataset = SkinConDDIDataset(
            self.data_dir,
            self.dataframe,
            self.concept_list,
            self.noaug_transform,
        )

    def train_dataloader(self):
        raise RuntimeError(
            "SkinConDDI is an external test-only dataset. Use --threshold-configs "
            "configs/skin.yaml to select thresholds from the SkinCon/F17k train set."
        )

    def val_dataloader(self):
        return self.test_dataloader()

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
