from pathlib import Path

import pandas as pd
import pytorch_lightning as pl
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class CheXpertDataset(Dataset):
    def __init__(self, data_dir, data_frame, concept_list, label_col="No Finding", transform=None):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.data_frame = data_frame.reset_index(drop=True).copy()
        self.concept_list = list(concept_list)
        self.label_col = label_col
        self.transform = transform
        self._prepare_labels()
        self._prepare_concepts()

    def _prepare_labels(self):
        if self.label_col not in self.data_frame.columns:
            raise KeyError(f"CheXpert label column not found: {self.label_col}")
        values = pd.to_numeric(self.data_frame[self.label_col], errors="coerce")
        self.data_frame[self.label_col] = values.eq(1).astype(int)

    def _prepare_concepts(self):
        missing = [c for c in self.concept_list if c not in self.data_frame.columns]
        if missing:
            raise KeyError(f"CheXpert concept columns not found: {missing}")
        for concept in self.concept_list:
            values = pd.to_numeric(self.data_frame[concept], errors="coerce")
            self.data_frame[f"{concept}__mask"] = values.isin([0, 1]).astype(float)
            # CheXpert NaN means unmentioned/blank for these observations, so use U-Zeros.
            # Rows with uncertain labels (-1) should already be removed for supervised splits;
            # the clamp keeps inference-only uncertain rows tensor-compatible if requested.
            self.data_frame[concept] = values.fillna(0).replace(-1, 0).astype(float)

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        row = self.data_frame.iloc[idx]
        image_path = Path(row["Path"])
        if image_path.parts and image_path.parts[0] == "CheXpert-v1.0-small":
            image_path = Path(*image_path.parts[1:])
        image = Image.open(self.data_dir / image_path).convert("L")

        if self.transform:
            image = self.transform(image)
        concepts = torch.FloatTensor([row[c] for c in self.concept_list])
        concept_mask = torch.FloatTensor([row[f"{c}__mask"] for c in self.concept_list])
        label = int(row[self.label_col])
        return image, label, concepts, concept_mask


class CheXpertDataModule(pl.LightningDataModule):
    def __init__(self, cfgs):
        super().__init__()
        self.data_dir = Path(cfgs.data.data_dir)
        self.metadata_dir = Path(getattr(cfgs.data, "metadata_dir", self.data_dir))
        self.n_classes = int(cfgs.data.n_classes)
        self.concept_list = list(cfgs.selected_concepts)
        self.n_concepts = len(self.concept_list)
        self.selected_concepts = self.concept_list
        self.label_col = getattr(cfgs.data, "label_col", "No Finding")
        self.classes = [f"No {self.label_col}", self.label_col]
        self.batch_size = int(cfgs.data.batch_size)
        self.num_workers = int(getattr(cfgs.data, "num_workers", 4))
        self.filter_uncertain_splits = set(getattr(cfgs.data, "filter_uncertain_splits", ["train", "valid", "test"]))
        self.deduplicate_patient_images = bool(getattr(cfgs.data, "deduplicate_patient_images", False))
        self.subsample_enabled = bool(getattr(cfgs.data, "subsample_enabled", False))
        self.subsample_seed = int(getattr(cfgs.data, "subsample_seed", 42))
        self.subsample_fractions = {
            "train": getattr(cfgs.data, "subsample_train_fraction", None),
            "valid": getattr(cfgs.data, "subsample_valid_fraction", None),
            "test": getattr(cfgs.data, "subsample_test_fraction", None),
        }
        self.subsample_sizes = {
            "train": getattr(cfgs.data, "subsample_train_size", None),
            "valid": getattr(cfgs.data, "subsample_valid_size", None),
            "test": getattr(cfgs.data, "subsample_test_size", None),
        }

        self.train_df_raw = pd.read_csv(self.metadata_dir / "train.csv")
        self.valid_df_raw = pd.read_csv(self.metadata_dir / "valid.csv")
        test_csv = self.metadata_dir / "test.csv"
        self.test_df_raw = pd.read_csv(test_csv) if test_csv.exists() else self.valid_df_raw.copy()

        self.aug_transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.ColorJitter(brightness=32 / 255, saturation=(0.5, 1.5)),
            transforms.RandomResizedCrop(cfgs.data.img_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(cfgs.data.img_mean, cfgs.data.img_std),
        ])
        self.noaug_transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize(cfgs.data.img_size),
            transforms.CenterCrop(cfgs.data.img_size),
            transforms.ToTensor(),
            transforms.Normalize(cfgs.data.img_mean, cfgs.data.img_std),
        ])

    def _uncertain_mask(self, df):
        supervised_cols = list(dict.fromkeys([self.label_col, *self.concept_list]))
        missing = [col for col in supervised_cols if col not in df.columns]
        if missing:
            raise KeyError(f"CheXpert supervised columns not found: {missing}")
        values = df[supervised_cols].apply(pd.to_numeric, errors="coerce")
        return values.eq(-1).any(axis=1)

    def _patient_ids(self, df):
        patient_ids = df["Path"].astype(str).str.extract(r"(patient\d+)", expand=False)
        if patient_ids.isna().any():
            bad_path = df.loc[patient_ids.isna(), "Path"].iloc[0]
            raise ValueError(f"Could not parse CheXpert patient id from Path={bad_path}")
        return patient_ids

    def _deduplicate_by_patient(self, df):
        if df.empty:
            return df
        patient_ids = self._patient_ids(df)
        return df.loc[~patient_ids.duplicated()].copy()

    def _subsample_split_df(self, df, split):
        if (not self.subsample_enabled) or df.empty:
            return df

        requested_size = self.subsample_sizes.get(split)
        requested_fraction = self.subsample_fractions.get(split)
        if requested_size is None and requested_fraction is None:
            return df

        if requested_size is not None:
            sample_size = min(int(requested_size), len(df))
        else:
            fraction = float(requested_fraction)
            if not 0.0 < fraction <= 1.0:
                raise ValueError(
                    f"data.subsample_{split}_fraction must be in (0, 1], got {fraction}"
                )
            sample_size = max(1, int(round(len(df) * fraction)))

        if sample_size >= len(df):
            return df

        # Split-specific offset keeps train/valid/test samples deterministic but distinct.
        split_offset = {"train": 0, "valid": 1, "test": 2}.get(split, 3)
        sampled = df.sample(
            n=sample_size,
            random_state=self.subsample_seed + split_offset,
            replace=False,
        )
        return sampled.sort_index().copy()

    def _prepare_split_df(self, df, split):
        df = df.copy()
        uncertain_mask = self._uncertain_mask(df)
        uncertain_df = df[uncertain_mask].copy()
        if split in self.filter_uncertain_splits:
            df = df[~uncertain_mask].copy()
        before_dedup = len(df)
        if self.deduplicate_patient_images:
            df = self._deduplicate_by_patient(df)
        dedup_removed = before_dedup - len(df)
        before_subsample = len(df)
        df = self._subsample_split_df(df, split)
        subsample_removed = before_subsample - len(df)
        print(
            f"[CheXpertDataModule] split={split} total={len(uncertain_mask)} "
            f"uncertain={int(uncertain_mask.sum())} "
            f"dedup_removed={dedup_removed} "
            f"subsample_removed={subsample_removed} used={len(df)}",
            flush=True,
        )
        return df, uncertain_df

    def setup(self, stage=None):
        if stage in {None, "fit"}:
            train_df, train_uncertain = self._prepare_split_df(self.train_df_raw, "train")
            valid_df, valid_uncertain = self._prepare_split_df(self.valid_df_raw, "valid")
            self.train_dataset = CheXpertDataset(
                self.data_dir, train_df, self.concept_list,
                label_col=self.label_col, transform=self.aug_transform,
            )
            self.valid_dataset = CheXpertDataset(
                self.data_dir, valid_df, self.concept_list,
                label_col=self.label_col, transform=self.noaug_transform,
            )
            self.train_uncertain_dataset = CheXpertDataset(
                self.data_dir, train_uncertain, self.concept_list,
                label_col=self.label_col, transform=self.noaug_transform,
            )
            self.valid_uncertain_dataset = CheXpertDataset(
                self.data_dir, valid_uncertain, self.concept_list,
                label_col=self.label_col, transform=self.noaug_transform,
            )
        if stage in {None, "test"}:
            test_df, test_uncertain = self._prepare_split_df(self.test_df_raw, "test")
            self.test_dataset = CheXpertDataset(
                self.data_dir, test_df, self.concept_list,
                label_col=self.label_col, transform=self.noaug_transform,
            )
            self.test_uncertain_dataset = CheXpertDataset(
                self.data_dir, test_uncertain, self.concept_list,
                label_col=self.label_col, transform=self.noaug_transform,
            )
        if stage == "predict":
            uncertain_parts = []
            for df in [self.train_df_raw, self.valid_df_raw, self.test_df_raw]:
                uncertain_parts.append(df[self._uncertain_mask(df)].copy())
            uncertain_df = pd.concat(uncertain_parts, ignore_index=True).drop_duplicates(subset=["Path"])
            self.uncertain_dataset = CheXpertDataset(
                self.data_dir, uncertain_df, self.concept_list,
                label_col=self.label_col, transform=self.noaug_transform,
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset, batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers, pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.valid_dataset, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, pin_memory=True,
        )

    def predict_dataloader(self):
        if not hasattr(self, "uncertain_dataset"):
            self.setup("predict")
        return DataLoader(
            self.uncertain_dataset, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, pin_memory=True,
        )
