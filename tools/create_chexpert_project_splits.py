import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def patient_ids(df):
    ids = df["Path"].astype(str).str.extract(r"(patient\d+)", expand=False)
    if ids.isna().any():
        bad_path = df.loc[ids.isna(), "Path"].iloc[0]
        raise ValueError(f"Could not parse patient id from Path={bad_path}")
    return ids


def stratified_patient_split(df, label_col, valid_ratio, seed, test_equals_valid=True):
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["_patient_id"] = patient_ids(df)
    labels = pd.to_numeric(df[label_col], errors="coerce")
    patient_label = labels.eq(1).groupby(df["_patient_id"]).max()

    split_by_patient = {}
    for is_positive in [False, True]:
        patients = patient_label[patient_label == is_positive].index.to_numpy()
        rng.shuffle(patients)
        n_total = len(patients)
        n_valid = int(round(n_total * valid_ratio))
        split_by_patient.update({p: "valid" for p in patients[:n_valid]})
        split_by_patient.update({p: "train" for p in patients[n_valid:]})

    split = df["_patient_id"].map(split_by_patient)
    train_df = df.loc[split == "train"].drop(columns=["_patient_id"]).copy()
    valid_df = df.loc[split == "valid"].drop(columns=["_patient_id"]).copy()
    test_df = valid_df.copy() if test_equals_valid else pd.DataFrame(columns=train_df.columns)
    return {"train": train_df, "valid": valid_df, "test": test_df}


def summarize_split(df, label_col, concepts):
    ids = patient_ids(df)
    supervised_cols = list(dict.fromkeys([label_col, *concepts]))
    values = df[supervised_cols].apply(pd.to_numeric, errors="coerce")
    uncertain = values.eq(-1).any(axis=1)
    filtered = df.loc[~uncertain].copy()
    filtered_ids = patient_ids(filtered) if len(filtered) else pd.Series([], dtype=str)
    dedup = filtered.loc[~filtered_ids.duplicated()].copy() if len(filtered) else filtered
    labels = pd.to_numeric(dedup[label_col], errors="coerce") if len(dedup) else pd.Series([], dtype=float)
    return {
        "raw_rows": int(len(df)),
        "patients": int(ids.nunique()),
        "uncertain_rows": int(uncertain.sum()),
        "after_uncertain_filter_rows": int(len(filtered)),
        "after_patient_dedup_rows": int(len(dedup)),
        "dedup_positive": int(labels.eq(1).sum()),
        "dedup_negative": int(labels.ne(1).sum()),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Create project-local CheXpert train/valid/test CSVs from public train.csv."
    )
    parser.add_argument("--source-dir", default="/data_nas/chexpert")
    parser.add_argument("--out-dir", default="Datasets/chexpert")
    parser.add_argument("--label-col", default="Pleural Effusion")
    parser.add_argument("--valid-ratio", type=float, default=0.30)
    parser.add_argument("--separate-empty-test", action="store_true", help="Write an empty test.csv instead of copying valid.csv.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    concepts = [
        "No Finding",
        "Enlarged Cardiomediastinum",
        "Cardiomegaly",
        "Lung Opacity",
        "Lung Lesion",
        "Edema",
        "Consolidation",
        "Pneumonia",
        "Atelectasis",
        "Pneumothorax",
        "Pleural Effusion",
        "Pleural Other",
        "Fracture",
        "Support Devices",
    ]

    source_csv = Path(args.source_dir) / "train.csv"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(source_csv)
    splits = stratified_patient_split(
        df,
        label_col=args.label_col,
        valid_ratio=args.valid_ratio,
        seed=args.seed,
        test_equals_valid=not args.separate_empty_test,
    )

    summary = {
        "source_csv": str(source_csv),
        "label_col": args.label_col,
        "valid_ratio": args.valid_ratio,
        "test_equals_valid": not args.separate_empty_test,
        "seed": args.seed,
        "splits": {},
    }
    for split_name, split_df in splits.items():
        split_path = out_dir / f"{split_name}.csv"
        split_df.to_csv(split_path, index=False)
        summary["splits"][split_name] = summarize_split(split_df, args.label_col, concepts)

    summary_path = out_dir / "split_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
