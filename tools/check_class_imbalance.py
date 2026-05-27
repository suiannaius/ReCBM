import argparse
import pandas as pd


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv_path",
        type=str,
        default="/data_nas/chexpert/train.csv",
        help="Path to CheXpert train.csv"
    )

    parser.add_argument(
        "--label_col",
        type=str,
        default="No Finding",
        help="Column name for No Finding label"
    )

    args = parser.parse_args()

    df = pd.read_csv(args.csv_path)

    print("=" * 80)
    print(f"CSV path: {args.csv_path}")
    print(f"Number of rows: {len(df)}")
    print("=" * 80)

    if args.label_col not in df.columns:
        print(f"[ERROR] Column '{args.label_col}' not found.")
        print("Available columns:")
        for col in df.columns:
            print(f"  - {col}")
        return

    raw = df[args.label_col]

    print(f"Label column: {args.label_col}")
    print("-" * 80)

    # ------------------------------------------------------------
    # Raw distribution: before converting NaN to class 0
    # ------------------------------------------------------------
    print("[Raw values in CSV]")
    raw_counts = raw.value_counts(dropna=False)

    total = len(raw)

    for value, count in raw_counts.items():
        if pd.isna(value):
            name = "NaN"
        else:
            name = str(value)

        print(
            f"{name:>8}: "
            f"count={count:8d}, "
            f"ratio={count / total:.6f}"
        )

    print("-" * 80)

    # ------------------------------------------------------------
    # Binary task definition
    #
    # No Finding = 1   -> class 1: normal / no finding
    # No Finding = NaN -> class 0: abnormal / has finding
    # ------------------------------------------------------------
    y = raw.fillna(0).astype(int)

    class_counts = y.value_counts().sort_index()

    print("[Binary class distribution after mapping]")
    print("Mapping:")
    print("  class 0 = NaN in No Finding column = abnormal / has finding")
    print("  class 1 = 1 in No Finding column   = normal / no finding")
    print("-" * 80)

    for cls in [0, 1]:
        count = int(class_counts.get(cls, 0))
        ratio = count / total
        print(
            f"class {cls}: "
            f"count={count:8d}, "
            f"ratio={ratio:.6f}"
        )

    print("-" * 80)

    majority_class = int(class_counts.idxmax())
    majority_count = int(class_counts.max())
    majority_ratio = majority_count / total

    print(f"total samples: {total}")
    print(f"majority class: {majority_class}")
    print(f"majority ratio: {majority_ratio:.6f}")

    print("=" * 80)


if __name__ == "__main__":
    main()