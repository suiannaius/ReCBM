import copy
import pickle
import argparse
from pathlib import Path

import numpy as np


N_CLASSES = 200
N_ATTRIBUTES = 312

# 直接来自作者 generate_new_data.py 注释中的 0-based indices
PAPER_112_INDICES = [
    1, 4, 6, 7, 10, 14, 15, 20, 21, 23, 25, 29, 30, 35, 36, 38, 40, 44, 45, 50,
    51, 53, 54, 56, 57, 59, 63, 64, 69, 70, 72, 75, 80, 84, 90, 91, 93, 99, 101,
    106, 110, 111, 116, 117, 119, 125, 126, 131, 132, 134, 145, 149, 151, 152,
    153, 157, 158, 163, 164, 168, 172, 178, 179, 181, 183, 187, 188, 193, 194,
    196, 198, 202, 203, 208, 209, 211, 212, 213, 218, 220, 221, 225, 235, 236,
    238, 239, 240, 242, 243, 244, 249, 253, 254, 259, 260, 262, 268, 274, 277,
    283, 289, 292, 293, 294, 298, 299, 304, 305, 308, 309, 310, 311
]


def create_new_dataset(out_dir: Path, field_change: str, compute_fn, datasets=("train", "val", "test"), data_dir: Path = None):
    out_dir.mkdir(parents=True, exist_ok=True)

    for dataset in datasets:
        path = data_dir / f"{dataset}.pkl"
        if not path.exists():
            continue
        data = pickle.load(open(path, "rb"))
        new_data = []
        for d in data:
            new_d = copy.deepcopy(d)
            new_value = compute_fn(d)
            if field_change in d:
                assert type(d[field_change]) == type(new_value)
            new_d[field_change] = new_value
            new_data.append(new_d)
        with open(out_dir / f"{dataset}.pkl", "wb") as f:
            pickle.dump(new_data, f)


def recompute_mask_from_train(data_dir: Path, min_class_count: int):
    data = pickle.load(open(data_dir / "train.pkl", "rb"))
    class_attr_count = np.zeros((N_CLASSES, N_ATTRIBUTES, 2), dtype=np.int64)

    for d in data:
        class_label = d["class_label"]
        certainties = d["attribute_certainty"]
        for attr_idx, a in enumerate(d["attribute_label"]):
            if a == 0 and certainties[attr_idx] == 1:  # not visible
                continue
            class_attr_count[class_label][attr_idx][a] += 1

    class_attr_min_label = np.argmin(class_attr_count, axis=2)
    class_attr_max_label = np.argmax(class_attr_count, axis=2)

    equal_count = np.where(class_attr_min_label == class_attr_max_label)
    class_attr_max_label[equal_count] = 1

    attr_class_count = np.sum(class_attr_max_label, axis=0)
    mask = np.where(attr_class_count >= min_class_count)[0]
    return mask, class_attr_max_label


def build_class_attr_from_paper_indices(data_dir: Path, mask):
    data = pickle.load(open(data_dir / "train.pkl", "rb"))
    class_attr_count = np.zeros((N_CLASSES, N_ATTRIBUTES, 2), dtype=np.int64)

    for d in data:
        class_label = d["class_label"]
        certainties = d["attribute_certainty"]
        for attr_idx, a in enumerate(d["attribute_label"]):
            if a == 0 and certainties[attr_idx] == 1:
                continue
            class_attr_count[class_label][attr_idx][a] += 1

    class_attr_min_label = np.argmin(class_attr_count, axis=2)
    class_attr_max_label = np.argmax(class_attr_count, axis=2)
    equal_count = np.where(class_attr_min_label == class_attr_max_label)
    class_attr_max_label[equal_count] = 1
    return class_attr_max_label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing base train/val/test.pkl")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for 112-concept data")
    parser.add_argument("--min_class_count", type=int, default=10)
    parser.add_argument("--keep_instance_data", action="store_true")
    parser.add_argument("--recompute_from_train", action="store_true",
                        help="If set, recompute mask from current train.pkl exactly using get_class_attributes_data logic. "
                             "Default is false: use paper's published 112 indices for comparison.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)

    if args.recompute_from_train:
        mask, class_attr_max_label = recompute_mask_from_train(data_dir, args.min_class_count)
    else:
        mask = np.array(PAPER_112_INDICES, dtype=np.int64)
        class_attr_max_label = build_class_attr_from_paper_indices(data_dir, mask)

    class_attr_label_masked = class_attr_max_label[:, mask]

    if args.keep_instance_data:
        collapse_fn = lambda d: list(np.array(d["attribute_label"])[mask].astype(np.float32))
    else:
        collapse_fn = lambda d: list(class_attr_label_masked[d["class_label"], :].astype(np.float32))

    create_new_dataset(
        out_dir=out_dir,
        field_change="attribute_label",
        compute_fn=collapse_fn,
        data_dir=data_dir,
    )

    concept_path = data_dir / "concept_names.txt"
    if concept_path.exists():
        with open(concept_path, "r", encoding="utf-8") as f:
            all_names = [line.strip() for line in f if line.strip()]
        kept_names = [all_names[i] for i in mask]
        with open(out_dir / "concept_names.txt", "w", encoding="utf-8") as f:
            for name in kept_names:
                f.write(name + "\n")

    class_path = data_dir / "class_names.txt"
    if class_path.exists():
        with open(class_path, "r", encoding="utf-8") as f:
            class_names = f.read()
        with open(out_dir / "class_names.txt", "w", encoding="utf-8") as f:
            f.write(class_names)

    with open(out_dir / "selected_concept_indices.txt", "w", encoding="utf-8") as f:
        for i in mask:
            f.write(str(int(i)) + "\n")

    print(f"num selected concepts = {len(mask)}")
    print(f"indices = {mask.tolist()}")
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()