import os
import random
import pickle
import argparse
from pathlib import Path
from collections import defaultdict

import pandas as pd


def build_uncertainty_map():
    # 与 CBM 仓库保持一致
    # 1 = not visible, 2 = guessing, 3 = probably, 4 = definitely
    return {
        1: {1: 0.0, 2: 0.5, 3: 0.75, 4: 1.0},
        0: {1: 0.0, 2: 0.5, 3: 0.25, 4: 0.0},
    }


def read_images_txt(cub_root: Path):
    path_to_id = {}
    id_to_relpath = {}
    with open(cub_root / "images.txt", "r", encoding="utf-8") as f:
        for line in f:
            idx, rel_path = line.strip().split()
            idx = int(idx)
            id_to_relpath[idx] = rel_path
            path_to_id[rel_path] = idx
    return path_to_id, id_to_relpath


def read_class_labels(cub_root: Path):
    id_to_class = {}
    with open(cub_root / "image_class_labels.txt", "r", encoding="utf-8") as f:
        for line in f:
            idx, cls = line.strip().split()
            id_to_class[int(idx)] = int(cls) - 1  # 转成 0-based
    return id_to_class


def read_train_test_split(cub_root: Path):
    id_to_is_train = {}
    with open(cub_root / "train_test_split.txt", "r", encoding="utf-8") as f:
        for line in f:
            idx, is_train = line.strip().split()
            id_to_is_train[int(idx)] = int(is_train)
    return id_to_is_train


def read_class_names(cub_root: Path):
    class_names = []
    with open(cub_root / "classes.txt", "r", encoding="utf-8") as f:
        for line in f:
            _, cls_name = line.strip().split()
            class_names.append(cls_name)
    return class_names


def read_concept_names(cub_root: Path):
    concept_names = []
    with open(cub_root / "attributes" / "attributes.txt", "r", encoding="utf-8") as f:
        for line in f:
            _, attr_name = line.strip().split()
            concept_names.append(attr_name)
    return concept_names


def read_image_attributes(cub_root: Path):
    """
    官方文件每行：
    image_id attribute_id is_present certainty_id time
    """
    uncertainty_map = build_uncertainty_map()

    attr_labels = defaultdict(list)
    attr_certainties = defaultdict(list)
    attr_uncertain = defaultdict(list)

    with open(cub_root / "attributes" / "image_attribute_labels.txt", "r", encoding="utf-8") as f:
        for line in f:
            items = line.strip().split()
            image_id = int(items[0])
            attribute_id = int(items[1])  # 这里不直接用，但文件默认已按 attribute_id 顺序组织
            attribute_label = int(items[2])
            attribute_certainty = int(items[3])

            uncertain_label = uncertainty_map[attribute_label][attribute_certainty]

            attr_labels[image_id].append(attribute_label)
            attr_certainties[image_id].append(attribute_certainty)
            attr_uncertain[image_id].append(uncertain_label)

    return attr_labels, attr_certainties, attr_uncertain


def build_metadata(cub_root: Path):
    _, id_to_relpath = read_images_txt(cub_root)
    id_to_class = read_class_labels(cub_root)
    id_to_is_train = read_train_test_split(cub_root)
    attr_labels, attr_certainties, attr_uncertain = read_image_attributes(cub_root)

    all_data = []
    for image_id, rel_path in id_to_relpath.items():
        full_img_path = str((cub_root / "images" / rel_path).resolve())
        metadata = {
            "id": image_id,
            "img_path": full_img_path,
            "class_label": id_to_class[image_id],
            "attribute_label": attr_labels[image_id],
            "attribute_certainty": attr_certainties[image_id],
            "uncertain_attribute_label": attr_uncertain[image_id],
            "is_train": id_to_is_train[image_id],
        }
        all_data.append(metadata)

    return all_data


def split_train_val_test(all_data, val_ratio=0.2, seed=42):
    """
    按类别分层，从官方 train 中再切 val。
    """
    rng = random.Random(seed)

    official_train = [x for x in all_data if x["is_train"] == 1]
    official_test = [x for x in all_data if x["is_train"] == 0]

    by_class = defaultdict(list)
    for item in official_train:
        by_class[item["class_label"]].append(item)

    train_data, val_data = [], []
    for cls, items in by_class.items():
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_ratio)))
        val_data.extend(items[:n_val])
        train_data.extend(items[n_val:])

    return train_data, val_data, official_test


def save_pickle(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def main():
    parser = argparse.ArgumentParser(description="Preprocess official CUB_200_2011 for EGCBM")
    parser.add_argument("--cub_root", type=str, required=True, help="Path to official CUB_200_2011")
    parser.add_argument("--save_dir", type=str, required=True, help="Where to save train/val/test.pkl")
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cub_root = Path(args.cub_root)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    all_data = build_metadata(cub_root)
    train_data, val_data, test_data = split_train_val_test(
        all_data, val_ratio=args.val_ratio, seed=args.seed
    )

    save_pickle(train_data, save_dir / "train.pkl")
    save_pickle(val_data, save_dir / "val.pkl")
    save_pickle(test_data, save_dir / "test.pkl")

    concept_names = read_concept_names(cub_root)
    class_names = read_class_names(cub_root)

    with open(save_dir / "concept_names.txt", "w", encoding="utf-8") as f:
        for x in concept_names:
            f.write(x + "\n")

    with open(save_dir / "class_names.txt", "w", encoding="utf-8") as f:
        for x in class_names:
            f.write(x + "\n")

    print(f"Saved train.pkl: {len(train_data)} samples")
    print(f"Saved val.pkl:   {len(val_data)} samples")
    print(f"Saved test.pkl:  {len(test_data)} samples")
    print(f"Saved metadata to: {save_dir}")


if __name__ == "__main__":
    main()