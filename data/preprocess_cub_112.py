import os
import random
import pickle
import argparse
from pathlib import Path
from collections import defaultdict


def resolve_existing_path(cub_root: Path, candidates):
    for rel in candidates:
        p = cub_root / rel
        if p.exists():
            return p
    raise FileNotFoundError(
        "None of these files exist under {}:\n{}".format(
            cub_root, "\n".join(str(cub_root / x) for x in candidates)
        )
    )


def resolve_cub_files(cub_root: Path):
    return {
        "images_txt": resolve_existing_path(cub_root, ["images.txt"]),
        "train_test_split_txt": resolve_existing_path(cub_root, ["train_test_split.txt"]),
        "classes_txt": resolve_existing_path(cub_root, ["classes.txt"]),
        "image_attribute_labels_txt": resolve_existing_path(cub_root, [
            "attributes/image_attribute_labels.txt",
            "image_attribute_labels.txt",
        ]),
        "attributes_txt": resolve_existing_path(cub_root, [
            "attributes/attributes.txt",
            "attributes.txt",
        ]),
    }


def build_uncertainty_map():
    # 与 CBM data_processing.py 一致
    # 1 = not visible, 2 = guessing, 3 = probably, 4 = definitely
    return {
        1: {1: 0.0, 2: 0.5, 3: 0.75, 4: 1.0},
        0: {1: 0.0, 2: 0.5, 3: 0.25, 4: 0.0},
    }


def read_class_names(path: Path):
    class_names = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            _, cls_name = line.strip().split()
            class_names.append(cls_name)
    return class_names


def read_concept_names(path: Path):
    concept_names = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            _, attr_name = line.strip().split()
            concept_names.append(attr_name)
    return concept_names


def extract_data(cub_root: Path, val_ratio: float = 0.2, seed=None):
    files = resolve_cub_files(cub_root)

    data_path = cub_root / "images"

    path_to_id_map = {}
    with open(files["images_txt"], "r", encoding="utf-8") as f:
        for line in f:
            idx, rel_path = line.strip().split()
            path_to_id_map[str((data_path / rel_path).resolve())] = int(idx)

    attribute_labels_all = defaultdict(list)
    attribute_certainties_all = defaultdict(list)
    attribute_uncertain_labels_all = defaultdict(list)

    uncertainty_map = build_uncertainty_map()
    with open(files["image_attribute_labels_txt"], "r", encoding="utf-8") as f:
        for line in f:
            items = line.strip().split()
            file_idx, attribute_idx, attribute_label, attribute_certainty = items[:4]
            attribute_label = int(attribute_label)
            attribute_certainty = int(attribute_certainty)
            uncertain_label = uncertainty_map[attribute_label][attribute_certainty]

            file_idx = int(file_idx)
            attribute_labels_all[file_idx].append(attribute_label)
            attribute_certainties_all[file_idx].append(attribute_certainty)
            attribute_uncertain_labels_all[file_idx].append(uncertain_label)

    is_train_test = {}
    with open(files["train_test_split_txt"], "r", encoding="utf-8") as f:
        for line in f:
            idx, is_train = line.strip().split()
            is_train_test[int(idx)] = int(is_train)

    train_val_data, test_data = [], []

    folder_list = [f for f in os.listdir(data_path) if (data_path / f).is_dir()]
    folder_list.sort()  # 与作者一致：按文件夹名排序，class_label = enumerate 后的索引

    for i, folder in enumerate(folder_list):
        folder_path = data_path / folder
        classfile_list = [
            cf for cf in os.listdir(folder_path)
            if (folder_path / cf).is_file() and not cf.startswith(".")
        ]
        # 作者原代码没有 sort 这一行，这里保持不排序
        for cf in classfile_list:
            img_path = str((folder_path / cf).resolve())
            img_id = path_to_id_map[img_path]
            metadata = {
                "id": img_id,
                "img_path": img_path,
                "class_label": i,
                "attribute_label": attribute_labels_all[img_id],
                "attribute_certainty": attribute_certainties_all[img_id],
                "uncertain_attribute_label": attribute_uncertain_labels_all[img_id],
            }
            if is_train_test[img_id]:
                train_val_data.append(metadata)
            else:
                test_data.append(metadata)

    if seed is not None:
        random.seed(seed)
    random.shuffle(train_val_data)

    split = int(val_ratio * len(train_val_data))
    train_data = train_val_data[split:]
    val_data = train_val_data[:split]

    concept_names = read_concept_names(files["attributes_txt"])
    class_names = read_class_names(files["classes_txt"])

    return train_data, val_data, test_data, concept_names, class_names


def save_pickle(obj, path: Path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cub_root", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=None,
                        help="Default None to match author's unseeded shuffle; set an int only if you want reproducibility.")
    args = parser.parse_args()

    cub_root = Path(args.cub_root)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    train_data, val_data, test_data, concept_names, class_names = extract_data(
        cub_root=cub_root,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    save_pickle(train_data, save_dir / "train.pkl")
    save_pickle(val_data, save_dir / "val.pkl")
    save_pickle(test_data, save_dir / "test.pkl")

    with open(save_dir / "concept_names.txt", "w", encoding="utf-8") as f:
        for x in concept_names:
            f.write(x + "\n")

    with open(save_dir / "class_names.txt", "w", encoding="utf-8") as f:
        for x in class_names:
            f.write(x + "\n")

    print(f"train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")
    print(f"saved to {save_dir}")


if __name__ == "__main__":
    main()