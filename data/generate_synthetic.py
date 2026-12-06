import argparse
import json
from pathlib import Path

import numpy as np
import torch


CONCEPT_NAMES = [
    "Password verified",
    "Multi-Factor Authentication verified",
    "Registered device",
    "New device",
    "Usual location",
    "Anomalous location",
    "Failed attempts reach threshold",
    "Account locked",
    "Login succeeds",
    "Administrator account",
    "Administrator operation",
    "Login blocked by policy",
]

CLASS_NAMES = [
    "Normal access",
    "Credential anomaly",
    "Device or location anomaly",
    "Policy block or privilege risk",
]

IMP_RELATIONS = [
    (8, 0),   # Login succeeds -> Password verified
    (8, 1),   # Login succeeds -> Multi-Factor Authentication verified
    (6, 7),   # Failed attempts reach threshold -> Account locked
    (7, 11),  # Account locked -> Login blocked by policy
    (10, 9),  # Administrator operation -> Administrator account
]

EXC_RELATIONS = [
    (2, 3),   # Registered device excludes New device
    (4, 5),   # Usual location excludes Anomalous location
    (7, 8),   # Account locked excludes Login succeeds
    (11, 8),  # Login blocked by policy excludes Login succeeds
]

CO_RELATIONS = [
    (0, 1),   # Password verified <-> Multi-Factor Authentication verified
    (2, 4),   # Registered device <-> Usual location
    (3, 5),   # New device <-> Anomalous location
    (6, 7),   # Failed attempts reach threshold <-> Account locked
    (9, 10),  # Administrator account <-> Administrator operation
]


def build_ground_truth_A():
    n = len(CONCEPT_NAMES)
    A_co = torch.zeros(n, n)
    A_imp = torch.zeros(n, n)
    A_exc = torch.zeros(n, n)
    for i, j in CO_RELATIONS:
        A_co[i, j] = 1.0
        A_co[j, i] = 1.0
    for i, j in IMP_RELATIONS:
        A_imp[i, j] = 1.0
    for i, j in EXC_RELATIONS:
        A_exc[i, j] = 1.0
        A_exc[j, i] = 1.0
    return A_co, A_imp, A_exc


def base_probabilities(label):
    p = np.full(len(CONCEPT_NAMES), 0.04, dtype=np.float32)
    if label == 0:  # Normal access: successful login, registered device, usual location
        p[[0, 1, 2, 4, 8]] = [0.98, 0.96, 0.92, 0.90, 0.94]
        p[[3, 5, 6, 7, 10, 11]] = [0.02, 0.02, 0.01, 0.01, 0.02, 0.01]
        p[9] = 0.06
    elif label == 1:  # Credential anomaly: failed attempts, account lock, and policy block dominate
        p[[6, 7, 11]] = [0.96, 0.94, 0.92]
        p[[0, 1, 8]] = [0.35, 0.08, 0.01]
        p[[2, 4]] = [0.48, 0.44]
        p[[3, 5, 9, 10]] = [0.08, 0.08, 0.03, 0.02]
    elif label == 2:  # Device or location anomaly: new device and anomalous location, possibly authenticated
        p[[3, 5, 0, 1, 8]] = [0.94, 0.92, 0.92, 0.88, 0.78]
        p[[2, 4, 6, 7, 9, 10, 11]] = [0.02, 0.02, 0.04, 0.02, 0.03, 0.02, 0.03]
    else:  # Policy block or privilege risk: administrator account and operation dominate
        p[[9, 10, 11]] = [0.96, 0.90, 0.82]
        p[[0, 1]] = [0.62, 0.56]
        p[[6, 7, 8]] = [0.04, 0.03, 0.01]
        p[[3, 5, 2, 4]] = [0.18, 0.16, 0.16, 0.14]
    return p

def apply_probabilistic_cooccurrence(c, rng):
    for i, j in CO_RELATIONS:
        if c[i] == 1 and c[j] == 0 and rng.random() < 0.85:
            c[j] = 1
        if c[j] == 1 and c[i] == 0 and rng.random() < 0.85:
            c[i] = 1


def apply_implications(c):
    changed = True
    while changed:
        changed = False
        for source, target in IMP_RELATIONS:
            if c[source] == 1 and c[target] == 0:
                c[target] = 1
                changed = True


def apply_exclusions(c, label, rng):
    if c[2] == 1 and c[3] == 1:
        keep_new = label == 2 or (label != 0 and rng.random() < 0.35)
        c[2], c[3] = (0, 1) if keep_new else (1, 0)
    if c[4] == 1 and c[5] == 1:
        keep_anomaly = label == 2 or (label != 0 and rng.random() < 0.35)
        c[4], c[5] = (0, 1) if keep_anomaly else (1, 0)
    if c[7] == 1:
        c[8] = 0
    if c[11] == 1:
        c[8] = 0


def sample_concepts(label, rng):
    c = (rng.random(len(CONCEPT_NAMES)) < base_probabilities(label)).astype(np.float32)
    apply_probabilistic_cooccurrence(c, rng)
    apply_implications(c)
    apply_exclusions(c, label, rng)
    apply_implications(c)
    apply_exclusions(c, label, rng)
    return c


def generate_split(n_samples, rng, W, scenario_embeddings, noise_sigma):
    labels = rng.integers(0, len(CLASS_NAMES), size=n_samples, endpoint=False)
    concepts = np.stack([sample_concepts(int(y), rng) for y in labels]).astype(np.float32)
    noise = rng.normal(0.0, noise_sigma, size=(n_samples, W.shape[0])).astype(np.float32)
    x = concepts @ W.T + scenario_embeddings[labels] + noise
    x = ((x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-6)).astype(np.float32)
    return {
        "x": torch.from_numpy(x),
        "y": torch.from_numpy(labels.astype(np.int64)),
        "c": torch.from_numpy(concepts),
    }


def relation_stats(c):
    c = c.float()
    stats = {}
    for source, target in IMP_RELATIONS:
        denom = c[:, source].sum().clamp_min(1.0)
        violation = ((c[:, source] == 1) & (c[:, target] == 0)).float().sum() / denom
        stats[f"imp_{source}_to_{target}_violation"] = float(violation.item())
    for i, j in EXC_RELATIONS:
        stats[f"exc_{i}_{j}_violation"] = float(((c[:, i] == 1) & (c[:, j] == 1)).float().mean().item())
    for i, j in CO_RELATIONS:
        if c[:, i].std() > 0 and c[:, j].std() > 0:
            corr = torch.corrcoef(torch.stack([c[:, i], c[:, j]]))[0, 1]
            stats[f"co_{i}_{j}_corr"] = float(corr.item())
        else:
            stats[f"co_{i}_{j}_corr"] = None
    return stats


def save_names(path, names):
    with open(path, "w", encoding="utf-8") as f:
        for name in names:
            f.write(name + "\n")


def main():
    parser = argparse.ArgumentParser("Generate the vector synthetic CBM dataset.")
    parser.add_argument("--out_dir", type=str, default="./Datasets/synthetic")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-size", type=int, default=12000)
    parser.add_argument("--valid-size", type=int, default=3000)
    parser.add_argument("--test-size", type=int, default=3000)
    parser.add_argument("--input-dim", type=int, default=32)
    parser.add_argument("--noise-sigma", type=float, default=0.35)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    W = rng.normal(0.0, 1.0, size=(args.input_dim, len(CONCEPT_NAMES))).astype(np.float32)
    scenario_embeddings = rng.normal(0.0, 0.35, size=(len(CLASS_NAMES), args.input_dim)).astype(np.float32)

    splits = {
        "train": generate_split(args.train_size, rng, W, scenario_embeddings, args.noise_sigma),
        "valid": generate_split(args.valid_size, rng, W, scenario_embeddings, args.noise_sigma),
        "test": generate_split(args.test_size, rng, W, scenario_embeddings, args.noise_sigma),
    }
    for split, payload in splits.items():
        torch.save(payload, out_dir / f"{split}.pt")

    A_co, A_imp, A_exc = build_ground_truth_A()
    torch.save(
        {
            "A_co": A_co,
            "A_imp": A_imp,
            "A_exc": A_exc,
            "concept_names": CONCEPT_NAMES,
            "class_names": CLASS_NAMES,
            "imp_relations": IMP_RELATIONS,
            "exc_relations": EXC_RELATIONS,
            "co_relations": CO_RELATIONS,
        },
        out_dir / "ground_truth_A.pt",
    )
    np.save(out_dir / "feature_weight_matrix.npy", W)
    np.save(out_dir / "scenario_embeddings.npy", scenario_embeddings)
    save_names(out_dir / "concept_names.txt", CONCEPT_NAMES)
    save_names(out_dir / "class_names.txt", CLASS_NAMES)

    metadata = {
        "dataset": "synthetic",
        "seed": args.seed,
        "input_dim": args.input_dim,
        "noise_sigma": args.noise_sigma,
        "sizes": {k: int(v["y"].numel()) for k, v in splits.items()},
        "concept_names": CONCEPT_NAMES,
        "class_names": CLASS_NAMES,
        "imp_relations": IMP_RELATIONS,
        "exc_relations": EXC_RELATIONS,
        "co_relations": CO_RELATIONS,
        "relation_stats": {k: relation_stats(v["c"]) for k, v in splits.items()},
        "class_counts": {k: torch.bincount(v["y"], minlength=len(CLASS_NAMES)).tolist() for k, v in splits.items()},
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    pass
    for split, payload in splits.items():
        pass


if __name__ == "__main__":
    main()
