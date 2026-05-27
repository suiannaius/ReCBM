import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[1]
EXCEL_PATH = ROOT / "experimental_results.xlsx"
FIGURE_ROOT = ROOT / "figures"
TSV_ROOTS = [
    ROOT / "eval_results",
    ROOT / "comparison_experiments" / "eval_results",
    ROOT / "comparison_experiments" / "outputs",
]
PLOT_DATASETS = ("skin", "wbc", "chexpert")

COLUMNS = {
    1: "ratio",
    2: "y_raw_h1_acc",
    3: "y_raw_corrupted_h1_acc",
    4: "y_raw_corrupted_refined_h1_acc",
    5: "y_raw_corrupted_refined_h2_acc",
    6: "y_raw_refined_h2_acc",
    7: "c_raw_acc",
    8: "c_raw_corrupted_acc",
    9: "c_raw_corrupted_refined_acc",
    10: "c_raw_refined_acc",
    11: "c_raw_f1",
    12: "c_raw_corrupted_f1",
    13: "c_raw_corrupted_refined_f1",
    14: "c_raw_refined_f1",
}

COMPARISON_COLUMNS = {
    2: "ratio",
    3: "y_raw_h1_acc",
    4: "y_raw_corrupted_h1_acc",
    5: "y_raw_corrupted_refined_h1_acc",
    6: "y_raw_corrupted_refined_h2_acc",
    7: "y_raw_refined_h2_acc",
    8: "c_raw_acc",
    9: "c_raw_corrupted_acc",
    10: "c_raw_corrupted_refined_acc",
    11: "c_raw_refined_acc",
    12: "c_raw_f1",
    13: "c_raw_corrupted_f1",
    14: "c_raw_corrupted_refined_f1",
    15: "c_raw_refined_f1",
}

DATASET_LABEL_RE = re.compile(r"^(?P<dataset>[^\n]+)(?:\n\((?P<exp>[^)]+)\))?$")
MISSING_SECTION_RE = re.compile(r"missing value\s*=\s*(?P<value>[0-9.]+)")


def parse_dataset_label(value):
    if not isinstance(value, str):
        return None
    label = value.strip()
    if not label or label.lower().startswith("dataset"):
        return None
    match = DATASET_LABEL_RE.match(label)
    if not match:
        return None
    return {
        "dataset": match.group("dataset").strip(),
        "exp_name": (match.group("exp") or "").strip(),
    }


def parse_flip_sheet(path):
    raw = pd.read_excel(path, sheet_name="Flip", header=0)
    records = []
    current_dataset = None
    for _, row in raw.iterrows():
        parsed_label = parse_dataset_label(row.iloc[0])
        if parsed_label:
            current_dataset = parsed_label
        ratio = pd.to_numeric(row.iloc[1], errors="coerce")
        if current_dataset is None or pd.isna(ratio):
            continue
        record = {
            **current_dataset,
            "corruption_type": "flip",
            "flip_mode": "inverse",
            "missing_value": np.nan,
            "ratio": float(ratio),
        }
        for col_idx, name in COLUMNS.items():
            record[name] = pd.to_numeric(row.iloc[col_idx], errors="coerce")
        records.append(record)
    return pd.DataFrame(records)


def parse_missing_sheet(path):
    raw = pd.read_excel(path, sheet_name="Missing", header=0)
    records = []
    current_dataset = None
    current_missing_value = 0.0
    for _, row in raw.iterrows():
        first_cell = row.iloc[0]
        if isinstance(first_cell, str):
            section = MISSING_SECTION_RE.search(first_cell)
            if section:
                current_missing_value = float(section.group("value"))
                current_dataset = None
                continue
        parsed_label = parse_dataset_label(first_cell)
        if parsed_label:
            current_dataset = parsed_label
        ratio = pd.to_numeric(row.iloc[1], errors="coerce")
        if current_dataset is None or pd.isna(ratio):
            continue
        record = {
            **current_dataset,
            "corruption_type": "missing",
            "missing_value": current_missing_value,
            "ratio": float(ratio),
        }
        for col_idx, name in COLUMNS.items():
            record[name] = pd.to_numeric(row.iloc[col_idx], errors="coerce")
        records.append(record)
    return pd.DataFrame(records)


def parse_model_name(value):
    if not isinstance(value, str):
        return None
    model = value.strip()
    if not model or model.lower() == "model":
        return None
    return model


def model_base_name(model):
    return model.replace(" + r", "").replace("+ r", "").strip()


def parse_comparison_flip_sheet(path):
    raw = pd.read_excel(path, sheet_name="Comparison-Flip", header=0)
    records = []
    current_dataset = None
    current_model = None

    for _, row in raw.iterrows():
        parsed_label = parse_dataset_label(row.iloc[0])
        if parsed_label:
            current_dataset = parsed_label["dataset"]

        parsed_model = parse_model_name(row.iloc[1])
        if parsed_model:
            current_model = parsed_model

        ratio = pd.to_numeric(row.iloc[2], errors="coerce")
        if current_dataset is None or current_model is None or pd.isna(ratio):
            continue

        record = {
            "dataset": current_dataset,
            "model": model_base_name(current_model),
            "model_full": current_model,
            "corruption_type": "flip",
            "flip_mode": "inverse",
            "missing_value": np.nan,
            "ratio": float(ratio),
        }
        for col_idx, name in COMPARISON_COLUMNS.items():
            record[name] = pd.to_numeric(row.iloc[col_idx], errors="coerce")
        records.append(record)

    return pd.DataFrame(records)


def parse_comparison_missing_sheet(path):
    raw = pd.read_excel(path, sheet_name="Comparison-Missing", header=0)
    records = []
    current_dataset = None
    current_model = None
    current_missing_value = 0.0

    for _, row in raw.iterrows():
        first_cell = row.iloc[0]
        if isinstance(first_cell, str):
            section = MISSING_SECTION_RE.search(first_cell)
            if section:
                current_missing_value = float(section.group("value"))
                current_dataset = None
                current_model = None
                continue

        parsed_label = parse_dataset_label(first_cell)
        if parsed_label:
            current_dataset = parsed_label["dataset"]

        parsed_model = parse_model_name(row.iloc[1])
        if parsed_model:
            current_model = parsed_model

        ratio = pd.to_numeric(row.iloc[2], errors="coerce")
        if current_dataset is None or current_model is None or pd.isna(ratio):
            continue

        record = {
            "dataset": current_dataset,
            "model": model_base_name(current_model),
            "model_full": current_model,
            "corruption_type": "missing",
            "missing_value": current_missing_value,
            "ratio": float(ratio),
        }
        for col_idx, name in COMPARISON_COLUMNS.items():
            record[name] = pd.to_numeric(row.iloc[col_idx], errors="coerce")
        records.append(record)

    return pd.DataFrame(records)


def add_derived_metrics(df):
    df = df.copy()
    df["task_gain_refinement_h1"] = df["y_raw_corrupted_refined_h1_acc"] - df["y_raw_corrupted_h1_acc"]
    df["task_gain_full_pipeline"] = df["y_raw_corrupted_refined_h2_acc"] - df["y_raw_corrupted_h1_acc"]
    df["concept_f1_gain"] = df["c_raw_corrupted_refined_f1"] - df["c_raw_corrupted_f1"]
    df["relative_task_recovery_full"] = (
        df["y_raw_corrupted_refined_h2_acc"] - df["y_raw_corrupted_h1_acc"]
    ) / (df["y_raw_refined_h2_acc"] - df["y_raw_corrupted_h1_acc"]).replace(0, np.nan)
    df["relative_concept_recovery"] = (
        df["c_raw_corrupted_refined_f1"] - df["c_raw_corrupted_f1"]
    ) / (df["c_raw_refined_f1"] - df["c_raw_corrupted_f1"]).replace(0, np.nan)
    return df


def normalize_dataset_name(value):
    value = str(value).strip().lower()
    aliases = {
        "skincon": "skin",
        "wbcatt": "wbc",
    }
    return aliases.get(value, value)


def infer_dataset_from_result_group(value):
    value = normalize_dataset_name(value)
    if value in PLOT_DATASETS:
        return value
    prefix = value.split("_", 1)[0]
    return normalize_dataset_name(prefix)


def parse_tsv_metadata(path):
    parts = path.parts
    if "outputs" in parts and "relation_plugin" in parts:
        outputs_idx = parts.index("outputs")
        dataset = normalize_dataset_name(parts[outputs_idx + 1])
        model = parts[outputs_idx + 2]
        exp_name = path.parent.name
        experiment_name = path.parent.name
        mapping = {
            "hard_flip": "flip",
            "invert_flip": "flip",
            "missing": "missing",
            "intervention_concept": "intervention_concept",
            "intervention_uncertainty": "intervention_uncertainty",
            "recovery_concept": "recovery_concept",
            "recovery_uncertainty": "recovery_uncertainty",
        }
        corruption_type = mapping.get(experiment_name)
        if corruption_type is None:
            return None
        return {
            "dataset": dataset,
            "exp_name": exp_name,
            "model": model,
            "model_full": model,
            "is_comparison": True,
            "corruption_type": corruption_type,
            "flip_mode": ("hard" if experiment_name == "hard_flip" else "invert") if corruption_type == "flip" else np.nan,
            "correct_only": False,
            "missing_value": 0.5 if corruption_type == "missing" else np.nan,
        }

    result_group = path.parent.name
    exp_name = result_group
    dataset = infer_dataset_from_result_group(result_group)
    is_comparison = "comparison_experiments" in parts
    name = path.name
    if "intervention_recovery_concept" in name:
        corruption_type = "recovery_concept"
    elif "intervention_recovery_uncertainty" in name:
        corruption_type = "recovery_uncertainty"
    elif "intervention_concept" in name:
        corruption_type = "intervention_concept"
    elif "intervention_uncertainty" in name:
        corruption_type = "intervention_uncertainty"
    elif "random_flip" in name:
        corruption_type = "flip"
    elif "concept_missing" in name or "missing" in name:
        corruption_type = "missing"
    else:
        return None

    model = None
    missing_value = 0.5 if corruption_type == "missing" else np.nan
    flip_mode = np.nan
    correct_only = False
    if is_comparison:
        if corruption_type == "flip":
            match = re.match(
                r"eval_random_flip(?:_(?P<mode>hard|swap_side))?(?:_(?P<correct>correct_only))?_(?P<model>.+?)_sweep_table\.tsv$",
                name,
            )
            if match:
                model = match.group("model")
                flip_mode = match.group("mode") or "inverse"
                correct_only = match.group("correct") is not None
        else:
            match = re.match(
                r"eval_concept_missing_(?:(?P<missing>[0-9]+)_)?(?P<model>.+?)_sweep_table\.tsv$",
                name,
            )
            if match:
                model = match.group("model")
                missing_tag = match.group("missing")
                if missing_tag is not None:
                    if missing_tag.startswith("0") and len(missing_tag) > 1:
                        missing_value = float(f"0.{missing_tag[1:]}")
                    else:
                        missing_value = float(missing_tag)
    elif corruption_type == "missing":
        match = re.match(r"concept_missing(?:_(?P<missing>[0-9]+))?_sweep_table\.tsv$", name)
        if match:
            missing_tag = match.group("missing")
            if missing_tag is not None:
                if missing_tag.startswith("0") and len(missing_tag) > 1:
                    missing_value = float(f"0.{missing_tag[1:]}")
                else:
                    missing_value = float(missing_tag)

    if corruption_type == "flip" and not is_comparison:
        if "random_flip_hard" in name:
            flip_mode = "hard"
        elif "random_flip_swap_side" in name:
            flip_mode = "swap_side"
        else:
            flip_mode = "inverse"
        correct_only = "correct_only" in name

    return {
        "dataset": dataset,
        "exp_name": exp_name,
        "model": model,
        "model_full": model,
        "is_comparison": is_comparison,
        "corruption_type": corruption_type,
        "flip_mode": flip_mode,
        "correct_only": correct_only,
        "missing_value": missing_value,
    }


def standardize_tsv_columns(df):
    rename_map = {
        "y_raw_missing_h1_acc": "y_raw_corrupted_h1_acc",
        "y_raw_missing_refined_h1_acc": "y_raw_corrupted_refined_h1_acc",
        "y_raw_missing_refined_h2_acc": "y_raw_corrupted_refined_h2_acc",
        "c_raw_missing_acc": "c_raw_corrupted_acc",
        "c_raw_missing_refined_acc": "c_raw_corrupted_refined_acc",
        "c_raw_missing_f1": "c_raw_corrupted_f1",
        "c_raw_missing_refined_f1": "c_raw_corrupted_refined_f1",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    compatibility_aliases = {
        "y_raw_corrupted_refined_h1_acc": "y_raw_corrupted_refined_h2_acc",
        "y_raw_refined_h1_acc": "y_raw_refined_h2_acc",
        "y_raw_intervene_on_c_refined_h1_acc": "y_raw_intervene_on_c_refined_h2_acc",
        "y_raw_intervene_on_u_refined_h1_acc": "y_raw_intervene_on_u_refined_h2_acc",
    }
    for source, target in compatibility_aliases.items():
        if source in df.columns and target not in df.columns:
            df[target] = df[source]
    for col in df.columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        if not converted.isna().all():
            df[col] = converted
    return df


def load_tsv_results(tsv_roots=TSV_ROOTS):
    records = []
    for root in tsv_roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*_sweep_table.tsv")):
            meta = parse_tsv_metadata(path)
            if meta is None:
                continue
            df = pd.read_csv(path, sep="\t")
            df = standardize_tsv_columns(df)
            for key, value in meta.items():
                if key != "is_comparison":
                    df[key] = value
            df["source_path"] = str(path.relative_to(ROOT))
            records.append(df)
    if not records:
        raise FileNotFoundError(
            "No TSV sweep tables found under: "
            + ", ".join(str(p.relative_to(ROOT)) for p in tsv_roots)
        )
    return add_derived_metrics(pd.concat(records, ignore_index=True))


def load_results(path=EXCEL_PATH):
    return load_tsv_results()


def load_comparison_results(path=EXCEL_PATH):
    results = load_tsv_results()
    return results[results["model"].notna()].reset_index(drop=True)


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
    "axes.unicode_minus": False,
})

COL_CORRUPTED = "#4D4D4D"
COL_REF_H1 = "#0072B2"
COL_REF_H2 = "#D55E00"
COL_CLEAN = "#9E9E9E"
COL_CONCEPT = "#009E73"
COL_BASE_BAR = "#9E9E9E"
COL_RELATION_BAR = "#7FCDBB"
COL_RECBM_H1_BAR = "#0072B2"
COL_RECBM_H2_BAR = "#D55E00"
COL_FILL = "#6BAED6"
LINE_WIDTH = 1.05
MAIN_LINE_WIDTH = 1.15
MARKER_SIZE = 3.0
CLEAN_LINE_WIDTH = 0.85


def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def set_common_axis_style(ax):
    despine(ax)
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.55)
    ax.tick_params(length=3, width=0.8, pad=2)
    ax.xaxis.labelpad = 2
    ax.yaxis.labelpad = 2


def add_panel_legend(ax, ncol=1):
    ax.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.20),
        ncol=ncol,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=0.8,
        borderaxespad=0.0,
        labelspacing=0.35,
    )


def ratio_label(value):
    text = f"{float(value):.1f}"
    return text.rstrip("0").rstrip(".")


def file_value_label(value):
    return str(value).replace(".", "")


def y_min_for(*series):
    min_value = min(float(np.nanmin(s)) for s in series)
    return max(0.0, min_value - 0.08)


def zoomed_ylim_for(*series, min_span=0.002, pad_ratio=0.25):
    values = np.concatenate([np.asarray(s, dtype=float).reshape(-1) for s in series])
    values = values[~np.isnan(values)]
    min_value = float(values.min())
    max_value = float(values.max())
    span = max(max_value - min_value, min_span)
    pad = span * pad_ratio
    return max(0.0, min_value - pad), min(1.03, max_value + pad)


EXPERIMENT_PREFIX = {
    "flip": "A.",
    "missing": "B.",
    "intervention_concept": "C.",
    "intervention_uncertainty": "D.",
    "recovery_concept": "E.",
    "recovery_uncertainty": "F.",
}

EXPERIMENT_LABEL = {
    "flip": "Hard flip",
    "missing": "Missing concepts",
    "intervention_concept": "Concept intervention",
    "intervention_uncertainty": "Uncertainty intervention",
    "recovery_concept": "Concept recovery",
    "recovery_uncertainty": "Uncertainty recovery",
}


def pretty_model_name(model):
    labels = {"cbm": "CBM", "jcbm": "jCBM", "indcbm": "IndCBM", "cem": "CEM", "probcbm": "ProbCBM", "ecbm": "ECBM", "recbm": "ReCBM"}
    return labels.get(str(model).lower(), str(model))


def make_title(df):
    dataset = df["dataset"].iloc[0].upper()
    model = df["model"].iloc[0] if "model" in df.columns and pd.notna(df["model"].iloc[0]) else "ReCBM"
    corruption_type = df["corruption_type"].iloc[0]
    if corruption_type == "flip":
        flip_mode = df["flip_mode"].iloc[0]
        label = "Invert flip" if flip_mode in {"invert", "inverse"} else "Hard flip"
    else:
        label = EXPERIMENT_LABEL[corruption_type]
    return f"{pretty_model_name(model)} · {dataset} · {label}"


def experiment_dir_name(df):
    corruption_type = df["corruption_type"].iloc[0]
    if corruption_type == "flip":
        flip_mode = df["flip_mode"].iloc[0]
        suffixes = []
        if flip_mode not in {"inverse", np.nan}:
            suffixes.append(str(flip_mode))
        if bool(df["correct_only"].iloc[0]):
            suffixes.append("correct_only")
        return "random_flip" if not suffixes else "random_flip_" + "_".join(suffixes)
    if corruption_type == "missing":
        return f"missing{file_value_label(ratio_label(df['missing_value'].iloc[0]))}"
    return corruption_type


def output_stem(df, prefix=""):
    corruption_type = df["corruption_type"].iloc[0]
    model = df["model"].iloc[0] if "model" in df.columns and pd.notna(df["model"].iloc[0]) else "recbm"
    experiment = experiment_dir_name(df)
    if corruption_type == "flip":
        flip_mode = df["flip_mode"].iloc[0]
        leading = "A.2" if flip_mode in {"invert", "inverse"} else "A.1"
    else:
        leading = EXPERIMENT_PREFIX[corruption_type]
    return f"{leading} {experiment}_{str(model).lower()}"


def output_paths(df, prefix=""):
    dataset = str(df["dataset"].iloc[0]).lower()
    model = df["model"].iloc[0] if "model" in df.columns and pd.notna(df["model"].iloc[0]) else "recbm"
    experiment = experiment_dir_name(df)
    stem = output_stem(df, prefix=prefix)
    pdf_dir = FIGURE_ROOT / "pdf" / dataset / str(model).lower() / experiment
    png_dir = FIGURE_ROOT / "png" / dataset / str(model).lower()
    pdf_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    return pdf_dir / f"{stem}.pdf", png_dir / f"{stem}.png"


def sparse_ratio_ticks(x):
    xmax = float(np.nanmax(x))
    ticks = np.arange(0.0, min(1.0, xmax) + 0.001, 0.2)
    if xmax > 1.0:
        ticks = np.arange(0.0, xmax + 0.001, 0.2)
    return ticks, [ratio_label(v) for v in ticks]


def first_valid(series):
    valid = series.dropna()
    return valid.iloc[0] if not valid.empty else np.nan


def plot_constant_baseline(ax, df, column, *, label, color=COL_CLEAN, linestyle="--"):
    ax.axhline(
        first_valid(df[column]),
        linestyle=linestyle,
        linewidth=CLEAN_LINE_WIDTH,
        color=color,
        label=label,
    )


def plot_series(ax, df, column, *, label, color, marker):
    ax.plot(
        df["ratio"],
        df[column],
        marker=marker,
        markersize=MARKER_SIZE,
        linewidth=MAIN_LINE_WIDTH,
        color=color,
        alpha=0.92,
        label=label,
    )


def plot_required_two_panel(df, filename_prefix=""):
    df = df.sort_values("ratio").reset_index(drop=True)
    x = df["ratio"].values
    corruption_type = df["corruption_type"].iloc[0]
    is_comparison = pd.notna(df["model"].iloc[0]) if "model" in df.columns else False
    xlabel = {
        "flip": "Flip ratio",
        "missing": "Missing ratio",
        "intervention_concept": "Intervention ratio",
        "intervention_uncertainty": "Intervention ratio",
        "recovery_concept": "Recovery ratio",
        "recovery_uncertainty": "Recovery ratio",
    }[corruption_type]

    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.45), constrained_layout=False)
    fig.suptitle(make_title(df), x=0.51, y=1.02, fontsize=10, fontweight="bold")

    ax = axes[0]
    if corruption_type in {"flip", "missing"}:
        ax.fill_between(x, df["y_raw_corrupted_h1_acc"].values, df["y_raw_corrupted_refined_h1_acc"].values, color=COL_FILL, alpha=0.14, linewidth=0)
        plot_constant_baseline(ax, df, "y_raw_h1_acc", label="Raw $h_1$")
        plot_series(ax, df, "y_raw_corrupted_h1_acc", label="Corrupted $h_1$", color=COL_CORRUPTED, marker="o")
        plot_series(ax, df, "y_raw_corrupted_refined_h1_acc", label="Corrupted refined $h_1$", color=COL_REF_H1, marker="s")
        task_series = [df["y_raw_h1_acc"], df["y_raw_corrupted_h1_acc"], df["y_raw_corrupted_refined_h1_acc"]]
    elif corruption_type in {"intervention_concept", "recovery_concept"} and is_comparison:
        ax.fill_between(x, df["y_raw_refined_h1_acc"].values, df["y_raw_intervene_on_c_refined_h1_acc"].values, color=COL_FILL, alpha=0.14, linewidth=0)
        plot_constant_baseline(ax, df, "y_raw_refined_h1_acc", label="Raw refined")
        plot_series(ax, df, "y_raw_intervene_on_c_refined_h1_acc", label="Intervened refined", color=COL_REF_H1, marker="s")
        task_series = [df["y_raw_refined_h1_acc"], df["y_raw_intervene_on_c_refined_h1_acc"]]
    elif corruption_type in {"intervention_concept", "recovery_concept"}:
        ax.fill_between(x, df["y_raw_h1_acc"].values, df["y_raw_intervene_on_c_refined_h1_acc"].values, color=COL_FILL, alpha=0.14, linewidth=0)
        plot_constant_baseline(ax, df, "y_raw_h1_acc", label="Raw $h_1$", color=COL_CLEAN)
        plot_constant_baseline(ax, df, "y_raw_refined_h1_acc", label="Raw refined $h_1$", color=COL_REF_H1)
        plot_series(ax, df, "y_raw_intervene_on_c_h1_acc", label="Intervened $h_1$", color=COL_CORRUPTED, marker="o")
        plot_series(ax, df, "y_raw_intervene_on_c_refined_h1_acc", label="Intervened refined $h_1$", color=COL_REF_H1, marker="s")
        task_series = [df["y_raw_h1_acc"], df["y_raw_refined_h1_acc"], df["y_raw_intervene_on_c_h1_acc"], df["y_raw_intervene_on_c_refined_h1_acc"]]
    elif is_comparison:
        ax.fill_between(x, df["y_raw_refined_h1_acc"].values, df["y_raw_intervene_on_u_refined_h1_acc"].values, color=COL_FILL, alpha=0.14, linewidth=0)
        plot_constant_baseline(ax, df, "y_raw_refined_h1_acc", label="Raw refined")
        plot_series(ax, df, "y_raw_intervene_on_u_refined_h1_acc", label="Intervened refined", color=COL_REF_H1, marker="s")
        task_series = [df["y_raw_refined_h1_acc"], df["y_raw_intervene_on_u_refined_h1_acc"]]
    else:
        ax.fill_between(x, df["y_raw_refined_h1_acc"].values, df["y_raw_intervene_on_u_refined_h1_acc"].values, color=COL_FILL, alpha=0.14, linewidth=0)
        plot_constant_baseline(ax, df, "y_raw_h1_acc", label="Raw $h_1$", color=COL_CLEAN)
        plot_constant_baseline(ax, df, "y_raw_refined_h1_acc", label="Raw refined $h_1$", color=COL_REF_H1)
        plot_series(ax, df, "y_raw_intervene_on_u_refined_h1_acc", label="Intervened refined $h_1$", color=COL_REF_H1, marker="s")
        task_series = [df["y_raw_h1_acc"], df["y_raw_refined_h1_acc"], df["y_raw_intervene_on_u_refined_h1_acc"]]
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Task accuracy")
    ax.set_ylim(y_min_for(*task_series), 1.03)
    ax.set_title("a. Task performance", pad=2)
    set_common_axis_style(ax)
    add_panel_legend(ax)

    ax = axes[1]
    if corruption_type in {"flip", "missing"}:
        ax.fill_between(x, df["c_raw_corrupted_f1"].values, df["c_raw_corrupted_refined_f1"].values, color=COL_CONCEPT, alpha=0.12, linewidth=0)
        plot_constant_baseline(ax, df, "c_raw_f1", label="Raw concepts")
        plot_series(ax, df, "c_raw_corrupted_f1", label="Corrupted concepts", color=COL_CORRUPTED, marker="o")
        plot_series(ax, df, "c_raw_corrupted_refined_f1", label="Corrupted refined concepts", color=COL_CONCEPT, marker="D")
        concept_series = [df["c_raw_f1"], df["c_raw_corrupted_f1"], df["c_raw_corrupted_refined_f1"]]
    elif corruption_type in {"intervention_concept", "recovery_concept"} and is_comparison:
        ax.fill_between(x, df["c_raw_refined_f1"].values, df["c_raw_intervene_on_c_refined_f1"].values, color=COL_CONCEPT, alpha=0.12, linewidth=0)
        plot_constant_baseline(ax, df, "c_raw_refined_f1", label="Raw refined concepts")
        plot_series(ax, df, "c_raw_intervene_on_c_refined_f1", label="Intervened refined concepts", color=COL_CONCEPT, marker="D")
        concept_series = [df["c_raw_refined_f1"], df["c_raw_intervene_on_c_refined_f1"]]
    elif corruption_type in {"intervention_concept", "recovery_concept"}:
        ax.fill_between(x, df["c_raw_f1"].values, df["c_raw_intervene_on_c_refined_f1"].values, color=COL_CONCEPT, alpha=0.12, linewidth=0)
        plot_constant_baseline(ax, df, "c_raw_f1", label="Raw concepts", color=COL_CLEAN)
        plot_constant_baseline(ax, df, "c_raw_refined_f1", label="Raw refined concepts", color=COL_CONCEPT)
        plot_series(ax, df, "c_raw_intervene_on_c_f1", label="Intervened concepts", color=COL_CORRUPTED, marker="o")
        plot_series(ax, df, "c_raw_intervene_on_c_refined_f1", label="Intervened refined concepts", color=COL_CONCEPT, marker="D")
        concept_series = [df["c_raw_f1"], df["c_raw_refined_f1"], df["c_raw_intervene_on_c_f1"], df["c_raw_intervene_on_c_refined_f1"]]
    elif is_comparison:
        ax.fill_between(x, df["c_raw_refined_f1"].values, df["c_raw_intervene_on_u_refined_f1"].values, color=COL_CONCEPT, alpha=0.12, linewidth=0)
        plot_constant_baseline(ax, df, "c_raw_refined_f1", label="Raw refined concepts")
        plot_series(ax, df, "c_raw_intervene_on_u_refined_f1", label="Intervened refined concepts", color=COL_CONCEPT, marker="D")
        concept_series = [df["c_raw_refined_f1"], df["c_raw_intervene_on_u_refined_f1"]]
    else:
        ax.fill_between(x, df["c_raw_refined_f1"].values, df["c_raw_intervene_on_u_refined_f1"].values, color=COL_CONCEPT, alpha=0.12, linewidth=0)
        plot_constant_baseline(ax, df, "c_raw_f1", label="Raw concepts", color=COL_CLEAN)
        plot_constant_baseline(ax, df, "c_raw_refined_f1", label="Raw refined concepts", color=COL_CONCEPT)
        plot_series(ax, df, "c_raw_intervene_on_u_refined_f1", label="Intervened refined concepts", color=COL_CONCEPT, marker="D")
        concept_series = [df["c_raw_f1"], df["c_raw_refined_f1"], df["c_raw_intervene_on_u_refined_f1"]]
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Concept F1")
    ax.set_ylim(y_min_for(*concept_series), 1.03)
    ax.set_title("b. Concept performance", pad=2)
    set_common_axis_style(ax)
    add_panel_legend(ax)

    ticks, ticklabels = sparse_ratio_ticks(x)
    for ax in axes:
        ax.set_xticks(ticks)
        ax.set_xticklabels(ticklabels)

    fig.subplots_adjust(left=0.105, right=0.99, bottom=0.20, top=0.58, wspace=0.34)
    pdf_path, png_path = output_paths(df, prefix=filename_prefix)
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path

def plot_task_overview(results):
    rows = []
    for dataset in sorted(results["dataset"].unique()):
        rows.append(("flip", dataset, np.nan))
        values = sorted(results.loc[results["corruption_type"].eq("missing"), "missing_value"].dropna().unique())
        for value in values:
            rows.append(("missing", dataset, value))

    fig, axes = plt.subplots(2, 4, figsize=(7.35, 4.0), sharex=True, constrained_layout=False)
    for ax, (corruption_type, dataset, missing_value) in zip(axes.ravel(), rows):
        subset = results[results["dataset"].eq(dataset) & results["corruption_type"].eq(corruption_type)]
        if not pd.isna(missing_value):
            subset = subset[subset["missing_value"].eq(missing_value)]
        subset = subset.sort_values("ratio")
        x = subset["ratio"].values
        ax.plot(x, subset["y_raw_corrupted_h1_acc"], marker="o", markersize=MARKER_SIZE - 0.2,
                linewidth=LINE_WIDTH, color=COL_CORRUPTED, alpha=0.88, label="Corrupted")
        ax.plot(x, subset["y_raw_corrupted_refined_h2_acc"], marker="^", markersize=MARKER_SIZE - 0.1,
                linewidth=MAIN_LINE_WIDTH, color=COL_REF_H2, alpha=0.9, label="Ours refined")
        ax.axhline(first_valid(subset["y_raw_refined_h2_acc"]), linestyle="--", linewidth=CLEAN_LINE_WIDTH,
                   color=COL_CLEAN, label="Clean")
        ax.fill_between(x, subset["y_raw_corrupted_h1_acc"].values, subset["y_raw_corrupted_refined_h2_acc"].values,
                        color=COL_FILL, alpha=0.13, linewidth=0)
        title = f"{dataset.upper()} flip" if corruption_type == "flip" else f"{dataset.upper()} miss={ratio_label(missing_value)}"
        ax.set_title(title, pad=2)
        ax.set_ylim(y_min_for(subset["y_raw_corrupted_h1_acc"], subset["y_raw_corrupted_refined_h2_acc"]), 1.03)
        set_common_axis_style(ax)

    for ax in axes[-1, :]:
        ax.set_xlabel("Corruption ratio")
    for ax in axes[:, 0]:
        ax.set_ylabel("Task accuracy")
    axes[0, 0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.08),
                      ncol=3, handlelength=1.4, columnspacing=0.9, borderaxespad=0.0)

    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.11, top=0.88, wspace=0.33, hspace=0.48)
    overview_dir = FIGURE_ROOT / "overview"
    overview_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = overview_dir / "task_accuracy_overview.pdf"
    png_path = overview_dir / "task_accuracy_overview.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def print_summary(results):
    summary = results[[
        "dataset", "corruption_type", "missing_value", "ratio",
        "y_raw_corrupted_h1_acc", "y_raw_corrupted_refined_h2_acc", "task_gain_full_pipeline",
        "c_raw_corrupted_f1", "c_raw_corrupted_refined_f1", "concept_f1_gain",
    ]].copy()
    summary["missing_value"] = summary["missing_value"].fillna("")
    print("\nLoaded records:")
    print(summary.sort_values(["dataset", "corruption_type", "missing_value", "ratio"]).round(4).to_string(index=False))


def print_comparison_summary(results):
    summary = results[[
        "dataset", "model", "corruption_type", "missing_value", "ratio",
        "y_raw_corrupted_h1_acc", "y_raw_corrupted_refined_h2_acc", "task_gain_full_pipeline",
        "c_raw_corrupted_f1", "c_raw_corrupted_refined_f1", "concept_f1_gain",
    ]].copy()
    summary["missing_value"] = summary["missing_value"].fillna("")
    print("\nLoaded comparison records:")
    print(
        summary.sort_values(["dataset", "model", "corruption_type", "missing_value", "ratio"])
        .round(4)
        .to_string(index=False)
    )


def print_tsv_summary(results):
    summary_cols = [
        "source_path", "dataset", "exp_name", "model", "corruption_type", "missing_value", "ratio",
        "y_raw_corrupted_h1_acc", "y_raw_corrupted_refined_h2_acc", "task_gain_full_pipeline",
        "c_raw_corrupted_f1", "c_raw_corrupted_refined_f1", "concept_f1_gain",
    ]
    available_cols = [col for col in summary_cols if col in results.columns]
    summary = results[available_cols].copy()
    if "missing_value" in summary.columns:
        summary["missing_value"] = summary["missing_value"].fillna("")
    if "model" in summary.columns:
        summary["model"] = summary["model"].fillna("")
    print("\nLoaded TSV records:")
    print(
        summary.sort_values(["source_path", "ratio"])
        .round(4)
        .to_string(index=False)
    )



def plot_comparison_classification(path=ROOT / "experimental-results-colorized.xlsx"):
    wb = load_workbook(path, data_only=True, read_only=True)
    ws = wb["comp-Classification"]
    comparison_rows = []
    dataset = None
    for row in ws.iter_rows(min_row=3, values_only=True):
        if row[1] is not None:
            dataset = str(row[1]).lower()
        model = row[2]
        if dataset in PLOT_DATASETS and isinstance(model, str) and model in {
            "CBM", "CBM + r", "CEM", "CEM + r", "ProbCBM", "ProbCBM + r", "ECBM", "ECBM + r"
        }:
            comparison_rows.append({"dataset": dataset, "model": model, "c_f1": row[4], "y_acc": row[5]})
    comp_df = pd.DataFrame(comparison_rows)

    cls = wb["Classification"]
    recbm_rows = []
    current_dataset = None
    current_variant = None
    for row in cls.iter_rows(values_only=True):
        model_cell = row[0]
        dataset_cell = row[1]
        if isinstance(model_cell, str) and model_cell.startswith("v3"):
            current_variant = "v3"
        elif isinstance(model_cell, str) and model_cell.startswith("Model"):
            current_variant = None
        if dataset_cell in PLOT_DATASETS:
            current_dataset = dataset_cell
        if current_variant == "v3" and current_dataset in PLOT_DATASETS and dataset_cell in PLOT_DATASETS:
            recbm_rows.extend([
                {"dataset": current_dataset, "model": "ReCBM $h_1$", "c_f1": row[15], "y_acc": row[18]},
                {"dataset": current_dataset, "model": "ReCBM $h_2$", "c_f1": row[17], "y_acc": row[20]},
            ])
    recbm_df = pd.DataFrame(recbm_rows)
    if recbm_df.empty:
        return []

    datasets = [dataset for dataset in PLOT_DATASETS if dataset in set(comp_df["dataset"]) and dataset in set(recbm_df["dataset"])]
    if not datasets:
        return []

    fig, axes = plt.subplots(len(datasets), 2, figsize=(6.8, 2.25 * len(datasets)), constrained_layout=False)
    axes = np.atleast_2d(axes)
    base_models = ["CBM", "CEM", "ProbCBM", "ECBM", "ReCBM"]
    x = np.arange(len(base_models))
    width = 0.32
    for row_idx, dataset in enumerate(datasets):
        subset = comp_df[comp_df["dataset"].eq(dataset)].set_index("model")
        recbm = recbm_df[recbm_df["dataset"].eq(dataset)].set_index("model")
        for col_idx, (metric, ylabel, title) in enumerate([
            ("c_f1", "Concept F1", "Concept quality"),
            ("y_acc", "Task accuracy", "Task performance"),
        ]):
            ax = axes[row_idx, col_idx]
            raw = [subset.loc[m, metric] for m in base_models[:-1]] + [recbm.loc["ReCBM $h_1$", metric]]
            rel = [subset.loc[f"{m} + r", metric] for m in base_models[:-1]] + [recbm.loc["ReCBM $h_2$", metric]]
            ax.bar(x - width / 2, raw, width=width, color=COL_BASE_BAR, label="Base / $h_1$")
            ax.bar(x + width / 2, rel, width=width, color=COL_RELATION_BAR, label="+ relation / $h_2$")
            ax.set_xticks(x)
            ax.set_xticklabels(base_models)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{dataset.upper()} · {title}", pad=3)
            ax.set_ylim(0.0, 1.03)
            set_common_axis_style(ax)
    axes[0, 0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.18), ncol=2)
    fig.suptitle("Effect of relation refinement", y=1.01, fontsize=10, fontweight="bold")
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.10, top=0.83, wspace=0.32, hspace=0.48)
    pdf_dir = FIGURE_ROOT / "pdf"
    png_dir = FIGURE_ROOT / "png"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = pdf_dir / "G. comparison_classification_relation_plugin.pdf"
    png_path = png_dir / "G. comparison_classification_relation_plugin.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def main():
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    results = load_tsv_results()
    print_tsv_summary(results)

    saved_paths = []
    plottable = results[
        results["dataset"].isin(PLOT_DATASETS)
        & results["corruption_type"].isin({
            "flip", "missing", "intervention_concept", "intervention_uncertainty",
            "recovery_concept", "recovery_uncertainty"
        })
    ]
    for _, subset in plottable.groupby("source_path", dropna=False):
        saved_paths.extend(plot_required_two_panel(subset))

    saved_paths.extend(plot_comparison_classification())

    print("\nSaved figures:")
    for path in saved_paths:
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
