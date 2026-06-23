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
PLOT_DATASETS = ("skin", "wbc", "chexpert", "cub112", "synthetic")

COLUMNS = {
    1: "ratio",
    2: "y_raw_h1_acc",
    3: "y_raw_corrupted_h1_acc",
    4: "y_raw_corrupted_refined_h1_acc",
    5: "y_raw_corrupted_h2_acc",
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


def _is_comparison_series(df):
    return df.get("model", pd.Series([np.nan] * len(df), index=df.index)).notna()


def _format_sources(df, mask, limit=6):
    if "source_path" not in df.columns:
        return "<unknown source>"
    sources = df.loc[mask, "source_path"].dropna().astype(str).drop_duplicates().head(limit).tolist()
    return ", ".join(sources) if sources else "<unknown source>"


def require_columns_for_rows(df, mask, columns, context):
    if not bool(mask.any()):
        return
    missing = []
    affected = mask.copy()
    affected[:] = False
    for col in columns:
        if col not in df.columns:
            missing.append(col)
            affected |= mask
        else:
            col_missing = mask & df[col].isna()
            if bool(col_missing.any()):
                missing.append(f"{col} (missing for some selected rows)")
                affected |= col_missing
    if missing:
        raise KeyError(
            f"Missing required h2 columns for {context}: {missing}. "
            f"Re-run the corresponding eval sweep with the new h2 TSV columns. "
            f"Affected sources: {_format_sources(df, affected)}"
        )


def add_derived_metrics(df):
    df = df.copy()
    is_comparison = _is_comparison_series(df)
    corruption_mask = df["corruption_type"].isin(["flip", "missing"]) if "corruption_type" in df.columns else pd.Series(False, index=df.index)
    native_corruption = corruption_mask & (~is_comparison)
    comparison_corruption = corruption_mask & is_comparison

    for col in [
        "y_raw_corrupted_h1_acc",
        "y_raw_corrupted_refined_h1_acc",
        "y_raw_corrupted_h2_acc",
        "y_raw_corrupted_refined_h2_acc",
        "y_raw_refined_h2_acc",
        "c_raw_corrupted_f1",
        "c_raw_corrupted_refined_f1",
        "c_raw_refined_f1",
    ]:
        if col not in df.columns:
            df[col] = np.nan

    require_columns_for_rows(
        df,
        native_corruption,
        ["y_raw_corrupted_h2_acc", "y_raw_corrupted_refined_h2_acc", "y_raw_refined_h2_acc"],
        "ReCBM flip/missing plotting",
    )
    require_columns_for_rows(
        df,
        comparison_corruption,
        ["y_raw_corrupted_h1_acc", "y_raw_corrupted_refined_h1_acc"],
        "comparison flip/missing plotting",
    )

    df["y_raw_corrupted_before_acc"] = np.nan
    df["y_raw_corrupted_after_acc"] = np.nan
    df["y_raw_clean_task_baseline_acc"] = np.nan
    df.loc[native_corruption, "y_raw_corrupted_before_acc"] = df.loc[native_corruption, "y_raw_corrupted_h2_acc"]
    df.loc[native_corruption, "y_raw_corrupted_after_acc"] = df.loc[native_corruption, "y_raw_corrupted_refined_h2_acc"]
    df.loc[native_corruption, "y_raw_clean_task_baseline_acc"] = df.loc[native_corruption, "y_raw_refined_h2_acc"]
    df.loc[comparison_corruption, "y_raw_corrupted_before_acc"] = df.loc[comparison_corruption, "y_raw_corrupted_h1_acc"]
    df.loc[comparison_corruption, "y_raw_corrupted_after_acc"] = df.loc[comparison_corruption, "y_raw_corrupted_refined_h1_acc"]
    df.loc[comparison_corruption, "y_raw_clean_task_baseline_acc"] = df.loc[comparison_corruption, "y_raw_h1_acc"] if "y_raw_h1_acc" in df.columns else np.nan

    df["task_gain_full_pipeline"] = df["y_raw_corrupted_after_acc"] - df["y_raw_corrupted_before_acc"]
    df["concept_f1_gain"] = df["c_raw_corrupted_refined_f1"] - df["c_raw_corrupted_f1"]
    df["relative_task_recovery_full"] = (
        df["y_raw_corrupted_after_acc"] - df["y_raw_corrupted_before_acc"]
    ) / (df["y_raw_clean_task_baseline_acc"] - df["y_raw_corrupted_before_acc"]).replace(0, np.nan)
    df["relative_concept_recovery"] = (
        df["c_raw_corrupted_refined_f1"] - df["c_raw_corrupted_f1"]
    ) / (df["c_raw_refined_f1"] - df["c_raw_corrupted_f1"]).replace(0, np.nan)
    return df


def normalize_dataset_name(value):
    value = str(value).strip().lower()
    aliases = {
        "skincon": "skin",
        "wbcatt": "wbc",
        "chest": "chexpert",
        "cub": "cub112",
        "cub_112": "cub112",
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
            "random_uncertainty_recovery": "random_uncertainty_recovery",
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
    if "random_uncertainty_recovery" in name:
        corruption_type = "random_uncertainty_recovery"
    elif "intervention_recovery_concept" in name:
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
        "y_raw_missing_h2_acc": "y_raw_corrupted_h2_acc",
        "y_raw_missing_refined_h2_acc": "y_raw_corrupted_refined_h2_acc",
        "c_raw_missing_acc": "c_raw_corrupted_acc",
        "c_raw_missing_refined_acc": "c_raw_corrupted_refined_acc",
        "c_raw_missing_f1": "c_raw_corrupted_f1",
        "c_raw_missing_refined_f1": "c_raw_corrupted_refined_f1",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    # Do not synthesize h2 task columns from h1. ReCBM/native results must
    # contain real h2 columns; comparison rows keep their single-head h1 fields.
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

# METHOD_ORDER = ["recbm", "cbm", "jointcbm", "indcbm", "cem", "probcbm", "ecbm", "scbm"]
METHOD_ORDER = ["recbm", "jointcbm", "indcbm", "cem", "probcbm", "ecbm", "scbm"]
METHOD_LABEL = {
    "recbm": "ReCBM",
    "cbm": "CBM",
    "jointcbm": "jointCBM",
    "indcbm": "indCBM",
    "cem": "CEM",
    "probcbm": "ProbCBM",
    "ecbm": "ECBM",
    "scbm": "SCBM",
}
METHOD_COLOR = {
    "recbm": "#D55E00",
    "cbm": "#4D4D4D",
    "jointcbm": "#0072B2",
    "indcbm": "#56B4E9",
    "cem": "#009E73",
    "probcbm": "#CC79A7",
    "ecbm": "#E69F00",
    "scbm": "#6A3D9A",
}
METHOD_MARKER = {
    "recbm": "o",
    "cbm": "s",
    "jointcbm": "^",
    "indcbm": "v",
    "cem": "D",
    "probcbm": "P",
    "ecbm": "X",
    "scbm": "*",
}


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
    "random_uncertainty_recovery": "G.",
}

EXPERIMENT_LABEL = {
    "flip": "Hard flip",
    "missing": "Missing concepts",
    "intervention_concept": "Concept intervention",
    "intervention_uncertainty": "Uncertainty intervention",
    "recovery_concept": "Concept recovery",
    "recovery_uncertainty": "Uncertainty recovery",
    "random_uncertainty_recovery": "Random uncertainty recovery",
}


def pretty_model_name(model):
    labels = {
        "cbm": "CBM",
        "jcbm": "jCBM",
        "indcbm": "IndCBM",
        "cem": "CEM",
        "probcbm": "ProbCBM",
        "scbm": "SCBM",
        "ecbm": "ECBM",
        "recbm": "ReCBM",
    }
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


def plot_dashed_series(ax, df, column, *, label, color, marker):
    ax.plot(
        df["ratio"],
        df[column],
        marker=marker,
        markersize=MARKER_SIZE,
        linewidth=CLEAN_LINE_WIDTH,
        linestyle="--",
        color=color,
        alpha=0.9,
        label=label,
    )


def choose_first_existing(df, *columns):
    for column in columns:
        if column in df.columns:
            return column
    raise KeyError(f"None of these columns exist: {columns}")


def require_column(df, column, context):
    sources = _format_sources(df, pd.Series(True, index=df.index)) if len(df) else "<empty>"
    if column not in df.columns:
        raise KeyError(
            f"Missing required column {column!r} for {context}. "
            f"Re-run the corresponding eval sweep with h2 columns. Sources: {sources}"
        )
    if df[column].dropna().empty:
        raise KeyError(
            f"Required column {column!r} is empty for {context}. "
            f"Re-run the corresponding eval sweep with h2 columns. Sources: {sources}"
        )
    return column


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
        "random_uncertainty_recovery": "Uncertainty intervention ratio",
    }[corruption_type]

    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.45), constrained_layout=False)
    fig.suptitle(make_title(df), x=0.51, y=1.02, fontsize=10, fontweight="bold")

    ax = axes[0]
    if corruption_type in {"flip", "missing"}:
        corrupted_col = "y_raw_corrupted_h1_acc" if is_comparison else require_column(
            df, "y_raw_corrupted_h2_acc", "ReCBM flip/missing plotting"
        )
        refined_col = "y_raw_corrupted_refined_h1_acc" if is_comparison else require_column(
            df, "y_raw_corrupted_refined_h2_acc", "ReCBM flip/missing plotting"
        )
        corrupted_label = "Corrupted" if is_comparison else (
            "Corrupted h2" if corrupted_col.endswith("h2_acc") else "Corrupted h1"
        )
        refined_label = "Corrupted refined" if is_comparison else (
            "Corrupted refined h2" if refined_col.endswith("h2_acc") else "Corrupted refined h1"
        )
        ax.fill_between(x, df[corrupted_col].values, df[refined_col].values, color=COL_FILL, alpha=0.14, linewidth=0)
        plot_dashed_series(ax, df, corrupted_col, label=corrupted_label, color=COL_CORRUPTED, marker="o")
        plot_series(ax, df, refined_col, label=refined_label, color=COL_REF_H1, marker="s")
        task_series = [df[corrupted_col], df[refined_col]]
    else:
        if corruption_type in {"intervention_concept", "recovery_concept"}:
            y_intervened_col = "y_raw_intervene_on_c_refined_h1_acc" if is_comparison else require_column(
                df, "y_raw_intervene_on_c_refined_h2_acc", "ReCBM concept intervention/recovery plotting"
            )
        elif corruption_type == "random_uncertainty_recovery":
            y_intervened_col = "y_raw_random_u_refined_h1_acc" if is_comparison else require_column(
                df, "y_raw_random_u_refined_h2_acc", "ReCBM random uncertainty recovery plotting"
            )
        else:
            y_intervened_col = "y_raw_intervene_on_u_refined_h1_acc" if is_comparison else require_column(
                df, "y_raw_intervene_on_u_refined_h2_acc", "ReCBM uncertainty intervention/recovery plotting"
            )
        if is_comparison:
            baseline_col = "y_raw_refined_h1_acc"
            baseline_label = "Initial refined"
        else:
            baseline_col = require_column(df, "y_raw_refined_h2_acc", "ReCBM intervention/recovery plotting")
            baseline_label = "Initial h2 refined"
        refined_label = "Intervened refined" if is_comparison else (
            "Intervened refined $h_2$" if y_intervened_col.endswith("h2_acc") else "Intervened refined $h_1$"
        )
        baseline = first_valid(df[baseline_col])
        ax.fill_between(x, np.full_like(x, baseline, dtype=float), df[y_intervened_col].values, color=COL_FILL, alpha=0.14, linewidth=0)
        plot_constant_baseline(ax, df, baseline_col, label=baseline_label, color=COL_CORRUPTED)
        plot_series(ax, df, y_intervened_col, label=refined_label, color=COL_REF_H1, marker="s")
        task_series = [df[baseline_col], df[y_intervened_col]]
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Task accuracy")
    ax.set_ylim(y_min_for(*task_series), 1.03)
    ax.set_title("a. Task performance", pad=2)
    set_common_axis_style(ax)
    add_panel_legend(ax)

    ax = axes[1]
    if corruption_type in {"flip", "missing"}:
        ax.fill_between(x, df["c_raw_corrupted_f1"].values, df["c_raw_corrupted_refined_f1"].values, color=COL_CONCEPT, alpha=0.12, linewidth=0)
        plot_dashed_series(ax, df, "c_raw_corrupted_f1", label="Corrupted concepts", color=COL_CORRUPTED, marker="o")
        plot_series(ax, df, "c_raw_corrupted_refined_f1", label="Corrupted refined concepts", color=COL_CONCEPT, marker="D")
        concept_series = [df["c_raw_corrupted_f1"], df["c_raw_corrupted_refined_f1"]]
    else:
        if corruption_type in {"intervention_concept", "recovery_concept"}:
            c_intervened_col = "c_raw_intervene_on_c_refined_f1"
        elif corruption_type == "random_uncertainty_recovery":
            c_intervened_col = "c_raw_random_u_refined_f1"
        else:
            c_intervened_col = "c_raw_intervene_on_u_refined_f1"
        if is_comparison:
            baseline_col = "c_raw_refined_f1"
            baseline_label = "Initial refined concepts"
        else:
            baseline_col = "c_raw_f1"
            baseline_label = "Initial concepts"
        baseline = first_valid(df[baseline_col])
        ax.fill_between(x, np.full_like(x, baseline, dtype=float), df[c_intervened_col].values, color=COL_CONCEPT, alpha=0.12, linewidth=0)
        plot_constant_baseline(ax, df, baseline_col, label=baseline_label, color=COL_CORRUPTED)
        plot_series(ax, df, c_intervened_col, label="Intervened refined concepts", color=COL_CONCEPT, marker="D")
        concept_series = [df[baseline_col], df[c_intervened_col]]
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

    ncols = 4
    nrows = int(np.ceil(len(rows) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.35, 2.0 * nrows), sharex=True, constrained_layout=False)
    axes = np.atleast_2d(axes)
    flat_axes = axes.ravel()
    for ax, (corruption_type, dataset, missing_value) in zip(flat_axes, rows):
        subset = results[results["dataset"].eq(dataset) & results["corruption_type"].eq(corruption_type)]
        if not pd.isna(missing_value):
            subset = subset[subset["missing_value"].eq(missing_value)]
        subset = subset.sort_values("ratio")
        x = subset["ratio"].values
        corrupted_col = require_column(subset, "y_raw_corrupted_before_acc", "task overview")
        refined_col = require_column(subset, "y_raw_corrupted_after_acc", "task overview")
        clean_col = require_column(subset, "y_raw_clean_task_baseline_acc", "task overview")
        ax.plot(x, subset[corrupted_col], marker="o", markersize=MARKER_SIZE - 0.2,
                linewidth=LINE_WIDTH, color=COL_CORRUPTED, alpha=0.88, label="Corrupted")
        ax.plot(x, subset[refined_col], marker="^", markersize=MARKER_SIZE - 0.1,
                linewidth=MAIN_LINE_WIDTH, color=COL_REF_H2, alpha=0.9, label="Ours refined")
        ax.axhline(first_valid(subset[clean_col]), linestyle="--", linewidth=CLEAN_LINE_WIDTH,
                   color=COL_CLEAN, label="Clean")
        ax.fill_between(x, subset[corrupted_col].values, subset[refined_col].values,
                        color=COL_FILL, alpha=0.13, linewidth=0)
        title = f"{dataset.upper()} flip" if corruption_type == "flip" else f"{dataset.upper()} miss={ratio_label(missing_value)}"
        ax.set_title(title, pad=2)
        ax.set_ylim(y_min_for(subset[corrupted_col], subset[refined_col]), 1.03)
        set_common_axis_style(ax)

    for ax in flat_axes[len(rows):]:
        ax.axis("off")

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
        "y_raw_corrupted_before_acc", "y_raw_corrupted_after_acc", "task_gain_full_pipeline",
        "c_raw_corrupted_f1", "c_raw_corrupted_refined_f1", "concept_f1_gain",
    ]].copy()
    summary["missing_value"] = summary["missing_value"].fillna("")
    print("\nLoaded records:")
    print(summary.sort_values(["dataset", "corruption_type", "missing_value", "ratio"]).round(4).to_string(index=False))


def print_comparison_summary(results):
    summary = results[[
        "dataset", "model", "corruption_type", "missing_value", "ratio",
        "y_raw_corrupted_before_acc", "y_raw_corrupted_after_acc", "task_gain_full_pipeline",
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
        "y_raw_corrupted_before_acc", "y_raw_corrupted_after_acc", "task_gain_full_pipeline",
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



def normalize_classification_model(value):
    if not isinstance(value, str):
        return None, None
    text = re.sub(r"\s+", " ", value.strip())
    text = text.replace("SCBM+ r", "SCBM + r")
    relation = bool(re.search(r"\+\s*r$", text, flags=re.IGNORECASE))
    base = re.sub(r"\s*\+\s*r$", "", text, flags=re.IGNORECASE).strip()
    aliases = {
        "iCBM": "indCBM",
        "ICBM": "indCBM",
        "jCBM": "jointCBM",
        "JCBM": "jointCBM",
    }
    return aliases.get(base, base), relation


def get_workbook_sheet_flexible(wb, preferred_names):
    normalized_to_name = {
        re.sub(r"[^a-z0-9]+", "", name.lower()): name
        for name in wb.sheetnames
    }
    for preferred_name in preferred_names:
        if preferred_name in wb.sheetnames:
            return wb[preferred_name]
        normalized = re.sub(r"[^a-z0-9]+", "", preferred_name.lower())
        if normalized in normalized_to_name:
            return wb[normalized_to_name[normalized]]
    raise KeyError(
        "Worksheet not found. Tried "
        f"{', '.join(preferred_names)}. Available sheets: {', '.join(wb.sheetnames)}"
    )


def read_comparison_classification_rows(path=ROOT / "experimental-results-colorized.xlsx"):
    wb = load_workbook(path, data_only=True, read_only=True)
    ws = get_workbook_sheet_flexible(wb, ["comp-Classification", "Classification"])
    rows = []
    dataset = None
    for row in ws.iter_rows(min_row=3, values_only=True):
        if row[0] is not None:
            dataset = normalize_dataset_name(row[0])
        model, relation = normalize_classification_model(row[1])
        if dataset not in PLOT_DATASETS or model is None:
            continue
        values = {
            "c_acc": pd.to_numeric(row[2], errors="coerce"),
            "c_f1": pd.to_numeric(row[3], errors="coerce"),
            "y_acc": pd.to_numeric(row[4], errors="coerce"),
            "y_f1": pd.to_numeric(row[5], errors="coerce"),
        }
        if all(pd.isna(v) for v in values.values()):
            continue
        rows.append({
            "dataset": dataset,
            "model": model,
            "variant": "+ relation" if relation else "base",
            **values,
        })
    return pd.DataFrame(rows)


def plot_classification_metric_group(comp_df, metric_prefix, title, stem):
    datasets = [dataset for dataset in PLOT_DATASETS if dataset in set(comp_df["dataset"])]
    if not datasets:
        return []
    model_order = ["CBM", "indCBM", "jointCBM", "CEM", "ProbCBM", "ECBM", "SCBM"]
    present_models = [model for model in model_order if model in set(comp_df["model"])]
    if not present_models:
        return []

    fig, axes = plt.subplots(len(datasets), 2, figsize=(7.6, 2.15 * len(datasets)), constrained_layout=False)
    axes = np.atleast_2d(axes)
    width = 0.34
    x = np.arange(len(present_models))
    for row_idx, dataset in enumerate(datasets):
        subset = comp_df[comp_df["dataset"].eq(dataset)].set_index(["model", "variant"])
        for col_idx, (metric_suffix, ylabel) in enumerate([("acc", "Accuracy"), ("f1", "F1")]):
            metric = f"{metric_prefix}_{metric_suffix}"
            ax = axes[row_idx, col_idx]
            base_values = [
                subset.loc[(model, "base"), metric] if (model, "base") in subset.index else np.nan
                for model in present_models
            ]
            relation_values = [
                subset.loc[(model, "+ relation"), metric] if (model, "+ relation") in subset.index else np.nan
                for model in present_models
            ]
            ax.bar(x - width / 2, base_values, width=width, color=COL_BASE_BAR, label="Base")
            ax.bar(x + width / 2, relation_values, width=width, color=COL_RELATION_BAR, label="+ plugin")
            ax.set_xticks(x)
            ax.set_xticklabels(present_models, rotation=18, ha="right")
            ax.set_ylim(0.0, 1.03)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{dataset.upper()} · {ylabel}", pad=3)
            set_common_axis_style(ax)
    axes[0, 0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.18), ncol=2)
    fig.suptitle(title, y=1.01, fontsize=10, fontweight="bold")
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.10, top=0.83, wspace=0.28, hspace=0.60)

    pdf_dir = FIGURE_ROOT / "pdf"
    png_dir = FIGURE_ROOT / "png"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = pdf_dir / f"G. {stem}.pdf"
    png_path = png_dir / f"G. {stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    return [pdf_path, png_path]


def plot_comparison_classification(path=ROOT / "experimental-results-colorized.xlsx"):
    if not Path(path).exists():
        print(f"[SKIP] comparison classification source not found: {Path(path).relative_to(ROOT) if Path(path).is_absolute() else path}")
        return []
    comp_df = read_comparison_classification_rows(path)
    if comp_df.empty:
        return []
    saved_paths = []
    saved_paths.extend(plot_classification_metric_group(
        comp_df,
        "c",
        "Comparison concept prediction with relation plugin",
        "comparison_classification_concept_plugin",
    ))
    saved_paths.extend(plot_classification_metric_group(
        comp_df,
        "y",
        "Comparison task prediction with relation plugin",
        "comparison_classification_task_plugin",
    ))
    return saved_paths


def canonical_method_name(model_value, source_path=""):
    if model_value is None or pd.isna(model_value):
        return "recbm" if str(source_path).startswith("eval_results/") else None
    value = str(model_value).strip().lower()
    aliases = {
        "jcbm": "jointcbm",
        "jointcbm": "jointcbm",
        "joint_cbm": "jointcbm",
        "ind_cbm": "indcbm",
        "icbm": "indcbm",
        "recbm": "recbm",
        "cbm": "cbm",
        "indcbm": "indcbm",
        "cem": "cem",
        "probcbm": "probcbm",
        "ecbm": "ecbm",
        "scbm": "scbm",
    }
    return aliases.get(value, value)


def method_metric_columns(corruption_type, metric_kind, method_key):
    is_recbm = method_key == "recbm"
    if corruption_type in {"intervention_concept", "recovery_concept"}:
        if metric_kind == "task":
            if is_recbm:
                return ["y_raw_intervene_on_c_refined_h2_acc"]
            return ["y_raw_intervene_on_c_h1_acc"]
        if is_recbm:
            return ["c_raw_intervene_on_c_refined_f1", "c_raw_intervene_on_c_f1"]
        return ["c_raw_intervene_on_c_f1"]
    raise ValueError(f"Unsupported comparison type: {corruption_type}")


def first_existing_column(df, columns):
    for column in columns:
        if column in df.columns:
            return column
    return None


def metric_value_for_row(row, metric_kind):
    method_key = row["method_key"]
    for column in method_metric_columns(row["corruption_type"], metric_kind, method_key):
        if column in row.index and pd.notna(row[column]):
            return pd.to_numeric(row[column], errors="coerce")
    return np.nan


def plot_concept_method_metric_comparison(results, corruption_type, metric_kind):
    subset = results[
        results["dataset"].isin(PLOT_DATASETS)
        & results["corruption_type"].eq(corruption_type)
    ].copy()
    if subset.empty:
        return []

    subset["method_key"] = [
        canonical_method_name(model, source_path)
        for model, source_path in zip(subset.get("model", pd.Series([np.nan] * len(subset))), subset["source_path"])
    ]
    subset = subset[subset["method_key"].isin(METHOD_ORDER)].copy()
    if subset.empty:
        return []

    subset["metric_value"] = subset.apply(lambda row: metric_value_for_row(row, metric_kind), axis=1)
    subset = subset[pd.to_numeric(subset["metric_value"], errors="coerce").notna()]
    if subset.empty:
        return []

    experiment_title_map = {
        "intervention_concept": "Concept intervention",
        "recovery_concept": "Concept recovery",
    }
    metric_title_map = {
        "concept": ("Concept F1", "concept_f1"),
        "task": ("Task accuracy", "task_acc"),
    }
    ylabel, metric_stem = metric_title_map[metric_kind]
    title = f"{experiment_title_map[corruption_type]}: {ylabel} by method"

    datasets = [dataset for dataset in PLOT_DATASETS if dataset in set(subset["dataset"])]
    ncols = min(3, max(1, len(datasets)))
    nrows = int(np.ceil(len(datasets) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.55 * ncols, 2.35 * nrows + 0.65), sharex=True, constrained_layout=False)
    flat_axes = np.atleast_1d(axes).ravel()
    legend_handles = {}

    for ax, dataset in zip(flat_axes, datasets):
        dataset_df = subset[subset["dataset"].eq(dataset)]
        values_for_ylim = []
        for method in METHOD_ORDER:
            method_df = dataset_df[dataset_df["method_key"].eq(method)]
            if method_df.empty:
                continue
            curve = (
                method_df[["ratio", "metric_value"]]
                .dropna()
                .groupby("ratio", as_index=False)["metric_value"]
                .mean()
                .sort_values("ratio")
            )
            if curve.empty:
                continue
            values_for_ylim.append(curve["metric_value"].values)
            line, = ax.plot(
                curve["ratio"],
                curve["metric_value"],
                marker=METHOD_MARKER[method],
                markersize=MARKER_SIZE,
                linewidth=MAIN_LINE_WIDTH if method == "recbm" else LINE_WIDTH,
                color=METHOD_COLOR[method],
                alpha=0.94,
                label=METHOD_LABEL[method],
            )
            legend_handles.setdefault(method, line)

        ax.set_title(dataset.upper(), pad=3)
        ax.set_xlabel("Intervention ratio")
        ax.set_ylabel(ylabel)
        ticks, ticklabels = sparse_ratio_ticks(dataset_df["ratio"].values if not dataset_df.empty else np.array([0.0, 1.0]))
        ax.set_xticks(ticks)
        ax.set_xticklabels(ticklabels)
        if values_for_ylim:
            joined = np.concatenate(values_for_ylim)
            ax.set_ylim(max(0.0, float(np.nanmin(joined)) - 0.06), min(1.03, float(np.nanmax(joined)) + 0.06))
        else:
            ax.set_ylim(0.0, 1.03)
        set_common_axis_style(ax)

    handles = [legend_handles[m] for m in METHOD_ORDER if m in legend_handles]

    for ax in flat_axes[len(datasets):]:
        ax.axis("off")
    labels = [METHOD_LABEL[m] for m in METHOD_ORDER if m in legend_handles]
    if handles:
        fig.legend(
            handles,
            labels,
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.955),
            ncol=4,
            handlelength=1.6,
            columnspacing=1.0,
            handletextpad=0.35,
        )
    fig.suptitle(title, y=1.015, fontsize=10.5, fontweight="bold")
    fig.text(
        0.5,
        0.018,
        "Comparison baselines use pre-plugin intervention outputs; ReCBM uses its refined prediction.",
        ha="center",
        va="bottom",
        fontsize=6.8,
        color="#666666",
    )
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.115, top=0.83, wspace=0.30, hspace=0.42)

    out_dir_pdf = FIGURE_ROOT / "pdf" / "concept_intervention_recovery_comparison"
    out_dir_png = FIGURE_ROOT / "png" / "concept_intervention_recovery_comparison"
    out_dir_pdf.mkdir(parents=True, exist_ok=True)
    out_dir_png.mkdir(parents=True, exist_ok=True)
    prefix = "H.1" if corruption_type == "intervention_concept" and metric_kind == "concept" else \
        "H.2" if corruption_type == "intervention_concept" else \
        "H.3" if metric_kind == "concept" else "H.4"
    stem = f"{prefix} {corruption_type}_{metric_stem}_baseline_methods"
    pdf_path = out_dir_pdf / f"{stem}.pdf"
    png_path = out_dir_png / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    return [pdf_path, png_path]


def plot_intervention_method_comparison(results):
    saved_paths = []
    for corruption_type in ["intervention_concept", "recovery_concept"]:
        for metric_kind in ["concept", "task"]:
            saved_paths.extend(plot_concept_method_metric_comparison(results, corruption_type, metric_kind))
    return saved_paths

MERGE_METHOD_ORDER = ["cbm", "indcbm", "jointcbm", "cem", "probcbm", "ecbm", "scbm", "recbm"]
MERGE_EXPERIMENT_ORDER = [
    "flip",
    "missing",
    "intervention_concept",
    "intervention_uncertainty",
    "recovery_concept",
    "recovery_uncertainty",
    "random_uncertainty_recovery",
]
MERGE_EXPERIMENT_STEM = {
    "flip": "flip",
    "missing": "missing",
    "intervention_concept": "intervention_c",
    "intervention_uncertainty": "intervention_u",
    "recovery_concept": "recovery_c",
    "recovery_uncertainty": "recovery_u",
    "random_uncertainty_recovery": "random_intervention_uncertainty",
}


def filter_merge_experiment_subset(results, dataset, corruption_type):
    subset = results[
        results["dataset"].eq(dataset)
        & results["corruption_type"].eq(corruption_type)
    ].copy()
    if subset.empty:
        return subset
    if corruption_type == "flip" and "flip_mode" in subset.columns:
        subset = subset[subset["flip_mode"].fillna("").astype(str).isin(["hard"])]
    if corruption_type == "missing" and "missing_value" in subset.columns:
        subset = subset[subset["missing_value"].fillna(0.5).eq(0.5)]
    if "correct_only" in subset.columns:
        subset = subset[~subset["correct_only"].fillna(False).astype(bool)]
    subset["method_key"] = [
        canonical_method_name(model, source_path)
        for model, source_path in zip(
            subset.get("model", pd.Series([np.nan] * len(subset))),
            subset.get("source_path", pd.Series([""] * len(subset))),
        )
    ]
    return subset[subset["method_key"].isin(MERGE_METHOD_ORDER)].copy()


def merge_metric_columns(corruption_type, metric_kind, method_key):
    is_recbm = method_key == "recbm"
    if corruption_type in {"flip", "missing"}:
        if metric_kind == "task":
            after = ["y_raw_corrupted_refined_h2_acc"] if is_recbm else ["y_raw_corrupted_refined_h1_acc"]
            before = ["y_raw_corrupted_h2_acc"] if is_recbm else ["y_raw_corrupted_h1_acc"]
            return "Corrupted", before, "Refined", after
        return "Corrupted", ["c_raw_corrupted_f1"], "Refined", ["c_raw_corrupted_refined_f1"]
    if corruption_type in {"intervention_concept", "recovery_concept"}:
        if metric_kind == "task":
            after = ["y_raw_intervene_on_c_refined_h2_acc"] if is_recbm else ["y_raw_intervene_on_c_refined_h1_acc", "y_raw_intervene_on_c_h1_acc"]
            before = ["y_raw_refined_h2_acc"] if is_recbm else ["y_raw_refined_h1_acc", "y_raw_h1_acc"]
            return "Initial refined", before, "Intervened", after
        return "Initial refined", ["c_raw_refined_f1", "c_raw_f1"], "Intervened", ["c_raw_intervene_on_c_refined_f1", "c_raw_intervene_on_c_f1"]
    if corruption_type in {"intervention_uncertainty", "recovery_uncertainty"}:
        if metric_kind == "task":
            after = ["y_raw_intervene_on_u_refined_h2_acc"] if is_recbm else ["y_raw_intervene_on_u_refined_h1_acc"]
            before = ["y_raw_refined_h2_acc"] if is_recbm else ["y_raw_refined_h1_acc", "y_raw_h1_acc"]
            return "Initial refined", before, "Intervened", after
        return "Initial refined", ["c_raw_refined_f1", "c_raw_f1"], "Intervened", ["c_raw_intervene_on_u_refined_f1"]
    if corruption_type == "random_uncertainty_recovery":
        if metric_kind == "task":
            after = ["y_raw_random_u_refined_h2_acc"] if is_recbm else ["y_raw_random_u_refined_h1_acc", "y_raw_random_u_refined_h2_acc"]
            before = ["y_raw_refined_h2_acc"] if is_recbm else ["y_raw_refined_h1_acc", "y_raw_h1_acc"]
            return "Initial refined", before, "Random uncertainty", after
        return "Initial refined", ["c_raw_refined_f1", "c_raw_f1"], "Random uncertainty", ["c_raw_random_u_refined_f1"]
    raise ValueError(f"Unsupported merge experiment: {corruption_type}")


def curve_for_method(method_df, corruption_type, metric_kind, method_key):
    before_label, before_candidates, after_label, after_candidates = merge_metric_columns(corruption_type, metric_kind, method_key)
    before_col = first_existing_column(method_df, before_candidates)
    after_col = first_existing_column(method_df, after_candidates)
    if before_col is None or after_col is None:
        return None
    curve = method_df[["ratio", before_col, after_col]].copy()
    curve[before_col] = pd.to_numeric(curve[before_col], errors="coerce")
    curve[after_col] = pd.to_numeric(curve[after_col], errors="coerce")
    curve = curve.dropna(subset=["ratio", before_col, after_col])
    if curve.empty:
        return None
    curve = curve.groupby("ratio", as_index=False)[[before_col, after_col]].mean().sort_values("ratio")
    return curve, before_col, after_col, before_label, after_label


def plot_dataset_experiment_merged(results, dataset, corruption_type):
    subset = filter_merge_experiment_subset(results, dataset, corruption_type)
    if subset.empty:
        return []
    methods = [method for method in MERGE_METHOD_ORDER if method in set(subset["method_key"])]
    if not methods:
        return []

    fig, axes = plt.subplots(len(methods), 2, figsize=(7.6, 1.42 * len(methods) + 0.55), sharex=False, constrained_layout=False)
    axes = np.atleast_2d(axes)
    xlabel = {
        "flip": "Flip ratio",
        "missing": "Missing ratio",
        "intervention_concept": "Intervention ratio",
        "intervention_uncertainty": "Intervention ratio",
        "recovery_concept": "Recovery ratio",
        "recovery_uncertainty": "Recovery ratio",
        "random_uncertainty_recovery": "Uncertainty intervention ratio",
    }[corruption_type]

    legend_handles = None
    for row_idx, method in enumerate(methods):
        method_df = subset[subset["method_key"].eq(method)]
        for col_idx, (metric_kind, ylabel) in enumerate([("task", "Task accuracy"), ("concept", "Concept F1")]):
            ax = axes[row_idx, col_idx]
            curve_info = curve_for_method(method_df, corruption_type, metric_kind, method)
            if curve_info is None:
                ax.axis("off")
                continue
            curve, before_col, after_col, before_label, after_label = curve_info
            x = curve["ratio"].values
            line_before, = ax.plot(
                x,
                curve[before_col].values,
                marker="o",
                markersize=MARKER_SIZE - 0.3,
                linewidth=CLEAN_LINE_WIDTH,
                linestyle="--",
                color=COL_CORRUPTED,
                alpha=0.9,
                label=before_label,
            )
            line_after, = ax.plot(
                x,
                curve[after_col].values,
                marker="s" if metric_kind == "task" else "D",
                markersize=MARKER_SIZE - 0.1,
                linewidth=MAIN_LINE_WIDTH,
                color=COL_REF_H1 if metric_kind == "task" else COL_CONCEPT,
                alpha=0.94,
                label=after_label,
            )
            ax.fill_between(
                x,
                curve[before_col].values,
                curve[after_col].values,
                color=COL_FILL if metric_kind == "task" else COL_CONCEPT,
                alpha=0.10,
                linewidth=0,
            )
            ticks, ticklabels = sparse_ratio_ticks(x)
            ax.set_xticks(ticks)
            ax.set_xticklabels(ticklabels)
            ax.set_xlabel(xlabel if row_idx == len(methods) - 1 else "")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{METHOD_LABEL.get(method, method)} · {ylabel}", pad=2)
            ax.set_ylim(y_min_for(curve[before_col], curve[after_col]), 1.03)
            set_common_axis_style(ax)
            if legend_handles is None:
                legend_handles = [line_before, line_after]

    if legend_handles:
        fig.legend(
            legend_handles,
            [h.get_label() for h in legend_handles],
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.982),
            ncol=2,
            handlelength=1.7,
            columnspacing=1.0,
        )
    fig.suptitle(f"{dataset.upper()} · {EXPERIMENT_LABEL[corruption_type]} · all methods", y=1.008, fontsize=10.5, fontweight="bold")
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.055, top=0.925, wspace=0.26, hspace=0.72)

    out_dir = FIGURE_ROOT / "png" / dataset / "merge_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{MERGE_EXPERIMENT_STEM[corruption_type]}.png"
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    return [png_path]


def plot_dataset_eval_merged_results(results):
    saved_paths = []
    for dataset in PLOT_DATASETS:
        for corruption_type in MERGE_EXPERIMENT_ORDER:
            saved_paths.extend(plot_dataset_experiment_merged(results, dataset, corruption_type))
    return saved_paths


def main():
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    results = load_tsv_results()
    print_tsv_summary(results)

    saved_paths = []
    plottable = results[
        results["dataset"].isin(PLOT_DATASETS)
        & results["corruption_type"].isin({
            "flip", "missing", "intervention_concept", "intervention_uncertainty",
            "recovery_concept", "recovery_uncertainty", "random_uncertainty_recovery"
        })
    ]
    for _, subset in plottable.groupby("source_path", dropna=False):
        saved_paths.extend(plot_required_two_panel(subset))

    saved_paths.extend(plot_comparison_classification())
    saved_paths.extend(plot_intervention_method_comparison(results))
    saved_paths.extend(plot_dataset_eval_merged_results(results))

    print("\nSaved figures:")
    for path in saved_paths:
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
