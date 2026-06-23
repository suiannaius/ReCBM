# pip install openpyxl

import re
from pathlib import Path
from openpyxl import load_workbook
from openpyxl.styles import PatternFill

INPUT_XLSX = "/home/suian/CBM/experimental-results.xlsx"
OUTPUT_XLSX = "/home/suian/CBM/experimental-results-colorized.xlsx"
GREEN_FILL = PatternFill(fill_type="solid", fgColor="C6EFCE")
RED_FILL = PatternFill(fill_type="solid", fgColor="F4CCCC")
YELLOW_FILL = PatternFill(fill_type="solid", fgColor="FFF2CC")

# (left, right, green_when)
# Plain names come from the second header row; composite names are top_header__sub_header.
CORRUPTION_TASK_CANDIDATES = [
    ("raw_cor_h2", "raw_cor_ref_h2", "lt"),
    ("raw_cor", "raw_cor_ref", "lt"),
]
INTERVENTION_TASK_CANDIDATES = [
    ("raw_refined_h2", "raw_intervene_refined_h2", "lt"),
    ("raw_refined", "raw_intervene_refined", "lt"),
    ("raw_ref", "raw_intervene_ref", "lt"),
]
RANDOM_U_TASK_CANDIDATES = [
    ("raw_refined_h2", "raw_random_u_refined_h2", "lt"),
    ("raw_refined_h2", "raw_intervene_refined_h2", "lt"),
]

CORRUPTION_OPTIONAL_COMPARISONS = [
    ("raw_cor", "raw_cor_ref", "lt"),
    ("masked_c_raw_cor__l1", "masked_c_raw_cor_ref__l1", "gt"),
]
INTERVENTION_OPTIONAL_COMPARISONS = [
    ("raw_refined", "raw_intervene_refined", "lt"),
    ("raw_ref", "raw_intervene_ref", "lt"),
]
RANDOM_U_OPTIONAL_CANDIDATES = [
    ("raw_refined", "raw_random_u_refined", "lt"),
    ("raw_refined", "raw_intervene_refined", "lt"),
    ("raw_ref", "raw_intervene_ref", "lt"),
]

TRANSITION_LEFT_NAMES = {"correct2wrong", "correct_to_wrong", "correct_to_wrong_rate"}
TRANSITION_RIGHT_NAMES = {"wrong2correct", "wrong_to_correct", "wrong_to_correct_rate"}


def normalize_name(x):
    if x is None:
        return ""
    text = str(x).strip().lower()
    text = re.sub(r"\s+", "_", text)
    return text


def to_float(x):
    if x is None:
        return None
    try:
        return float(x)
    except Exception:
        try:
            return float(str(x).strip())
        except Exception:
            return None


def row_values(ws, row):
    return [normalize_name(ws.cell(row, col).value) for col in range(1, ws.max_column + 1)]


def all_header_targets():
    targets = set(TRANSITION_LEFT_NAMES | TRANSITION_RIGHT_NAMES)
    comparison_groups = [
        CORRUPTION_TASK_CANDIDATES,
        INTERVENTION_TASK_CANDIDATES,
        RANDOM_U_TASK_CANDIDATES,
        CORRUPTION_OPTIONAL_COMPARISONS,
        INTERVENTION_OPTIONAL_COMPARISONS,
        RANDOM_U_OPTIONAL_CANDIDATES,
    ]
    for comparisons in comparison_groups:
        for left, right, _ in comparisons:
            targets.add(left)
            targets.add(right)
    return targets


def header_names_for_rows(ws, top_row, sub_row=None):
    names = set()
    current_group = ""
    for col in range(1, ws.max_column + 1):
        group = normalize_name(ws.cell(top_row, col).value)
        sub = normalize_name(ws.cell(sub_row, col).value) if sub_row is not None else ""
        if group:
            current_group = group
            names.add(group)
        if sub:
            names.add(sub)
        if current_group and sub:
            names.add(f"{current_group}__{sub}")
    return names


def find_header_rows(ws, max_scan_rows=30):
    targets = all_header_targets()
    for top in range(1, min(ws.max_row, max_scan_rows) + 1):
        upper = row_values(ws, top)
        if top < ws.max_row:
            lower = row_values(ws, top + 1)
            composites = set()
            current_group = ""
            for group, sub in zip(upper, lower):
                if group:
                    current_group = group
                if current_group and sub:
                    composites.add(f"{current_group}__{sub}")
            if targets.intersection(set(lower) | composites):
                return top, top + 1
        if targets.intersection(set(upper)):
            return top, None
    return None, None


def build_col_map(ws, top_row, sub_row):
    col_map = {}
    current_group = ""
    for col in range(1, ws.max_column + 1):
        group = normalize_name(ws.cell(top_row, col).value)
        sub = normalize_name(ws.cell(sub_row, col).value) if sub_row is not None else ""
        if group:
            current_group = group
            col_map.setdefault(group, col)
        if sub:
            col_map.setdefault(sub, col)
        if sub and current_group:
            col_map.setdefault(f"{current_group}__{sub}", col)
    return col_map


def matching_pairs(col_map, left, right):
    # Composite keys target one exact pair, e.g. masked_c_raw_cor__l1.
    if "__" in left or "__" in right:
        return [(col_map[left], col_map[right])] if left in col_map and right in col_map else []

    # Plain keys are second-row labels. Compare every pair that shares the same top-level metric group.
    pairs = []
    suffix_left = f"__{left}"
    for key_left, col_left in col_map.items():
        if not key_left.endswith(suffix_left):
            continue
        group = key_left[: -len(suffix_left)]
        key_right = f"{group}__{right}"
        if key_right in col_map:
            pairs.append((col_left, col_map[key_right]))
    return pairs


def first_matching_comparison(col_map, candidates):
    for comparison in candidates:
        left, right, _ = comparison
        if matching_pairs(col_map, left, right):
            return comparison
    return None


def classify_sheet(ws, col_map=None):
    title = normalize_name(ws.title)
    if "classification" in title:
        return None
    if ("comp" in title or "comparison" in title or title.startswith("com")) and (
        "rec" in title or "intervene" in title or "intervention" in title or "recovery" in title
    ):
        return "intervention"
    if ("comp" in title or "comparison" in title or title.startswith("com")) and (
        "flip" in title or "miss" in title or "missing" in title
    ):
        return "corruption"
    if "flip" in title or "missing" in title:
        return "corruption"
    if "app" in title or "random" in title:
        return "random_u"
    if "intervene" in title or "intervention" in title or title.startswith("rec") or "recovery" in title:
        return "intervention"
    if col_map is not None:
        if first_matching_comparison(col_map, CORRUPTION_TASK_CANDIDATES):
            return "corruption"
        if first_matching_comparison(col_map, INTERVENTION_TASK_CANDIDATES):
            return "intervention"
        if first_matching_comparison(col_map, RANDOM_U_TASK_CANDIDATES):
            return "random_u"
    return None


def sheet_rules(ws, col_map):
    kind = classify_sheet(ws, col_map)
    if kind == "corruption":
        required = first_matching_comparison(col_map, CORRUPTION_TASK_CANDIDATES)
        if required is None:
            required = CORRUPTION_TASK_CANDIDATES[0]
        optional = [comparison for comparison in CORRUPTION_OPTIONAL_COMPARISONS if comparison != required]
        return [required], optional
    if kind == "intervention":
        required = first_matching_comparison(col_map, INTERVENTION_TASK_CANDIDATES)
        if required is None:
            required = INTERVENTION_TASK_CANDIDATES[0]
        optional = [comparison for comparison in INTERVENTION_OPTIONAL_COMPARISONS if comparison != required]
        return [required], optional
    if kind == "random_u":
        required = first_matching_comparison(col_map, RANDOM_U_TASK_CANDIDATES)
        if required is None:
            required = RANDOM_U_TASK_CANDIDATES[0]
        optional = []
        optional_match = first_matching_comparison(col_map, RANDOM_U_OPTIONAL_CANDIDATES)
        if optional_match is not None:
            optional.append(optional_match)
        return [required], optional
    return [], []


def format_headers(col_map):
    return ", ".join(sorted(col_map))


def require_pairs(ws, col_map, comparisons):
    resolved = []
    for left, right, green_when in comparisons:
        pairs = matching_pairs(col_map, left, right)
        if not pairs:
            raise KeyError(
                f"[{ws.title}] missing required comparison {left} / {right}. "
                f"Detected headers: {format_headers(col_map)}"
            )
        resolved.append((left, right, green_when, pairs))
    return resolved


def _transition_name_match(name, candidates):
    short_name = name.split("__")[-1]
    return short_name in candidates or any(short_name.endswith(f"_{candidate}") for candidate in candidates)


def matching_transition_pairs(col_map):
    left_cols = []
    right_cols = []
    for key, col in col_map.items():
        if _transition_name_match(key, TRANSITION_LEFT_NAMES):
            left_cols.append((key, col))
        if _transition_name_match(key, TRANSITION_RIGHT_NAMES):
            right_cols.append((key, col))

    pairs = []
    used_right_cols = set()
    for key_left, col_left in left_cols:
        group_left = key_left.rsplit("__", 1)[0] if "__" in key_left else ""
        matched = False
        for key_right, col_right in right_cols:
            if col_right in used_right_cols:
                continue
            group_right = key_right.rsplit("__", 1)[0] if "__" in key_right else ""
            if group_left == group_right:
                pairs.append((col_left, col_right))
                used_right_cols.add(col_right)
                matched = True
                break
        if not matched:
            for _, col_right in right_cols:
                if col_right not in used_right_cols:
                    pairs.append((col_left, col_right))
                    used_right_cols.add(col_right)
                    break
    return pairs


def _values_equal(val_left, val_right):
    return abs(val_left - val_right) <= 1e-12


def color_pair_by_row(ws, col_left, col_right, start_row, green_when):
    for row in range(start_row, ws.max_row + 1):
        left = ws.cell(row, col_left)
        right = ws.cell(row, col_right)
        val_left, val_right = to_float(left.value), to_float(right.value)
        if val_left is None or val_right is None:
            continue
        if _values_equal(val_left, val_right):
            fill = YELLOW_FILL
        else:
            is_green = val_left < val_right if green_when == "lt" else val_left > val_right
            fill = GREEN_FILL if is_green else RED_FILL
        left.fill = fill
        right.fill = fill


def color_transition_pair_by_row(ws, col_correct2wrong, col_wrong2correct, start_row):
    for row in range(start_row, ws.max_row + 1):
        correct2wrong = ws.cell(row, col_correct2wrong)
        wrong2correct = ws.cell(row, col_wrong2correct)
        val_correct2wrong = to_float(correct2wrong.value)
        val_wrong2correct = to_float(wrong2correct.value)
        if val_correct2wrong is None or val_wrong2correct is None:
            continue
        if _values_equal(val_wrong2correct, val_correct2wrong):
            fill = YELLOW_FILL
        elif val_wrong2correct > val_correct2wrong:
            fill = GREEN_FILL
        else:
            fill = RED_FILL
        correct2wrong.fill = fill
        wrong2correct.fill = fill


def color_correct2wrong_vs_wrong2correct(ws, col_map, start_row):
    pairs = matching_transition_pairs(col_map)
    if not pairs:
        print("  [MISS] correct2wrong / wrong2correct")
        return
    for col_correct2wrong, col_wrong2correct in pairs:
        color_transition_pair_by_row(ws, col_correct2wrong, col_wrong2correct, start_row)
    print(f"  [OK] wrong2correct > correct2wrong x{len(pairs)}")


def process_workbook(input_path, output_path):
    wb = load_workbook(input_path)
    for ws in wb.worksheets:
        top_row, sub_row = find_header_rows(ws)
        if top_row is None:
            if classify_sheet(ws) is not None:
                raise KeyError(f"[{ws.title}] could not find result headers in first 30 rows.")
            print(f"[SKIP] {ws.title}: 未找到相关表头")
            continue
        col_map = build_col_map(ws, top_row, sub_row)
        required_comparisons, optional_comparisons = sheet_rules(ws, col_map)
        if not required_comparisons and not optional_comparisons:
            print(f"[SKIP] {ws.title}: 非 ReCBM 结果 sheet")
            continue

        start_row = (sub_row or top_row) + 1
        header_desc = f"{top_row},{sub_row}" if sub_row is not None else f"{top_row}"
        print(f"[PROCESS] {ws.title}: header_rows={header_desc}")

        for left, right, green_when, pairs in require_pairs(ws, col_map, required_comparisons):
            for col_left, col_right in pairs:
                color_pair_by_row(ws, col_left, col_right, start_row, green_when)
            print(f"  [OK] REQUIRED {left} vs {right} ({green_when}) x{len(pairs)}")

        for left, right, green_when in optional_comparisons:
            pairs = matching_pairs(col_map, left, right)
            if not pairs:
                print(f"  [MISS] optional {left} / {right}")
                continue
            for col_left, col_right in pairs:
                color_pair_by_row(ws, col_left, col_right, start_row, green_when)
            print(f"  [OK] optional {left} vs {right} ({green_when}) x{len(pairs)}")
        color_correct2wrong_vs_wrong2correct(ws, col_map, start_row)
    wb.save(output_path)
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    process_workbook(Path(INPUT_XLSX), Path(OUTPUT_XLSX))
