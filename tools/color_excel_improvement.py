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
# plain names come from the second header row; composite names are top_header__sub_header.
COMPARISONS = [
    ("raw_cor_h1", "raw_cor_ref_h1", "lt"),
    ("raw_cor", "raw_cor_ref", "lt"),
    ("raw_refined_h1", "raw_intervene_refined_h1", "lt"),
    ("raw_refined", "raw_intervene_refined", "lt"),
    ("raw_ref", "raw_intervene_ref", "lt"),
    ("masked_c_raw_cor__l1", "masked_c_raw_cor_ref__l1", "gt"),
]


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


def find_header_rows(ws, max_scan_rows=30):
    targets = {name for pair in COMPARISONS for name in pair[:2]}
    for top in range(1, min(ws.max_row - 1, max_scan_rows) + 1):
        upper = row_values(ws, top)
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
    return None, None


def build_col_map(ws, top_row, sub_row):
    col_map = {}
    current_group = ""
    for col in range(1, ws.max_column + 1):
        group = normalize_name(ws.cell(top_row, col).value)
        sub = normalize_name(ws.cell(sub_row, col).value)
        if group:
            current_group = group
        if sub and current_group:
            col_map[f"{current_group}__{sub}"] = col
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


def color_pair_by_row(ws, col_left, col_right, start_row, green_when):
    for row in range(start_row, ws.max_row + 1):
        left = ws.cell(row, col_left)
        right = ws.cell(row, col_right)
        val_left, val_right = to_float(left.value), to_float(right.value)
        if val_left is None or val_right is None:
            continue
        if val_left == val_right:
            fill = YELLOW_FILL
        else:
            is_green = val_left < val_right if green_when == "lt" else val_left > val_right
            fill = GREEN_FILL if is_green else RED_FILL
        left.fill = fill
        right.fill = fill


def process_workbook(input_path, output_path):
    wb = load_workbook(input_path)
    for ws in wb.worksheets:
        top_row, sub_row = find_header_rows(ws)
        if top_row is None:
            print(f"[SKIP] {ws.title}: 未找到相关双行表头")
            continue
        col_map = build_col_map(ws, top_row, sub_row)
        print(f"[PROCESS] {ws.title}: header_rows={top_row},{sub_row}")
        for left, right, green_when in COMPARISONS:
            pairs = matching_pairs(col_map, left, right)
            if not pairs:
                print(f"  [MISS] {left} / {right}")
                continue
            for col_left, col_right in pairs:
                color_pair_by_row(ws, col_left, col_right, sub_row + 1, green_when)
            print(f"  [OK] {left} vs {right} ({green_when}) x{len(pairs)}")
    wb.save(output_path)
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    process_workbook(Path(INPUT_XLSX), Path(OUTPUT_XLSX))
