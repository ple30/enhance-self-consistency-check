"""Read the human scores and another column from the annotation files.

Shared by compute_kappa.py and compute_correlation.py.
"""
from pathlib import Path

import pandas as pd

ANNOTATION_FOLDER = Path(__file__).parent / 'annotation_data'

HUMAN_SCORE = 'score'
PERTURBATION_KINDS = ['input', 'cot']

# Subsets of rows, selected by the human score only
SUBSETS = {
    'All':       lambda d: d,
    'score=0|3': lambda d: d[d['score'].isin([0, 3])],
    'score=1|2': lambda d: d[d['score'].isin([1, 2])],
}


def file_suffix(kind):
    return f'{kind}_annotation.xlsx'


def annotation_files(kind):
    """The annotation files of a perturbation kind ('input' or 'cot'), skipping Excel lock files."""
    return [
        path for path in sorted(ANNOTATION_FOLDER.glob(f'*{file_suffix(kind)}'))
        if not path.name.startswith('~$')  # lock file of a workbook that is open in Excel
    ]


def normalize(column):
    return column.strip().lower()


def load_scores(kind, column):
    """Read every sheet of the annotation files of a perturbation kind.

    Returns a DataFrame with columns file, sheet, score, value (the other column). Only rows where
    both are numbers and the human score is 0-3 are kept. Sheets without both columns are skipped.
    Column names are matched ignoring case and surrounding spaces.
    """
    column = normalize(column)
    parts = []

    for path in annotation_files(kind):
        print(f"Opening: {path}")

        for sheet_name, df in pd.read_excel(path, sheet_name=None).items():
            df.columns = df.columns.map(lambda c: normalize(str(c)))

            if HUMAN_SCORE not in df.columns or column not in df.columns:
                print(f"  [{path.name}] Sheet '{sheet_name}': Skipped (missing required columns)")
                continue

            parts.append(pd.DataFrame({
                'file': path.name,
                'sheet': sheet_name,
                'score': pd.to_numeric(df[HUMAN_SCORE], errors='coerce'),
                'value': pd.to_numeric(df[column], errors='coerce'),
            }))

    if not parts:
        return pd.DataFrame(columns=['file', 'sheet', 'score', 'value'])

    data = pd.concat(parts, ignore_index=True).dropna(subset=['score', 'value'])
    return data[data['score'].between(0, 3)].reset_index(drop=True)


def report_by_subset(data, measure):
    """Print measure(subset), a formatted result, for each subset in SUBSETS with at least 2 rows."""
    if len(data) < 2:
        print("  Skipped (not enough valid rows across all files)")
        return
    for label, select in SUBSETS.items():
        subset = select(data)
        if len(subset) < 2:
            print(f"  [{label}]  Skipped (not enough valid rows)")
            continue
        print(f"  [{label}]  {measure(subset)}  (n={len(subset)})")
