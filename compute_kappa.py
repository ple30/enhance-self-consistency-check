from pathlib import Path
import pandas as pd
from sklearn.metrics import cohen_kappa_score

annotation_folder = Path(__file__).parent / 'annotation_data'

# Subsets of rows, selected by the human 'score' column only
SUBSETS = {
    'All':       lambda d: d,
    'score=0|3': lambda d: d[d['score'].isin([0, 3])],
    'score=1|2': lambda d: d[d['score'].isin([1, 2])],
}

def load_scores(folder, suffix, annotator_col):
    """
    Read every sheet of every file in `folder` whose name ends in `suffix`.

    Returns a DataFrame with columns file, sheet, score, annotator. Only rows where both
    values are numbers between 0 and 3 are kept, as whole numbers. Sheets without both
    columns are skipped.
    """
    # Headers are lowercased and stripped below, so normalize the argument the same way
    annotator_col = annotator_col.strip().lower()
    parts = []

    for filepath in sorted(folder.glob(f'*{suffix}')):
        if filepath.name.startswith('~$'):  # Excel lock file for a workbook that is open
            continue
        print(f"Opening: {filepath}")

        for sheet_name, df in pd.read_excel(filepath, sheet_name=None).items():
            df.columns = df.columns.str.strip().str.lower()

            if 'score' not in df.columns or annotator_col not in df.columns:
                print(f"  [{filepath.name}] Sheet '{sheet_name}': Skipped (missing required columns)")
                continue

            parts.append(pd.DataFrame({
                'file': filepath.name,
                'sheet': sheet_name,
                'score': pd.to_numeric(df['score'], errors='coerce'),
                'annotator': pd.to_numeric(df[annotator_col], errors='coerce'),
            }))

    if not parts:
        return pd.DataFrame(columns=['file', 'sheet', 'score', 'annotator'])

    data = pd.concat(parts, ignore_index=True)
    data = data.dropna(subset=['score', 'annotator'])
    # Kappa needs both raters on the 0-3 scale, as whole numbers
    data = data[data['score'].between(0, 3) & data['annotator'].between(0, 3)]
    return data.astype({'score': int, 'annotator': int}).reset_index(drop=True)

def report_kappa(data):
    """Print linear weighted kappa between 'score' and 'annotator' for each subset in SUBSETS."""
    if len(data) < 2:
        print("  Skipped (not enough valid rows across all files)")
        return
    for label, select in SUBSETS.items():
        subset = select(data)
        if len(subset) < 2:
            print(f"  [{label}]  Skipped (not enough valid rows)")
            continue
        kappa = cohen_kappa_score(subset['score'], subset['annotator'], weights='linear', labels=[0, 1, 2, 3])
        print(f"  [{label}]  Linear Weighted Kappa = {kappa:.4f}  (n={len(subset)})")


for suffix in ['input_annotation.xlsx', 'cot_annotation.xlsx']:
    print(f"\n=== Files ending in '{suffix}' (score vs 'gemini') ===")
    data = load_scores(annotation_folder, suffix, 'gemini')
    report_kappa(data)
