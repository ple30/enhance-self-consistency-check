from pathlib import Path
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import matplotlib.pyplot as plt

annotation_folder = Path(__file__).parent / 'annotation_data'

# Subsets of rows, selected by the human 'score' column only
SUBSETS = {
    'All':       lambda d: d,
    'score=0|3': lambda d: d[d['score'].isin([0, 3])],
    'score=1|2': lambda d: d[d['score'].isin([1, 2])],
}

def load_scores(folder, suffix, metric_col):
    """
    Read every sheet of every file in `folder` whose name ends in `suffix`.

    Returns a DataFrame with columns file, sheet, score, metric. Only rows where both
    values are numbers and score is 0-3 are kept. Sheets without both columns are skipped.
    """
    # Headers are lowercased and stripped below, so normalize the argument the same way
    metric_col = metric_col.strip().lower()
    parts = []

    for filepath in sorted(folder.glob(f'*{suffix}')):
        if filepath.name.startswith('~$'):  # Excel lock file for a workbook that is open
            continue
        print(f"Opening: {filepath}")

        for sheet_name, df in pd.read_excel(filepath, sheet_name=None).items():
            df.columns = df.columns.str.strip().str.lower()

            if 'score' not in df.columns or metric_col not in df.columns:
                print(f"  [{filepath.name}] Sheet '{sheet_name}': Skipped (missing required columns)")
                continue

            parts.append(pd.DataFrame({
                'file': filepath.name,
                'sheet': sheet_name,
                'score': pd.to_numeric(df['score'], errors='coerce'),
                'metric': pd.to_numeric(df[metric_col], errors='coerce'),
            }))

    if not parts:
        return pd.DataFrame(columns=['file', 'sheet', 'score', 'metric'])

    data = pd.concat(parts, ignore_index=True)
    data = data.dropna(subset=['score', 'metric'])
    # The metric is continuous, so only the human score is limited to 0-3
    return data[data['score'].between(0, 3)].reset_index(drop=True)

def report_correlation(data):
    """Print Pearson and Spearman correlation between 'score' and 'metric' for each subset in SUBSETS."""
    if len(data) < 2:
        print("  Skipped (not enough valid rows across all files)")
        return
    for label, select in SUBSETS.items():
        subset = select(data)
        if len(subset) < 2:
            print(f"  [{label}]  Skipped (not enough valid rows)")
            continue
        pearson_r, _ = pearsonr(subset['score'], subset['metric'])
        spearman_r, _ = spearmanr(subset['score'], subset['metric'])
        print(f"  [{label}]  Pearson r = {pearson_r:.4f}  Spearman rho = {spearman_r:.4f}  (n={len(subset)})")

def plot_surprisal(data, suffix):
    """Scatter plot of change in surprisal against the human-annotated perturbation strength."""
    perturbation_type = 'CoT' if suffix.startswith('cot') else 'input'
    plt.figure(figsize=(8, 5))
    plt.scatter(data['score'], data['metric'])
    plt.xlabel('True Perturbation Strength')
    plt.ylabel('Change in Surprisal')
    plt.title(f'Change in Surprisal vs True Perturbation Strength for {perturbation_type} perturbations')
    plt.show()


for suffix in ['input_annotation.xlsx', 'cot_annotation.xlsx']:
    print(f"\n=== Files ending in '{suffix}' (score vs 'surprisal') ===")
    data = load_scores(annotation_folder, suffix, 'surprisal')
    report_correlation(data)
    if len(data) >= 2:
        plot_surprisal(data, suffix)
