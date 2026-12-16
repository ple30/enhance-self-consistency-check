"""Correlation (Pearson and Spearman) between the human score and an automatic measure.

Usage:
  python compute_correlation.py                              # human score vs gemini, with a scatter plot
  python compute_correlation.py --metric "cosine distance" --no-plot
"""
import argparse

import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

from evaluate_strength_measures import PERTURBATION_KINDS, file_suffix, load_scores, report_by_subset

# Axis labels for the plot; other metrics use the column name
METRIC_LABELS = {
    'surprisal': 'Change in Surprisal',
    'cosine distance': 'Cosine Distance',
    'gemini': 'Gemini Rating',
}
KIND_LABELS = {'input': 'input', 'cot': 'CoT'}


def correlations(data):
    pearson_r, _ = pearsonr(data['score'], data['value'])
    spearman_r, _ = spearmanr(data['score'], data['value'])
    return f"Pearson r = {pearson_r:.4f}  Spearman rho = {spearman_r:.4f}"


def plot(data, metric, kind):
    """Scatter plot of the metric against the human-annotated perturbation strength."""
    metric_label = METRIC_LABELS.get(metric.strip().lower(), metric)
    plt.figure(figsize=(8, 5))
    plt.scatter(data['score'], data['value'])
    plt.xlabel('True Perturbation Strength')
    plt.ylabel(metric_label)
    plt.title(f'{metric_label} vs True Perturbation Strength for {KIND_LABELS[kind]} perturbations')
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Correlation between the human score and an automatic measure.")
    parser.add_argument('--metric', default='gemini', help="column to compare with human 'score' (default: gemini)")
    parser.add_argument('--kinds', nargs='+', choices=PERTURBATION_KINDS, default=PERTURBATION_KINDS)
    parser.add_argument('--no-plot', action='store_true', help="don't show the scatter plots")
    args = parser.parse_args()

    for kind in args.kinds:
        print(f"\n=== Files ending in '{file_suffix(kind)}' (score vs '{args.metric}') ===")
        data = load_scores(kind, args.metric)
        report_by_subset(data, correlations)
        if len(data) >= 2 and not args.no_plot:
            plot(data, args.metric, kind)


if __name__ == "__main__":
    main()
