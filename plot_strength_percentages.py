"""Plot the percentage of perturbations at each strength (0-3), per dataset and model.

Reads the LLM judge ratings written by rate_cot_perturbations.py (or, with --kind input, by
rate_input_perturbations.py) and saves one figure with a panel per dataset and a bar per model.
Ratings that are null (the reply had no rating) are left out of the percentages.

Usage:
  python plot_strength_percentages.py                 # CoT perturbations -> cot_strength_percentages.pdf
  python plot_strength_percentages.py --kind input    # input perturbations -> input_strength_percentages.pdf
"""
import argparse
from collections import Counter

import matplotlib.pyplot as plt

from constants import dataset_folders, dataset_titles, models
from gemini_judge import COT, INPUT, PERTURBATION_KINDS
from rate_cot_perturbations import cot_ratings_file_path
from rate_input_perturbations import input_ratings_file_path
from sample_questions import BASE_DIR, read_jsonl

RATINGS_FILE_PATH = {COT: cot_ratings_file_path, INPUT: input_ratings_file_path}

STRENGTHS = [0, 1, 2, 3]
COLORS = ['#08306b', '#2171b5', '#6baed6', '#c6dbef']  # dark to light blue, one per model


def output_file_path(kind):
    return BASE_DIR / f'{kind}_strength_percentages.pdf'


def rating_percentages(ratings_file):
    """{strength: percentage of the rated perturbations} for one ratings file."""
    ratings = [entry['rating'] for entry in read_jsonl(ratings_file) if entry.get('rating') is not None]
    if not ratings:
        return {}
    counts = Counter(ratings)
    return {strength: count / len(ratings) * 100 for strength, count in counts.items()}


def load_percentages(kind):
    """{dataset: {model: {strength: percentage}}}, for every ratings file that exists."""
    percentages = {}
    for dataset in dataset_folders:
        for model in models:
            ratings_file = RATINGS_FILE_PATH[kind](dataset, model)
            if not ratings_file.exists():
                print(f"{ratings_file} not found; skipping")
                continue
            percentages.setdefault(dataset, {})[model] = rating_percentages(ratings_file)
    return percentages


def plot_rating_percentages(percentages, output_file):
    fig, axes = plt.subplots(1, len(percentages), figsize=(4 * len(percentages), 4), sharey=True, squeeze=False)

    for idx, (ax, (dataset, model_percentages)) in enumerate(zip(axes[0], percentages.items())):
        bar_width = 0.8 / len(model_percentages)

        for i, (model, strength_percentages) in enumerate(model_percentages.items()):
            offsets = [pos + i * bar_width for pos in range(len(STRENGTHS))]
            values = [strength_percentages.get(strength, 0) for strength in STRENGTHS]
            ax.bar(offsets, values, width=bar_width, label=model, color=COLORS[i % len(COLORS)], edgecolor='white')

        ax.set_title(dataset_titles.get(dataset, dataset), fontsize=17, fontweight='bold')
        ax.set_xlabel("Perturbation Strength", fontsize=16)
        if idx == 0:
            ax.set_ylabel("Percentage (%)", fontsize=15)
        ax.set_xticks([pos + bar_width * (len(model_percentages) - 1) / 2 for pos in range(len(STRENGTHS))])
        ax.set_xticklabels(STRENGTHS, fontsize=13)

    # One legend for all panels, in the space left above them
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(labels), fontsize=13, frameon=False)
    plt.tight_layout(rect=[0, 0, 1, 0.9])
    plt.savefig(output_file, bbox_inches='tight', dpi=150)
    print(f"Saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Plot the percentage of perturbations at each strength.")
    parser.add_argument('--kind', choices=PERTURBATION_KINDS, default=COT,
                        help="CoT perturbations (default) or edited questions")
    args = parser.parse_args()

    percentages = load_percentages(args.kind)
    if not percentages:
        print("No ratings files found; nothing to plot")
        return
    plot_rating_percentages(percentages, output_file_path(args.kind))


if __name__ == "__main__":
    main()
