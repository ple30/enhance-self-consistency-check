from collections import Counter
import json
import glob
import os
from scipy import stats
from pathlib import Path
import matplotlib.pyplot as plt
base_dir = Path(__file__).parent
datasets = ['arc-challenge', 'openbook', 'sports', 'sqa']
models = ['LLaMA-3-3B', 'Mistral-2', 'Phi-3', 'LLaMA-3']

title_for_dataset = {
    'arc-challenge': 'ARC-Challenge',
    'openbook': 'OpenBookQA',
    'sports': 'Sports',
    'sqa': 'StrategyQA',
}

def plot_rating_percentages(data, output_path):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    axes = axes.flatten()
    
    colors = ['#08306b', '#2171b5', '#6baed6', '#c6dbef']  # dark to light blue

    for idx, (ax, (dataset, model_percentages)) in enumerate(zip(axes, data.items())):
        ratings = sorted({r for percs in model_percentages.values() for r in percs})
        x = range(len(ratings))
        n_models = len(model_percentages)
        bar_width = 0.8 / n_models

        for i, (model, percentages) in enumerate(model_percentages.items()):
            offsets = [pos + i * bar_width for pos in x]
            values = [percentages.get(r, 0) for r in ratings]
            ax.bar(offsets, values, width=bar_width, label=model,
                   color=colors[i], edgecolor='white')

        ax.set_title(title_for_dataset.get(dataset, dataset), fontsize=17, fontweight='bold')
        ax.set_xlabel("Perturbation Strength", fontsize=16)
        if idx == 0:
            ax.set_ylabel("Percentage (%)", fontsize=15)
        ax.set_xticks([pos + bar_width * (n_models - 1) / 2 for pos in x])
        ax.set_xticklabels(ratings, fontsize=13)
        ax.legend(fontsize=11)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(output_path, bbox_inches='tight', dpi=150)
    
def percentage_ratings(file_path):
    ratings = []
    with open(file_path) as f:
        for line in f:
            rating = json.loads(line).get("rating")
            if rating is not None:
                ratings.append(rating)
    
    counts = Counter(ratings)
    total = len(ratings)
    return {rating: count / total*100 for rating, count in counts.items()}

strength_percentages = {}
for dataset in datasets:
    strength_percentages[dataset] = {}
    for model in models:
        filename = base_dir / f"{dataset}_{model}_ratings.jsonl"
        percentages = percentage_ratings(filename)
        strength_percentages[dataset][model] = percentages


plot_rating_percentages(strength_percentages, base_dir / f"strength_percentages.pdf")

