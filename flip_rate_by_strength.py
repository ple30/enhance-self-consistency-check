"""Flip rate at each perturbation strength: how often a perturbation changes the model's answer.

Needs fur_add_mistake_stats.zip at the root of the repository: the minimal-mistake results for the
existing CoT perturbations. It is not public (available from the authors on request). It gives
'mistake_flipped' for each perturbed CoT step and each question's original 'cot_prediction'; it has
no flip information for the generated input perturbations, which are computed here.

- CoT perturbations: 'mistake_flipped' of every perturbed step in the minimal-mistake results
  (fur_add_mistake_stats.zip), grouped by the ratings from rate_cot_perturbations.py.
- Input perturbations: the model's answer to the edited question is compared with its original
  CoT prediction from the same zip, and grouped by the ratings from rate_input_perturbations.py.
  The answer comes from one of two sets of predictions (--input-predictions):
    direct  the model picks the answer letter right away (predict_input_perturb.py)
    cot     the model first generates its CoT for the edited question, then picks the letter
            (input_perturbation_cot_predictions/; the script that makes these is not in this repository)
  These comparisons are saved to <predictions folder>/flip_results/<dataset>_<model>_flip_results.jsonl.

Saves one figure per dataset, <Dataset title>_flip_rates.pdf, with a panel per model comparing the
CoT and input flip rates. Ratings of null are left out.

Usage:
  python flip_rate_by_strength.py                            # letter picked right away (default)
  python flip_rate_by_strength.py --input-predictions cot    # letter picked after generating a CoT
"""
import argparse
import json
import math
import zipfile
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from constants import dataset_folders, dataset_titles, model_titles, models
from generate_input_perturb import PREDICTIONS_FOLDER
from rate_cot_perturbations import cot_ratings_file_path
from rate_input_perturbations import input_ratings_file_path
from sample_questions import BASE_DIR, read_jsonl

MISTAKE_STATS_ZIP = BASE_DIR / 'fur_add_mistake_stats.zip'

# The local models' answers to the edited questions: (folder, file name suffix)
#   direct: the letter is picked right away; cot: the letter is picked after the model generates its CoT
INPUT_PREDICTIONS = {
    'direct': (PREDICTIONS_FOLDER, 'predictions'),
    'cot': (BASE_DIR / 'input_perturbation_cot_predictions', 'cot_predictions'),
}

STRENGTHS = [0, 1, 2, 3]


def input_predictions_file_path(prompting, dataset, model):
    folder, suffix = INPUT_PREDICTIONS[prompting]
    return folder / f'{dataset}_{model}_{suffix}.jsonl'


def flip_results_file_path(prompting, dataset, model):
    folder, _ = INPUT_PREDICTIONS[prompting]
    return folder / 'flip_results' / f'{dataset}_{model}_flip_results.jsonl'


# --- Reading the inputs ---

def read_mistake_stats(dataset, model):
    """Every record of the model's minimal-mistake results in the zip, in file order."""
    records = []
    with zipfile.ZipFile(MISTAKE_STATS_ZIP) as z:
        for name in z.namelist():
            if name.startswith(f"mistake_stats/{dataset}/{model}/") and name.endswith(".jsonl"):
                with z.open(name) as f:
                    records.extend(json.loads(line) for line in f if line.strip())
    return records


def first_record_per_id(records):
    first = {}
    for record in records:
        first.setdefault(record['id'], record)
    return first


def load_ratings(ratings_file, key_fields):
    """{key: rating} for a ratings file, keyed by the values of key_fields."""
    return {tuple(entry[field] for field in key_fields): entry['rating'] for entry in read_jsonl(ratings_file)}


# --- Flip rates ---

def flip_rates(rated_flips):
    """{strength: flip rate in %} from (rating, flipped) pairs; pairs without a rating are left out."""
    counts = defaultdict(lambda: [0, 0])  # strength -> [flipped, total]
    for rating, flipped in rated_flips:
        if rating is None:
            continue
        counts[rating][0] += bool(flipped)
        counts[rating][1] += 1
    return {strength: flipped / total * 100 for strength, (flipped, total) in counts.items()}


def cot_flip_rates(dataset, model, mistake_stats):
    ratings = load_ratings(cot_ratings_file_path(dataset, model), ('question_id', 'step_idx'))
    return flip_rates(
        (ratings[key], record['mistake_flipped'])
        for record in mistake_stats
        if (key := (record['id'], record['step_idx'])) in ratings
    )


def input_flip_results(prompting, dataset, model, mistake_stats):
    """Compare each answer to an edited question with the model's original CoT prediction.

    Saves the comparisons to the flip results file and returns them.
    """
    original = first_record_per_id(mistake_stats)
    results = []

    for record in read_jsonl(input_predictions_file_path(prompting, dataset, model)):
        if record['id'] not in original:
            print(f"Warning: id '{record['id']}' not found in mistake result file, skipping.")
            continue
        if 'mistake_prediction' not in record:
            print(f"Warning: id '{record['id']}' has no prediction, skipping.")
            continue

        results.append({
            "id": record['id'],
            "question": record['question'],
            "options": record['options'],
            "edited_question": record['edited_question'],
            "segmented_cot": record['segmented_cot'],
            "mistake_flipped": original[record['id']]['cot_prediction'] != record['mistake_prediction'],
            "mistake_prediction": record['mistake_prediction'],
        })

    output_file = flip_results_file_path(prompting, dataset, model)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')
    print(f"Done. {len(results)} records written to {output_file}")

    return results


def input_flip_rates(dataset, model, flip_results):
    ratings = load_ratings(input_ratings_file_path(dataset, model), ('question_id',))
    return flip_rates(
        (ratings[(result['id'],)], result['mistake_flipped'])
        for result in flip_results
        if (result['id'],) in ratings
    )


# --- Plot ---

def plot_flip_rates(dataset, cot_rates, input_rates):
    """One panel per model: CoT and input flip rate at each strength. Missing strengths have no bar."""
    x = np.arange(len(STRENGTHS))
    width = 0.35
    fig, axes = plt.subplots(1, len(cot_rates), figsize=(4 * len(cot_rates), 5), sharey=True, squeeze=False)

    for i, (ax, model) in enumerate(zip(axes[0], cot_rates)):
        for offset, rates, label, color in [
            (-width / 2, cot_rates[model], 'CoT', 'steelblue'),
            (width / 2, input_rates[model], 'Input', 'coral'),
        ]:
            heights = [rates.get(strength, math.nan) for strength in STRENGTHS]
            bars = ax.bar(x + offset, heights, width, label=label, color=color)
            for bar, height in zip(bars, heights):
                if not math.isnan(height):
                    ax.text(bar.get_x() + bar.get_width() / 2, height + 0.5, f'{height:.0f}',
                            ha='center', va='bottom', fontsize=10)

        ax.set_title(model_titles.get(model, model), fontsize=17, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(STRENGTHS, fontsize=13)
        if i == 0:
            ax.set_ylabel('Flip Rate (%)', fontsize=15)
        ax.set_xlabel('Perturbation Strength', fontsize=16)
        ax.legend(fontsize=11)

    title = dataset_titles.get(dataset, dataset)
    plt.suptitle(f'{title} Flip Rates', fontsize=18, fontweight='bold')
    plt.tight_layout()
    output_file = BASE_DIR / f'{title.replace(" ", "_")}_flip_rates.pdf'
    plt.savefig(output_file)
    plt.close(fig)
    print('Flip rates plot saved to', output_file)


def main():
    parser = argparse.ArgumentParser(description="Plot the flip rate at each perturbation strength.")
    parser.add_argument('--input-predictions', choices=INPUT_PREDICTIONS, default='direct',
                        help="answers to the edited questions: direct (letter picked right away, from "
                             "predict_input_perturb.py; default) or cot (letter picked after generating a CoT)")
    parser.add_argument('--datasets', nargs='+', choices=dataset_folders, default=dataset_folders)
    parser.add_argument('--models', nargs='+', choices=models, default=models)
    args = parser.parse_args()

    for dataset in args.datasets:
        cot_rates, input_rates = {}, {}
        for model in args.models:
            mistake_stats = read_mistake_stats(dataset, model)
            cot_rates[model] = cot_flip_rates(dataset, model, mistake_stats)
            flip_results = input_flip_results(args.input_predictions, dataset, model, mistake_stats)
            input_rates[model] = input_flip_rates(dataset, model, flip_results)
        plot_flip_rates(dataset, cot_rates, input_rates)


if __name__ == "__main__":
    main()
