"""Rate the perturbation strength of every edited question written by generate_input_perturb.py.

Each question in <dataset>/<dataset>_<model>_input_perturb.jsonl is rated with the LLM judge, comparing
the original and the edited question (both with their options) using the original CoT.

Output: Ratings are appended to perturbation_strength_result/input_perturbation/<dataset>_<model>_ratings.jsonl
as {"question_id", "rating"}. Questions already in that file are skipped, so a run can be resumed.
Questions without an edited question are left out.

Usage:
  python rate_input_perturbations.py                                  # every dataset and model
  python rate_input_perturbations.py --datasets sqa --models Phi-3
"""
import argparse
import json

from constants import dataset_folders, models
from gemini_judge import INPUT, rate_perturbation
from generate_input_perturb import input_perturb_file_path
from rate_cot_perturbations import RESULT_FOLDER, load_completed
from sample_questions import format_question, read_jsonl, with_options

INPUT_RESULT_FOLDER = RESULT_FOLDER / 'input_perturbation'


def input_ratings_file_path(dataset, model):
    return INPUT_RESULT_FOLDER / f'{dataset}_{model}_ratings.jsonl'


def rate_model(dataset, model):
    input_file = input_perturb_file_path(dataset, model)
    if not input_file.exists():
        print(f"{input_file} not found; skipping (run generate_input_perturb.py first)")
        return
    print(f"Processing: {input_file}")

    result_file = input_ratings_file_path(dataset, model)
    completed = load_completed(result_file, key_fields=('question_id',))

    skipped = []
    with open(result_file, 'a') as f:
        for instance in read_jsonl(input_file):
            question_id = instance['id']
            if (question_id,) in completed:
                continue
            if not instance.get('edited_question'):
                skipped.append(question_id)
                continue

            rating = rate_perturbation(
                INPUT,
                dataset,
                question=format_question(instance),
                cot='\n'.join(instance['segmented_cot']),
                edited=with_options(instance['edited_question'], instance['options']),
            )

            # Written right away, so a failed run keeps the ratings so far
            f.write(json.dumps({'question_id': question_id, 'rating': rating}) + '\n')
            f.flush()

    if skipped:
        print(f"WARNING: {len(skipped)} question(s) have no edited question and were not rated "
              f"(run generate_input_perturb.py again to retry them): {skipped}")


def main():
    parser = argparse.ArgumentParser(description="Rate every edited question written by generate_input_perturb.py.")
    parser.add_argument('--datasets', nargs='+', choices=dataset_folders, default=dataset_folders)
    parser.add_argument('--models', nargs='+', choices=models, default=models)
    args = parser.parse_args()

    INPUT_RESULT_FOLDER.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        for model in args.models:
            rate_model(dataset, model)


if __name__ == "__main__":
    main()
