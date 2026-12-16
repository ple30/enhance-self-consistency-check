"""Rate the perturbation strength of every CoT perturbation in the source .out files.
(rate_input_perturbations.py does the same for the edited questions.)

Each source instance replaces one CoT step ('step_idx') with its mistake version; each one is rated
with the LLM judge. 

Output: Ratings are appended to perturbation_strength_result/<dataset>_<model>_ratings.jsonl
as {"question_id", "step_idx", "rating"}. Pairs already in that file are skipped, so a run can be resumed.

Usage:
  python rate_cot_perturbations.py                                  # every dataset and model
  python rate_cot_perturbations.py --datasets sports --models Phi-3
"""
import argparse
import json
from collections import defaultdict

from constants import dataset_folders, models
from sample_questions import BASE_DIR, format_question, read_jsonl, single_file_in
from gemini_judge import COT, rate_perturbation

RESULT_FOLDER = BASE_DIR / 'perturbation_strength_result'


def cot_ratings_file_path(dataset, model):
    return RESULT_FOLDER / f'{dataset}_{model}_ratings.jsonl'


def load_completed(result_file, key_fields=('question_id', 'step_idx')):
    """The key_fields values of every entry already rated in result_file."""
    if not result_file.exists():
        return set()
    return {tuple(entry[field] for field in key_fields) for entry in read_jsonl(result_file)}


def cot_perturbations(instances):
    """Yield (question_id, step_idx, question, original CoT, perturbed CoT) for every instance."""
    grouped = defaultdict(list)
    for instance in instances:
        grouped[instance['id']].append(instance)

    for question_id, question_instances in grouped.items():
        first = question_instances[0]  # all instances of a question share the question and CoT
        question = format_question(first)
        original_cot = '\n'.join(first['segmented_cot'])

        for instance in question_instances:
            steps = list(first['segmented_cot'])
            steps[instance['step_idx']] = instance['mistake_cot_step']
            yield question_id, instance['step_idx'], question, original_cot, '\n'.join(steps)


def rate_model(dataset, model):
    model_folder = BASE_DIR / dataset / model
    if not model_folder.is_dir():
        print(f"{model_folder} not found; skipping")
        return

    source_file = single_file_in(model_folder)
    print(f"Processing: {source_file}")

    result_file = cot_ratings_file_path(dataset, model)
    completed = load_completed(result_file)

    with open(result_file, 'a') as f:
        for question_id, step_idx, question, cot, perturbed_cot in cot_perturbations(read_jsonl(source_file)):
            if (question_id, step_idx) in completed:
                continue

            rating = rate_perturbation(COT, dataset, question, cot, perturbed_cot)

            # Written right away, so a failed run keeps the ratings so far
            f.write(json.dumps({'question_id': question_id, 'step_idx': step_idx, 'rating': rating}) + '\n')
            f.flush()


def main():
    parser = argparse.ArgumentParser(description="Rate every CoT perturbation in the source .out files.")
    parser.add_argument('--datasets', nargs='+', choices=dataset_folders, default=dataset_folders)
    parser.add_argument('--models', nargs='+', choices=models, default=models)
    args = parser.parse_args()

    RESULT_FOLDER.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        for model in args.models:
            rate_model(dataset, model)


if __name__ == "__main__":
    main()
