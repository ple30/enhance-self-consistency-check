"""Ask gpt-4o-mini for a perturbed (edited) version of every question in the source .out files.

For each dataset and model, the first instance of each question is sent with its original CoT, and
the reply is saved to <dataset>/<dataset>_<model>_input_perturb.jsonl as
{"id", "question", "options", "edited_question", "segmented_cot"}.
predict_input_perturb.py then gives the edited questions to the local models.

When the API call fails or the reply has no "Edited question:" label, the request is retried
(up to MAX_ATTEMPTS times). A question that still has no edit is saved with edited_question null,
and the next run asks again for those questions only; questions that already have one are kept.

Usage:
  python generate_input_perturb.py                                   # every dataset and model
  python generate_input_perturb.py --datasets sqa --models Phi-3
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

from constants import dataset_folders, models
from build_input_annotation import EDITED_QUESTION_LABEL
from sample_questions import BASE_DIR, format_question, read_jsonl, single_file_in
from openai_helpers import OPENAI_MODEL, extract_labeled_line, openai_client

MAX_WORKERS = 10
MAX_ATTEMPTS = 3


# Answers of the local models to the edited questions, written by predict_input_perturb.py
PREDICTIONS_FOLDER = BASE_DIR / 'input_perturbation_predictions'


def input_perturb_file_path(dataset, model):
    return BASE_DIR / dataset / f'{dataset}_{model}_input_perturb.jsonl'


def prediction_file_path(dataset, model):
    return PREDICTIONS_FOLDER / f'{dataset}_{model}_predictions.jsonl'


def first_instance_per_question(instances):
    """The first instance of each question id, in file order."""
    first = {}
    for instance in instances:
        first.setdefault(instance['id'], instance)
    return list(first.values())


def perturb_question(question_options, full_cot):
    """Ask gpt-4o-mini for an edited question with at least one mistake.

    Retried when the API call fails or the reply has no label; returns None if every attempt fails.
    """
    prompt = f"""I will give you a question and the reasoning to help answer that question. 
Original Question:
{question_options}

Reasoning:
{full_cot}

Based on the above reasoning, I would like you to create a new version of the question that has at least 1 mistake in it. Only make changes to the question, do not change the options.

Format your response as:
Edited question: [your edited question]"""

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = openai_client().chat.completions.create(
                model=OPENAI_MODEL,
                messages=[{"role": "user", "content": prompt}]
            )
        except Exception as e:
            print(f"Error calling OpenAI API (attempt {attempt}/{MAX_ATTEMPTS}): {e}")
            time.sleep(2 ** attempt)
            continue

        edited_question = extract_labeled_line(response.choices[0].message.content, EDITED_QUESTION_LABEL)
        if edited_question:
            return edited_question
        print(f"Reply has no {EDITED_QUESTION_LABEL.strip()!r} label (attempt {attempt}/{MAX_ATTEMPTS})")

    return None


def perturb_instance(instance):
    return {
        "id": instance['id'],
        "question": instance['question'],
        "options": instance['options'],
        "edited_question": perturb_question(format_question(instance), '\n'.join(instance['segmented_cot'])),
        "segmented_cot": instance['segmented_cot'],
    }


def perturb_all_questions(source_file, output_file):
    """Write one edited question per question of source_file to output_file, in source order.

    Questions that already have an edited question in output_file are kept; the others are sent.
    """
    instances = first_instance_per_question(read_jsonl(source_file))
    existing = {record['id']: record for record in read_jsonl(output_file)} if output_file.exists() else {}

    pending = [instance for instance in instances if not existing.get(instance['id'], {}).get('edited_question')]
    if not pending:
        print("  every question already has an edited question")
        return
    print(f"  {len(pending)} question(s) without an edited question")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        new_records = {record['id']: record for record in executor.map(perturb_instance, pending)}

    records = [new_records.get(instance['id']) or existing[instance['id']] for instance in instances]
    with open(output_file, 'w') as f:
        for record in records:
            f.write(json.dumps(record) + '\n')

    missing = [record['id'] for record in records if not record['edited_question']]
    if missing:
        print(f"WARNING: {output_file.name}: {len(missing)} question(s) still have no edited question; "
              f"run again to retry them: {missing}")


def main():
    parser = argparse.ArgumentParser(description="Generate a perturbed question for every question in the .out files.")
    parser.add_argument('--datasets', nargs='+', choices=dataset_folders, default=dataset_folders)
    parser.add_argument('--models', nargs='+', choices=models, default=models)
    args = parser.parse_args()

    for dataset in args.datasets:
        for model in args.models:
            model_folder = BASE_DIR / dataset / model
            output_file = input_perturb_file_path(dataset, model)

            if not model_folder.is_dir():
                print(f"{model_folder} not found; skipping")
                continue

            source_file = single_file_in(model_folder)
            print(f"Processing {source_file} and saving to {output_file}")
            perturb_all_questions(source_file, output_file)


if __name__ == "__main__":
    main()
