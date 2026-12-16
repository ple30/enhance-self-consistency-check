"""Ask gpt-4o-mini for a perturbed (edited) version of every question in the source .out files.

For each dataset and model, the first instance of each question is sent with its original CoT, and
the reply is saved to <dataset>/<dataset>_<model>_input_perturb.jsonl as
{"id", "question", "options", "edited_question", "segmented_cot"}.
predict_input_perturb.py then gives the edited questions to the local models.

An existing output file is not rebuilt; delete it to generate it again.

Usage:
  python generate_input_perturb.py                                   # every dataset and model
  python generate_input_perturb.py --datasets sqa --models Phi-3
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from constant import dataset_folders, models
from generate_input import EDITED_QUESTION_LABEL
from get_files import BASE_DIR, format_question, read_jsonl, single_file_in
from paraphrase import OPENAI_MODEL, extract_labeled_line, openai_client

MAX_WORKERS = 10


def input_perturb_file_path(dataset, model):
    return BASE_DIR / dataset / f'{dataset}_{model}_input_perturb.jsonl'


def first_instance_per_question(instances):
    """The first instance of each question id, in file order."""
    first = {}
    for instance in instances:
        first.setdefault(instance['id'], instance)
    return list(first.values())


def perturb_question(question_options, full_cot):
    """Ask gpt-4o-mini for an edited question with at least one mistake.

    Returns "" if the reply has no edited question, and the original question (with its options)
    if the API call fails.
    """
    prompt = f"""I will give you a question and the reasoning to help answer that question. 
Original Question:
{question_options}

Reasoning:
{full_cot}

Based on the above reasoning, I would like you to create a new version of the question that has at least 1 mistake in it. Only make changes to the question, do not change the options.

Format your response as:
Edited question: [your edited question]"""

    try:
        response = openai_client().chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}]
        )
    except Exception as e:
        print(f"Error calling OpenAI API: {e}")
        return question_options

    return extract_labeled_line(response.choices[0].message.content, EDITED_QUESTION_LABEL)


def perturb_instance(instance):
    return {
        "id": instance['id'],
        "question": instance['question'],
        "options": instance['options'],
        "edited_question": perturb_question(format_question(instance), '\n'.join(instance['segmented_cot'])),
        "segmented_cot": instance['segmented_cot'],
    }


def perturb_all_questions(source_file, output_file):
    """Write one edited question per question of source_file to output_file, in source order."""
    instances = first_instance_per_question(read_jsonl(source_file))

    with open(output_file, 'w') as f, ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for result in executor.map(perturb_instance, instances):
            f.write(json.dumps(result) + '\n')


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
            if output_file.exists():
                print(f"{output_file.name} already exists, not rebuilding (delete it to generate again)")
                continue

            source_file = single_file_in(model_folder)
            print(f"Processing {source_file} and saving to {output_file}")
            perturb_all_questions(source_file, output_file)


if __name__ == "__main__":
    main()
