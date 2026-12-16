"""Step 2: build annotation_data/<dataset>_cot_annotation.xlsx from the files written by get_files.py.

One sheet per model, one row per question: the original CoT and a perturbed CoT in which a random
number of steps is replaced by its mistake version. When that number is 0, every step is
paraphrased instead (Comment: "Paraphrased all steps").
"""
import json
import random
from collections import defaultdict

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font

from get_files import ANNOTATION_MODELS, BASE_DIR, sampled_file
from paraphrase import paraphrase_text

ANNOTATION_FOLDER = BASE_DIR / 'annotation_data'

# Column headers of the annotation files
ID = 'id'
QUESTION = 'Question'
ORIGINAL_COT = 'Full original CoT'
EDITED_COT = 'Full edited CoT'
COMMENT = 'Comment'
SCORE = 'score'

COT_COLUMNS = [  # (header, width)
    (ID, 15),
    (QUESTION, 30),
    (ORIGINAL_COT, 40),
    (EDITED_COT, 40),
    (COMMENT, 20),
    (SCORE, 8),
]

PARAPHRASE_COMMENT = "Paraphrased all steps"

# All datasets draw from one random generator seeded once, so this order decides which perturbation
# each question gets. Keep it (and SEED) to reproduce the released files.
SEED = 42
DATASETS = ['arc-challenge', 'sports', 'openbook', 'sqa']

WRAP_TOP = Alignment(wrap_text=True, vertical='top')


def cot_annotation_file(dataset):
    return ANNOTATION_FOLDER / f'{dataset}_cot_annotation.xlsx'


def format_question(instance):
    return instance['question'] + '\nOptions\n' + '\n'.join(instance['options'])


def perturb_cot(items, rng):
    """Return (perturbed CoT, whether it was paraphrased) for the instances of one question.

    Each instance holds the mistake version ('mistake_cot_step') of the step at 'step_idx'.
    """
    items = sorted(items, key=lambda item: item['step_idx'])
    steps = list(items[0]['segmented_cot'])  # the same for every instance of a question
    step_indices = [item['step_idx'] for item in items]

    num_to_replace = rng.randint(0, len(step_indices))

    if num_to_replace == 0:
        return '\n'.join(paraphrase_text(step).strip() for step in steps), True

    for idx in rng.sample(step_indices, num_to_replace):
        steps[idx] = next(item['mistake_cot_step'] for item in items if item['step_idx'] == idx)

    return '\n'.join(steps), False


def add_cot_sheet(wb, sheet_name, data, rng):
    """Add a sheet with each question's original CoT and a perturbed CoT."""
    grouped_data = defaultdict(list)
    for item in data:
        grouped_data[item['id']].append(item)

    sheet = wb.create_sheet(sheet_name)

    for col_idx, (header, width) in enumerate(COT_COLUMNS, start=1):
        cell = sheet.cell(row=1, column=col_idx, value=header)
        cell.font = Font(bold=True)
        cell.alignment = WRAP_TOP
        sheet.column_dimensions[cell.column_letter].width = width

    for row_idx, (question_id, instances) in enumerate(grouped_data.items(), start=2):
        first = instances[0]
        perturbed_cot, paraphrased = perturb_cot(instances, rng)

        values = {
            ID: question_id,
            QUESTION: format_question(first),
            ORIGINAL_COT: '\n'.join(first['segmented_cot']),
            EDITED_COT: perturbed_cot,
            COMMENT: PARAPHRASE_COMMENT if paraphrased else None,
        }
        for col_idx, (header, _) in enumerate(COT_COLUMNS, start=1):
            cell = sheet.cell(row=row_idx, column=col_idx, value=values.get(header))
            cell.alignment = WRAP_TOP


def build_cot_annotation(dataset, rng):
    """Write the dataset's CoT annotation file, one sheet per model with a sampled file."""
    wb = Workbook()
    wb.remove(wb.active)  # remove the default empty sheet

    for model in ANNOTATION_MODELS:
        file_path = sampled_file(dataset, model)
        if not file_path.exists():
            print(f"File not found: {file_path}")
            continue
        with open(file_path, 'r') as f:
            data = json.load(f)
        add_cot_sheet(wb, model, data, rng)

    output_file = cot_annotation_file(dataset)
    if not wb.sheetnames:
        print(f"No sampled files for {dataset}; {output_file.name} not written")
        return

    # Saved once at the end, so a run that fails part-way leaves no half-built file behind
    wb.save(output_file)
    print(f"Saved to: {output_file}")


def main():
    rng = random.Random(SEED)
    ANNOTATION_FOLDER.mkdir(exist_ok=True)

    for dataset in DATASETS:
        # Never overwrite an existing file (it may already be trimmed or annotated).
        # Delete or move it to rebuild.
        if cot_annotation_file(dataset).exists():
            print(f"{cot_annotation_file(dataset).name} already exists, not rebuilding "
                  f"(delete or move it to rebuild)")
            continue
        build_cot_annotation(dataset, rng)


if __name__ == "__main__":
    main()
