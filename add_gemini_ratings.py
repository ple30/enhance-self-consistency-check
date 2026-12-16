"""Fill the 'gemini' column of the annotation files with the LLM judge's perturbation strength.

Only rows with a human score (0-3) are rated. Rows that already have a gemini rating are kept
unless --overwrite is given.

Usage:
  python add_gemini_ratings.py                                # every annotation file
  python add_gemini_ratings.py --kinds input --datasets sqa   # sqa_input_annotation.xlsx only
"""
import argparse

from openpyxl import load_workbook

from constants import dataset_folders
from build_input_annotation import EDITED_QUESTION, input_annotation_file_path
from gemini_judge import COT, INPUT, PERTURBATION_KINDS, rate_perturbation
from build_cot_annotation import EDITED_COT, ORIGINAL_COT, QUESTION, SCORE, cot_annotation_file_path

GEMINI = 'gemini'

ANNOTATION_FILE = {COT: cot_annotation_file_path, INPUT: input_annotation_file_path}
EDITED_COLUMN = {COT: EDITED_COT, INPUT: EDITED_QUESTION}


def has_human_score(value):
    """True if value is a number from 0 to 3."""
    try:
        return 0 <= float(value) <= 3
    except (TypeError, ValueError):
        return False


def rate_annotation_file(kind, dataset, overwrite=False):
    path = ANNOTATION_FILE[kind](dataset)
    if not path.exists():
        print(f"{path.name} not found; skipping")
        return

    print(f"\nProcessing file: {path.name}")
    wb = load_workbook(path)

    for ws in wb.worksheets:
        print(f"  Sheet: {ws.title}")
        headers = [cell.value for cell in ws[1]]
        question_col, cot_col, edited_col, score_col = (
            headers.index(name) + 1 for name in (QUESTION, ORIGINAL_COT, EDITED_COLUMN[kind], SCORE)
        )

        if GEMINI in headers:
            gemini_col = headers.index(GEMINI) + 1
        else:
            gemini_col = len(headers) + 1
            ws.cell(row=1, column=gemini_col, value=GEMINI)

        num_rated, num_missing = 0, 0
        for row in range(2, ws.max_row + 1):
            if not has_human_score(ws.cell(row=row, column=score_col).value):
                continue
            gemini_cell = ws.cell(row=row, column=gemini_col)
            if gemini_cell.value is not None and not overwrite:
                continue

            rating = rate_perturbation(
                kind,
                dataset,
                question=str(ws.cell(row=row, column=question_col).value),
                cot=str(ws.cell(row=row, column=cot_col).value),
                edited=str(ws.cell(row=row, column=edited_col).value),
            )
            # Left empty when the reply has no rating, so the next run rates the row again
            gemini_cell.value = rating
            num_rated += 1
            num_missing += rating is None

        # Saved after each sheet, so the ratings so far are kept if a later call fails
        wb.save(path)
        print(f"  {num_rated} row(s) rated" + (f", {num_missing} reply(ies) had no rating" if num_missing else ""))

    print(f"  Saved to {path.name}")


def main():
    parser = argparse.ArgumentParser(description="Fill the 'gemini' column of the annotation files.")
    parser.add_argument('--kinds', nargs='+', choices=PERTURBATION_KINDS, default=PERTURBATION_KINDS)
    parser.add_argument('--datasets', nargs='+', choices=dataset_folders, default=dataset_folders)
    parser.add_argument('--overwrite', action='store_true', help="rate again rows that already have a rating")
    args = parser.parse_args()

    for kind in args.kinds:
        for dataset in args.datasets:
            rate_annotation_file(kind, dataset, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
