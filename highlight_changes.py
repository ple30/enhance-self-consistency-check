"""Step 4: bold the text that differs between the original and the perturbed version, to help annotators.

Works in place on every annotation file:
- *_input_annotation.xlsx: Question vs Edited Question
- *_cot_annotation.xlsx: Full original CoT vs Full edited CoT
All spacing and newlines are kept.
"""
import difflib
from itertools import groupby

from openpyxl import load_workbook
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont

from build_cot_annotation import ANNOTATION_FOLDER, EDITED_COT, ORIGINAL_COT, QUESTION
from build_input_annotation import EDITED_QUESTION

PLAIN_FONT = InlineFont(rFont='Calibri', sz=11)
BOLD_FONT = InlineFont(b=True, rFont='Calibri', sz=11)


def find_differences(original, edited):
    """Split both texts into (text, is_different) segments, using a character-level diff."""
    original, edited = str(original), str(edited)
    original_segments, edited_segments = [], []

    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, original, edited).get_opcodes():
        is_different = tag != 'equal'
        if i1 < i2:
            original_segments.append((original[i1:i2], is_different))
        if j1 < j2:
            edited_segments.append((edited[j1:j2], is_different))

    return original_segments, edited_segments


def apply_bold_to_cell(cell, segments):
    """Write the segments to the cell as rich text, bolding the different ones."""
    blocks = [
        TextBlock(BOLD_FONT if is_different else PLAIN_FONT, ''.join(text for text, _ in group))
        for is_different, group in groupby(segments, key=lambda segment: segment[1])
    ]
    if blocks:
        cell.value = CellRichText(*blocks)


def highlight_differences(input_file, original_col, edited_col, output_file=None):
    """Bold the differences between original_col and edited_col in every sheet of input_file.

    Saves to output_file, or back to input_file if not given.
    """
    wb = load_workbook(input_file)

    for ws in wb.worksheets:
        headers = [cell.value for cell in ws[1]]
        try:
            original_col_idx = headers.index(original_col) + 1
            edited_col_idx = headers.index(edited_col) + 1
        except ValueError:
            print(f"Could not find required columns in sheet {ws.title}")
            continue

        for row_idx in range(2, ws.max_row + 1):
            original_cell = ws.cell(row=row_idx, column=original_col_idx)
            edited_cell = ws.cell(row=row_idx, column=edited_col_idx)

            if not original_cell.value or not edited_cell.value:
                continue

            original_segments, edited_segments = find_differences(original_cell.value, edited_cell.value)
            apply_bold_to_cell(original_cell, original_segments)
            apply_bold_to_cell(edited_cell, edited_segments)

    output_file = output_file or input_file
    wb.save(output_file)
    print(f"Differences highlighted (bolded) in: {output_file}")


def main():
    for input_file in sorted(ANNOTATION_FOLDER.glob('*input_annotation.xlsx')):
        highlight_differences(input_file, original_col=QUESTION, edited_col=EDITED_QUESTION)

    for input_file in sorted(ANNOTATION_FOLDER.glob('*cot_annotation.xlsx')):
        highlight_differences(input_file, original_col=ORIGINAL_COT, edited_col=EDITED_COT)


if __name__ == "__main__":
    main()
