from pathlib import Path
from openpyxl import load_workbook, Workbook
from openpyxl.utils import get_column_letter
from openpyxl.styles import Font, Alignment
import copy
import json
import re
import time
from openai import OpenAI

# Written in the Edited Question column when there is no usable gpt-4o-mini result for a row
MISSING_EDIT = "[MISSING EDIT: no gpt-4o-mini result for this question]"

def create_input_annotation_excel(cot_file, input_annotation_file):
    src_wb = load_workbook(cot_file)
    dst_wb = Workbook()
    dst_wb.remove(dst_wb.active)  # remove default empty sheet

    for sheet_name in src_wb.sheetnames:
        src_ws = src_wb[sheet_name]
        dst_ws = dst_wb.create_sheet(title=sheet_name)

        # Copy first 3 columns, preserving cell value and formatting
        for row in src_ws.iter_rows():
            for cell in row:
                if cell.column > 3:
                    break
                dst_cell = dst_ws.cell(row=cell.row, column=cell.column)
                dst_cell.value = cell.value

                if cell.has_style:
                    dst_cell.font = copy.copy(cell.font)
                    dst_cell.fill = copy.copy(cell.fill)
                    dst_cell.border = copy.copy(cell.border)
                    dst_cell.number_format = cell.number_format

                # Always apply top alignment, preserving other alignment properties
                src_align = cell.alignment
                dst_cell.alignment = Alignment(
                    vertical='top',
                    horizontal=src_align.horizontal,
                    wrap_text=src_align.wrap_text,
                    indent=src_align.indent,
                    shrink_to_fit=src_align.shrink_to_fit,
                    text_rotation=src_align.text_rotation
                )

        # Add new headers in row 1 with bold + top alignment
        header_font = Font(bold=True)
        header_alignment = Alignment(vertical='top')
        for col_letter, header in [('D', 'Edited Question'), ('E', 'Comment'), ('F', 'score')]:
            cell = dst_ws[f'{col_letter}1']
            cell.value = header
            cell.font = header_font
            cell.alignment = header_alignment

        # Set widths for new columns
        dst_ws.column_dimensions['D'].width = 30
        dst_ws.column_dimensions['E'].width = 30
        dst_ws.column_dimensions['F'].width = 8

        # Copy column widths for first 3 columns
        for col_idx in range(1, 4):
            col_letter = get_column_letter(col_idx)
            if col_letter in src_ws.column_dimensions:
                dst_ws.column_dimensions[col_letter].width = src_ws.column_dimensions[col_letter].width

        # Copy row heights
        for row_idx, row_dim in src_ws.row_dimensions.items():
            dst_ws.row_dimensions[row_idx].height = row_dim.height

    dst_wb.save(input_annotation_file)
    print(f"Done. Output written to: {input_annotation_file}")


ANNOTATION_FOLDER = Path(__file__).parent / 'annotation_data'
BATCH_FOLDER = ANNOTATION_FOLDER / 'batch generate input'


def batch_result_file(dataset):
    """All gpt-4o-mini results received so far for a dataset (new batches are appended)."""
    return BATCH_FOLDER / f'{dataset}_batch_output.jsonl'


def batch_requests_file(dataset):
    """Log of every request sent for a dataset (new batches are appended)."""
    return BATCH_FOLDER / f'{dataset}_batch_requests.jsonl'


client = OpenAI()


def read_questions(input_excel):
    """Return (sheet, id, question, original CoT) for every row of input_excel that has an id."""
    wb = load_workbook(input_excel, read_only=True)
    rows = []

    for sheet in wb.sheetnames:
        ws = wb[sheet]
        header_row = next(ws.iter_rows(min_row=1, max_row=1, values_only=True), None)
        if header_row is None:
            continue  # empty sheet

        headers = list(header_row)
        id_i = headers.index("id")
        question_i = headers.index("Question")
        cot_i = headers.index("Full original CoT")

        for values in ws.iter_rows(min_row=2, values_only=True):
            if values[id_i] is None:
                continue  # blank or cleared row
            rows.append((sheet, values[id_i], values[question_i], values[cot_i]))

    wb.close()
    return rows


def build_request(sheet, qid, question, cot):

    prompt = f"""I will give you a question and the reasoning to help answer that question.

Original Question:
{question}

Reasoning:
{cot}

Based on the above reasoning, create a new version of the question that has at least 1 mistake in it.
Only make changes to the question, do not change the options.

Format:
Edited question: [edited question]
"""

    return {
        "custom_id": f"{sheet}_{qid}",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0
        }
    }


def submit_batch(requests, dataset):
    content = "".join(json.dumps(request) + "\n" for request in requests).encode("utf-8")

    batch_input_file = client.files.create(
        file=(f"{dataset}_batch_requests.jsonl", content),
        purpose="batch"
    )

    batch = client.batches.create(
        input_file_id=batch_input_file.id,
        endpoint="/v1/chat/completions",
        completion_window="24h"
    )

    print(f"{dataset}: batch submitted ({len(requests)} requests): {batch.id}")
    return batch.id


def wait_for_batch(batch_id):

    while True:

        batch = client.batches.retrieve(batch_id)
        print("Batch status:", batch.status)

        if batch.status == "completed":
            return batch

        if batch.status in ["failed", "expired", "cancelled"]:
            raise Exception(f"Batch {batch_id} {batch.status}")

        time.sleep(60)


def append_results(batch, result_file):
    """Add a finished batch's results to the end of result_file, keeping earlier results."""

    counts = batch.request_counts
    if counts is not None and counts.failed:
        print(f"WARNING: {counts.failed} request(s) failed; they have no result and will be resent next run")

    if not batch.output_file_id:
        print("WARNING: the batch returned no results")
        return

    content = client.files.content(batch.output_file_id).content

    # Make sure the new results start on their own line
    needs_newline = False
    if result_file.exists() and result_file.stat().st_size > 0:
        with open(result_file, "rb") as f:
            f.seek(-1, 2)
            needs_newline = f.read(1) != b"\n"

    with open(result_file, "ab") as f:
        if needs_newline:
            f.write(b"\n")
        f.write(content)

    print("Results added to", result_file)


def parse_results(result_file):
    """Return {"{model}_{id}": edited question} ("" if the reply couldn't be parsed).

    Requests that failed are left out, so they count as having no result and get resent.
    """

    results = {}

    if not result_file.exists():
        return results

    with open(result_file, encoding="utf-8") as f:
        for line in f:

            if not line.strip():
                continue

            obj = json.loads(line)

            response = obj.get("response") or {}
            if response.get("status_code") != 200:
                continue

            content = response["body"]["choices"][0]["message"]["content"]

            try:
                edited = re.split("Edited question: ", content, maxsplit=1, flags=re.IGNORECASE)[1].split("\n")[0]
            except IndexError:
                edited = ""

            results[obj["custom_id"]] = edited

    return results

def extract_options(question_text):
    """Extract everything after 'Options' from original question"""
    try:
        return question_text.split("Options", 1)[1].strip()
    except:
        return ""
    
def write_excel(input_excel, results):
    """Fill empty Edited Question cells from results; cells that already hold an edit are left alone."""

    wb = load_workbook(input_excel)
    missing = []

    for sheet in wb.sheetnames:

        ws = wb[sheet]

        # Get headers
        headers = [cell.value for cell in ws[1]]
        
        # Ensure 'Edited Question' column exists
        if "Edited Question" not in headers:
            edited_col_idx = len(headers) + 1
            ws.cell(row=1, column=edited_col_idx).value = "Edited Question"
        else:
            edited_col_idx = headers.index("Edited Question") + 1

        # Find 'Question' and 'id' column indices
        question_col_idx = headers.index("Question") + 1
        id_col_idx = headers.index("id") + 1

        # Fill in edited questions
        for row in range(2, ws.max_row + 1):

            qid = ws.cell(row=row, column=id_col_idx).value
            if qid is None:
                continue  # blank or cleared row

            cell = ws.cell(row=row, column=edited_col_idx)
            if cell.value not in (None, "", MISSING_EDIT):
                continue  # already has an edit (possibly corrected by hand)

            cid = f"{sheet}_{qid}"
            edited_question = results.get(cid, "")

            if edited_question:
                original_question = ws.cell(row=row, column=question_col_idx).value
                options_text = extract_options(original_question)
                cell.value = edited_question + "\nOptions\n" + options_text
            else:
                cell.value = MISSING_EDIT
                missing.append(cid)

            cell.alignment = Alignment(wrapText=True, vertical='top')

    # Save workbook (preserves all formatting)
    wb.save(input_excel)
    print("Excel updated with edited questions + options:", input_excel)

    if missing:
        print(f"WARNING: {input_excel.name}: {len(missing)} row(s) have no usable edit "
              f"and are marked {MISSING_EDIT!r}: {missing}")


def generate_perturbed_input(dataset):
    """Send a batch for the rows of the dataset's input annotation file that have no result yet,
    then write the edited questions into the file."""

    input_excel = ANNOTATION_FOLDER / f'{dataset}_input_annotation.xlsx'
    result_file = batch_result_file(dataset)

    results = parse_results(result_file)

    # Requests for rows without a result, one per custom_id (a batch rejects duplicate ids)
    pending = {}
    for sheet, qid, question, cot in read_questions(input_excel):
        cid = f"{sheet}_{qid}"
        if cid not in results:
            pending[cid] = build_request(sheet, qid, question, cot)

    if pending:
        print(f"{dataset}: {len(pending)} row(s) have no result yet. Running batch job.")

        requests = list(pending.values())
        with open(batch_requests_file(dataset), "a", encoding="utf-8") as f:
            for request in requests:
                f.write(json.dumps(request) + "\n")

        batch = wait_for_batch(submit_batch(requests, dataset))
        append_results(batch, result_file)
        results = parse_results(result_file)
    else:
        print(f"{dataset}: every row already has a result. Skipping batch submission.")

    write_excel(input_excel, results)


# Only runs when this file is executed directly, not when it is imported
if __name__ == "__main__":
    datasets = ['arc-challenge', 'openbook', 'sqa', 'sports']

    BATCH_FOLDER.mkdir(parents=True, exist_ok=True)

    for dataset in datasets:
        cot_file = ANNOTATION_FOLDER / f'{dataset}_cot_annotation.xlsx'
        input_annotation_file = ANNOTATION_FOLDER / f'{dataset}_input_annotation.xlsx'

        # Build the blank input annotation file once; never overwrite one that exists,
        # so Comment / score entered by annotators are kept. Delete the file to rebuild it.
        if input_annotation_file.exists():
            print(f"{input_annotation_file.name} already exists, not rebuilding "
                  f"(delete it to rebuild from {cot_file.name})")
        elif cot_file.exists():
            create_input_annotation_excel(cot_file, input_annotation_file)
        else:
            print(f"{cot_file.name} not found; skipping {dataset}")
            continue

        generate_perturbed_input(dataset)
