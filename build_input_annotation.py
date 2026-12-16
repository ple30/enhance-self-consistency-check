"""Step 3: build annotation_data/<dataset>_input_annotation.xlsx from the CoT annotation file.

The input file copies id, Question and Full original CoT from the CoT file, then gpt-4o-mini
(through the Batch API) writes an edited question with at least one mistake for each row.

Safe to re-run: an existing input file is never rebuilt, only rows without a result are sent
again, and cells that already hold an edited question are left alone.
"""
import copy
import json
import time

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

from constants import dataset_folders
from openai_helpers import OPENAI_MODEL, extract_labeled_line, openai_client
from build_cot_annotation import ANNOTATION_FOLDER, COMMENT, ID, ORIGINAL_COT, QUESTION, SCORE, cot_annotation_file_path

EDITED_QUESTION = 'Edited Question'

NUM_COPIED_COLUMNS = 3  # id, Question, Full original CoT
NEW_COLUMNS = [  # (column, header, width), after the copied columns
    ('D', EDITED_QUESTION, 30),
    ('E', COMMENT, 30),
    ('F', SCORE, 8),
]

# gpt-4o-mini is asked to start its reply with this label
EDITED_QUESTION_LABEL = "Edited question: "

# Written in the Edited Question column when there is no usable gpt-4o-mini result for a row
MISSING_EDIT = "[MISSING EDIT: no gpt-4o-mini result for this question]"

BATCH_FOLDER = ANNOTATION_FOLDER / 'batch generate input'
POLL_SECONDS = 60


def input_annotation_file_path(dataset):
    return ANNOTATION_FOLDER / f'{dataset}_input_annotation.xlsx'


def batch_result_file(dataset):
    """All gpt-4o-mini results received so far for a dataset (new batches are appended)."""
    return BATCH_FOLDER / f'{dataset}_batch_output.jsonl'


def batch_requests_file(dataset):
    """Log of every request sent for a dataset (new batches are appended)."""
    return BATCH_FOLDER / f'{dataset}_batch_requests.jsonl'


def custom_id(sheet, qid):
    return f"{sheet}_{qid}"


def column_indices(header_row, *names):
    """0-based positions of the named columns in a header row."""
    headers = list(header_row)
    return [headers.index(name) for name in names]


# --- Building the blank input annotation file ---

def copy_cell(src_cell, dst_cell):
    """Copy value and formatting, always aligned to the top."""
    dst_cell.value = src_cell.value

    if src_cell.has_style:
        dst_cell.font = copy.copy(src_cell.font)
        dst_cell.fill = copy.copy(src_cell.fill)
        dst_cell.border = copy.copy(src_cell.border)
        dst_cell.number_format = src_cell.number_format

    src_align = src_cell.alignment
    dst_cell.alignment = Alignment(
        vertical='top',
        horizontal=src_align.horizontal,
        wrap_text=src_align.wrap_text,
        indent=src_align.indent,
        shrink_to_fit=src_align.shrink_to_fit,
        text_rotation=src_align.text_rotation
    )


def create_input_annotation_excel(cot_file, input_annotation_file_path):
    """Copy the first columns of every sheet of cot_file and add the input annotation columns."""
    src_wb = load_workbook(cot_file)
    dst_wb = Workbook()
    dst_wb.remove(dst_wb.active)  # remove default empty sheet

    for sheet_name in src_wb.sheetnames:
        src_ws = src_wb[sheet_name]
        dst_ws = dst_wb.create_sheet(title=sheet_name)

        for row in src_ws.iter_rows(max_col=NUM_COPIED_COLUMNS):
            for cell in row:
                copy_cell(cell, dst_ws.cell(row=cell.row, column=cell.column))

        for col_letter, header, width in NEW_COLUMNS:
            cell = dst_ws[f'{col_letter}1']
            cell.value = header
            cell.font = Font(bold=True)
            cell.alignment = Alignment(vertical='top')
            dst_ws.column_dimensions[col_letter].width = width

        for col_idx in range(1, NUM_COPIED_COLUMNS + 1):
            col_letter = get_column_letter(col_idx)
            if col_letter in src_ws.column_dimensions:
                dst_ws.column_dimensions[col_letter].width = src_ws.column_dimensions[col_letter].width

        for row_idx, row_dim in src_ws.row_dimensions.items():
            dst_ws.row_dimensions[row_idx].height = row_dim.height

    dst_wb.save(input_annotation_file_path)
    print(f"Done. Output written to: {input_annotation_file_path}")


# --- Batch requests to gpt-4o-mini ---

def read_questions(input_excel):
    """Return (sheet, id, question, original CoT) for every row of input_excel that has an id."""
    wb = load_workbook(input_excel, read_only=True)
    rows = []

    for sheet in wb.sheetnames:
        ws = wb[sheet]
        header_row = next(ws.iter_rows(min_row=1, max_row=1, values_only=True), None)
        if header_row is None:
            continue  # empty sheet

        id_i, question_i, cot_i = column_indices(header_row, ID, QUESTION, ORIGINAL_COT)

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
        "custom_id": custom_id(sheet, qid),
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": OPENAI_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0
        }
    }


def submit_batch(requests, dataset):
    client = openai_client()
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
        batch = openai_client().batches.retrieve(batch_id)
        print("Batch status:", batch.status)

        if batch.status == "completed":
            return batch

        if batch.status in ["failed", "expired", "cancelled"]:
            raise Exception(f"Batch {batch_id} {batch.status}")

        time.sleep(POLL_SECONDS)


def append_results(batch, result_file):
    """Add a finished batch's results to the end of result_file, keeping earlier results."""
    counts = batch.request_counts
    if counts is not None and counts.failed:
        print(f"WARNING: {counts.failed} request(s) failed; they have no result and will be resent next run")

    if not batch.output_file_id:
        print("WARNING: the batch returned no results")
        return

    content = openai_client().files.content(batch.output_file_id).content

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
            results[obj["custom_id"]] = extract_labeled_line(content, EDITED_QUESTION_LABEL)

    return results


# --- Writing the edited questions ---

def extract_options(question_text):
    """Everything after 'Options' in the original question, or "" if there is none."""
    _, found, options = str(question_text or "").partition("Options")
    return options.strip() if found else ""


def write_excel(input_excel, results):
    """Fill empty Edited Question cells from results; cells that already hold an edit are left alone."""
    wb = load_workbook(input_excel)
    missing = []

    for sheet in wb.sheetnames:
        ws = wb[sheet]
        header_row = [cell.value for cell in ws[1]]
        id_i, question_i, edited_i = column_indices(header_row, ID, QUESTION, EDITED_QUESTION)

        for row in range(2, ws.max_row + 1):
            qid = ws.cell(row=row, column=id_i + 1).value
            if qid is None:
                continue  # blank or cleared row

            cell = ws.cell(row=row, column=edited_i + 1)
            if cell.value not in (None, "", MISSING_EDIT):
                continue  # already has an edit (possibly corrected by hand)

            cid = custom_id(sheet, qid)
            edited_question = results.get(cid, "")

            if edited_question:
                options_text = extract_options(ws.cell(row=row, column=question_i + 1).value)
                cell.value = edited_question + "\nOptions\n" + options_text
            else:
                cell.value = MISSING_EDIT
                missing.append(cid)

            cell.alignment = Alignment(wrapText=True, vertical='top')

    wb.save(input_excel)
    print("Excel updated with edited questions + options:", input_excel)

    if missing:
        print(f"WARNING: {input_excel.name}: {len(missing)} row(s) have no usable edit "
              f"and are marked {MISSING_EDIT!r}: {missing}")


def generate_perturbed_input(dataset):
    """Send a batch for the rows of the dataset's input annotation file that have no result yet,
    then write the edited questions into the file."""
    input_excel = input_annotation_file_path(dataset)
    result_file = batch_result_file(dataset)

    results = parse_results(result_file)

    # Requests for rows without a result, one per custom_id (a batch rejects duplicate ids)
    pending = {}
    for sheet, qid, question, cot in read_questions(input_excel):
        cid = custom_id(sheet, qid)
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


def main():
    BATCH_FOLDER.mkdir(parents=True, exist_ok=True)

    for dataset in dataset_folders:
        cot_file = cot_annotation_file_path(dataset)
        input_file = input_annotation_file_path(dataset)

        # Build the blank input annotation file once; never overwrite one that exists,
        # so Comment / score entered by annotators are kept. Delete the file to rebuild it.
        if input_file.exists():
            print(f"{input_file.name} already exists, not rebuilding "
                  f"(delete it to rebuild from {cot_file.name})")
        elif cot_file.exists():
            create_input_annotation_excel(cot_file, input_file)
        else:
            print(f"{cot_file.name} not found; skipping {dataset}")
            continue

        generate_perturbed_input(dataset)


if __name__ == "__main__":
    main()
